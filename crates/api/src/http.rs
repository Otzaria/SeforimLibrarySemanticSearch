//! The HTTP the updater speaks, through a client the host may replace: as Otzaria's
//! `clientFactory`, a mirror answers the same URLs from somewhere else and says so
//! ([`HttpClient::is_local_source`], the app's `LocalSourceClient`). The built-in client
//! speaks HTTPS only.

use crate::error::{Error, Result};
use std::io::Read;
use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

/// An HTTP method the updater uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// `GET`.
    Get,
    /// `HEAD`.
    Head,
}

/// One request the updater sends.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    /// The method.
    pub method: Method,
    /// The URL; the built-in client takes `https://` only.
    pub url: String,
    /// Headers to send, as `(name, value)`.
    pub headers: Vec<(String, String)>,
    /// Whether to follow redirects; the built-in client follows up to 10.
    pub follow_redirects: bool,
    /// The whole call's ceiling; `None` for a download, which runs as long as it moves
    /// (the built-in client gives up after 30 s without a byte, as the app's downloader).
    pub timeout: Option<Duration>,
}

impl HttpRequest {
    pub(crate) fn get(url: impl Into<String>) -> Self {
        Self {
            method: Method::Get,
            url: url.into(),
            headers: vec![("User-Agent".into(), "otzaria".into())],
            follow_redirects: true,
            timeout: None,
        }
    }

    pub(crate) fn header(mut self, name: &str, value: impl Into<String>) -> Self {
        self.headers.push((name.to_string(), value.into()));
        self
    }
}

/// A response: its status, headers and body.
pub struct HttpResponse {
    /// The HTTP status; an error status is a response, not an error.
    pub status: u16,
    /// Its headers, as `(name, value)`.
    pub headers: Vec<(String, String)>,
    /// Its body, read as it arrives.
    pub body: Box<dyn Read + Send>,
}

impl HttpResponse {
    /// Whether it has header `name`, in any case.
    pub fn has_header(&self, name: &str) -> bool {
        self.header(name).is_some()
    }

    pub(crate) fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// `GithubRateLimitAwareClient.rateLimitExceptionFor`: `Some` when GitHub refused for its
    /// rate limit, with when it lifts if the server said.
    pub(crate) fn rate_limit(&self, now: SystemTime) -> Option<Option<SystemTime>> {
        if !matches!(self.status, 403 | 429) {
            return None;
        }
        if let Some(seconds) = self
            .header("retry-after")
            .and_then(|v| v.parse::<u64>().ok())
        {
            return Some(Some(now + Duration::from_secs(seconds)));
        }
        if self.header("x-ratelimit-remaining") != Some("0") {
            return None;
        }
        Some(
            self.header("x-ratelimit-reset")
                .and_then(|v| v.parse::<u64>().ok())
                .map(|epoch| SystemTime::UNIX_EPOCH + Duration::from_secs(epoch)),
        )
    }
}

/// A rate limit, as the host's error.
pub(crate) fn rate_limited(reset_at: Option<SystemTime>, url: &str) -> Error {
    Error::RateLimited {
        reset_at,
        detail: format!("GitHub's rate limit refused {url}"),
    }
}

/// Sends the updater's requests; [`HttpsClient`] unless the host passes another.
pub trait HttpClient: Send + Sync {
    /// Sends `request`; an HTTP error status is a response, not an error.
    /// [`std::io::ErrorKind::InvalidInput`] is a request the client refuses; any other error is
    /// the network's.
    fn send(&self, request: &HttpRequest) -> std::io::Result<HttpResponse>;

    /// Answers from a local source, not the network: no cached release list, no page probe,
    /// and no caller timeout (the source cuts a stuck call itself).
    fn is_local_source(&self) -> bool {
        false
    }
}

/// The app's downloader's: how long the built-in client waits to connect.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
/// The app's downloader's: how long the built-in client waits for the next bytes.
const STALL_TIMEOUT: Duration = Duration::from_secs(30);

/// HTTPS through rustls with the ring provider, installed once for the process. Requests to one
/// host share its connections, whichever client sends them.
pub struct HttpsClient;

/// The one agent, for its pool of connections; what differs by request is set on the request.
static AGENT: LazyLock<ureq::Agent> = LazyLock::new(|| {
    // ring, not aws-lc: no C build for every mobile target; it lacks only post-quantum key
    // exchange, which rustls marks with a deprecation.
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    let _ = provider.install_default();
    ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .https_only(true)
            .http_status_as_error(false)
            .max_redirects_will_error(false)
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_per_read(Some(STALL_TIMEOUT))
            .build(),
    )
});

impl HttpClient for HttpsClient {
    fn send(&self, request: &HttpRequest) -> std::io::Result<HttpResponse> {
        if !request.url.starts_with("https://") {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{} is not an https:// URL", request.url),
            ));
        }
        let call = |builder: ureq::RequestBuilder<ureq::typestate::WithoutBody>| {
            let mut builder = builder
                .config()
                .max_redirects(if request.follow_redirects { 10 } else { 0 })
                .timeout_global(request.timeout)
                .build();
            for (name, value) in &request.headers {
                builder = builder.header(name, value);
            }
            builder.call()
        };
        let response = match request.method {
            Method::Get => call(AGENT.get(&request.url)),
            Method::Head => call(AGENT.head(&request.url)),
        }
        .map_err(std::io::Error::other)?;
        let status = response.status().as_u16();
        let headers = response
            .headers()
            .iter()
            .map(|(n, v)| {
                (
                    n.to_string(),
                    String::from_utf8_lossy(v.as_bytes()).into_owned(),
                )
            })
            .collect();
        Ok(HttpResponse {
            status,
            headers,
            body: Box::new(response.into_body().into_reader()),
        })
    }
}

/// The caller's ceiling for a call through `client`: none for a local source.
pub(crate) fn caller_timeout(client: &dyn HttpClient, network: Duration) -> Option<Duration> {
    (!client.is_local_source()).then_some(network)
}

pub(crate) fn upd(e: impl std::fmt::Display) -> Error {
    Error::Update(e.to_string())
}

/// `SemanticDownloadClient`: GitHub's rate limit (a bare 429 included) says when to come back;
/// a timeout or a server error is the network's; anything else is the file's.
pub(crate) fn status_error(response: &HttpResponse, url: &str) -> Error {
    if let Some(reset_at) = response.rate_limit(SystemTime::now()) {
        return rate_limited(reset_at, url);
    }
    if response.status == 429 {
        return rate_limited(None, url);
    }
    let message = format!("GET {url}: HTTP {}", response.status);
    if response.status == 408 || response.status >= 500 {
        Error::Network(message)
    } else {
        upd(message)
    }
}

/// A 2xx response's body, up to `limit` bytes.
pub(crate) fn read_body(response: HttpResponse, url: &str, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    response
        .body
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| Error::Network(format!("GET {url}: {e}")))?;
    if bytes.len() as u64 > limit {
        return Err(upd(format!("GET {url}: the response is too large")));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A TLS handshake starts (and fails on a closed connection) instead of panicking for want
    /// of a crypto provider; plain HTTP is refused.
    #[test]
    fn https_has_a_provider_and_plain_http_is_refused() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || drop(listener.accept()));
        let tls = HttpsClient.send(&HttpRequest::get(format!("https://{address}/x")));
        assert!(tls.is_err());
        let plain = HttpsClient
            .send(&HttpRequest::get(format!("http://{address}/x")))
            .err()
            .unwrap();
        assert!(plain.to_string().contains("not an https"), "{plain}");
    }
}
