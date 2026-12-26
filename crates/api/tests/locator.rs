//! The release locator, ported from the app's, against a stand-in GitHub: where it looks for
//! a release and in what order, and which delta chains it takes.

#[path = "support/github.rs"]
mod github;

use github::{sha256_hex, Asset, FakeGithub, API_BASE, WEB_BASE};
use seforim_semantic::locator::{Candidate, Failure, Locator, VectorsFamily};
use serde_json::json;

const PREFIX: &str = "vectors-test-p64-";
const FAMILY: &str = "otzaria/Test-P64-v1";
const CHUNKING: u64 = 5649720201833056504;
const DIGEST: &str = "1111111111111111111111111111111111111111111111111111111111111111";

fn tag(version: u32) -> String {
    format!("v{version}-20261201000000")
}

fn candidate() -> Candidate {
    Candidate {
        family: VectorsFamily {
            release_tag_prefix: PREFIX.into(),
            delta_release_tag_prefix: Some(format!("{PREFIX}delta-")),
        },
        model_family_id: FAMILY.into(),
        chunking_identity: CHUNKING,
    }
}

/// A release as the pipeline names it, its manifest listing one file of `size` bytes; the
/// file itself is never fetched here.
fn publish(github: &FakeGithub, from: Option<u32>, to: u32, size: usize, chunking: u64) {
    let (release_tag, stem, kind) = match from {
        None => (
            format!("{PREFIX}{}", tag(to)),
            format!("otzaria-vectors-11111111-v{to}-base"),
            "base",
        ),
        Some(from) => (
            format!("{PREFIX}delta-{}", tag(to)),
            format!("otzaria-vectors-11111111-v{from}-v{to}"),
            "delta",
        ),
    };
    let data = vec![to as u8; size];
    let file = format!("{stem}.ivf.faiss.zst");
    let manifest = json!({
        "format": "otzaria-vectors-release",
        "formatVersion": 1,
        "kind": kind,
        "fromLibraryVersion": from.unwrap_or(0),
        "toLibraryVersion": to,
        "libraryReleaseTag": tag(to),
        "identityDigest": DIGEST,
        "identity": {"model": {"family_id": FAMILY, "chunking_identity": chunking}},
        "segment": {"sha256": DIGEST, "size": size},
        "files": [{"file": file, "sha256": sha256_hex(&data), "size": size}],
    })
    .to_string()
    .into_bytes();
    let manifest_name = format!("{stem}.manifest.json");
    let notes = format!(
        "Manifest: `{manifest_name}`, SHA-256 `{}`",
        sha256_hex(&manifest)
    );
    github.publish(
        &release_tag,
        Some(notes),
        vec![Asset::new(manifest_name, manifest), Asset::new(file, data)],
        from.is_some(),
    );
}

fn locator(github: &FakeGithub, web: bool, cached: Option<&str>) -> Locator {
    Locator::new(
        github.client(),
        API_BASE,
        web.then(|| WEB_BASE.to_string()),
        cached,
    )
}

fn asked(github: &FakeGithub, what: &str) -> usize {
    github.log().iter().filter(|l| l.contains(what)).count()
}

const TAG_API: &str = "api.github.com/repos/Otzaria/otzaria-semantic-search/releases/tags/";
const PAGE: &str = "HEAD github.com/Otzaria/otzaria-semantic-search/releases/tag/";
const LIST: &str = "releases?per_page=";

#[test]
fn a_cached_release_is_read_from_the_cache() {
    let github = FakeGithub::start();
    github.publish_library(&tag(30));
    publish(&github, None, 30, 1000, CHUNKING);
    let cached = github.releases_json();
    github.clear_log();
    let found = locator(&github, true, Some(&cached))
        .find_for_library_version(30, None, &[candidate()])
        .unwrap()
        .unwrap();
    assert_eq!(found.release_tag, format!("{PREFIX}{}", tag(30)));
    assert_eq!(found.to_library_version, 30);
    assert_eq!(found.chunking_identity, Some(CHUNKING));
    assert_eq!(
        (
            asked(&github, TAG_API),
            asked(&github, PAGE),
            asked(&github, LIST)
        ),
        (0, 0, 0)
    );
}

#[test]
fn a_release_missing_from_the_cache_is_probed_on_its_page_first() {
    let github = FakeGithub::start();
    github.publish_library(&tag(30));
    let cached = github.releases_json();

    // Not published: the page answers GitHub's 404, and the API is not asked.
    github.clear_log();
    let none = locator(&github, true, Some(&cached))
        .find_for_library_version(30, Some(&tag(30)), &[candidate()])
        .unwrap();
    assert!(none.is_none());
    assert_eq!((asked(&github, PAGE), asked(&github, TAG_API)), (1, 0));

    // Published since the host cached its list: the page answers, then the API.
    publish(&github, None, 30, 1000, CHUNKING);
    github.clear_log();
    let found = locator(&github, true, Some(&cached))
        .find_for_library_version(30, Some(&tag(30)), &[candidate()])
        .unwrap();
    assert!(found.is_some());
    assert_eq!((asked(&github, PAGE), asked(&github, TAG_API)), (1, 1));
}

#[test]
fn without_a_cache_or_a_page_the_api_is_asked() {
    let github = FakeGithub::start();
    github.publish_library(&tag(30));
    publish(&github, None, 30, 1000, CHUNKING);
    github.clear_log();
    // No tag given: the library's is found in the release list.
    let found = locator(&github, false, None)
        .find_for_library_version(30, None, &[candidate()])
        .unwrap()
        .unwrap();
    assert_eq!(found.library_tag, tag(30));
    assert_eq!(
        (
            asked(&github, PAGE),
            asked(&github, LIST),
            asked(&github, TAG_API)
        ),
        (0, 1, 1)
    );

    // The API down is a network failure, not "unpublished".
    github.set_api_down(true);
    let error = locator(&github, false, None)
        .find_for_library_version(30, Some(&tag(30)), &[candidate()])
        .unwrap_err();
    assert!(matches!(error, Failure::Network(_)), "{error}");
}

#[test]
fn a_release_of_another_chunking_or_unverified_is_refused() {
    let github = FakeGithub::start();
    github.publish_library(&tag(30));
    publish(&github, None, 30, 1000, 7);
    let error = locator(&github, false, None)
        .find_for_library_version(30, Some(&tag(30)), &[candidate()])
        .unwrap_err();
    assert!(matches!(error, Failure::ArtifactIncompatible(_)), "{error}");

    // No SHA-256 published for the manifest: neither in the notes nor as the asset's digest.
    publish(&github, None, 30, 1000, CHUNKING);
    github.edit_release(&format!("{PREFIX}{}", tag(30)), |release| {
        release["body"] = serde_json::Value::Null;
        for asset in release["assets"].as_array_mut().unwrap() {
            asset.as_object_mut().unwrap().remove("digest");
        }
    });
    let error = locator(&github, false, None)
        .find_for_library_version(30, Some(&tag(30)), &[candidate()])
        .unwrap_err();
    assert!(matches!(error, Failure::ReleaseUnverified(_)), "{error}");
}

/// Deltas back from the target to what is installed, within the app's limits: at most 8, of
/// at most half the base's bytes, each of the target's identity and chunking.
#[test]
fn delta_chains_within_and_over_the_limits() {
    let github = FakeGithub::start();
    for version in 30..=40 {
        github.publish_library(&tag(version));
    }
    publish(&github, None, 32, 1000, CHUNKING);
    publish(&github, Some(30), 31, 100, CHUNKING);
    publish(&github, Some(31), 32, 100, CHUNKING);
    let at = |version: u32| {
        let locator = locator(&github, true, None);
        let target = locator
            .find_for_library_version(version, Some(&tag(version)), &[candidate()])
            .unwrap()
            .unwrap();
        (locator, target)
    };
    let (locator_32, target) = at(32);
    let chain = locator_32.find_delta_chain(&target, 30).unwrap().unwrap();
    let steps: Vec<(u32, u32)> = chain
        .iter()
        .map(|d| (d.from_library_version, d.to_library_version))
        .collect();
    assert_eq!(steps, [(30, 31), (31, 32)]);
    assert!(chain.iter().all(|d| d.is_delta()));
    // Installed at the target already, or newer: no chain.
    assert!(locator_32.find_delta_chain(&target, 32).unwrap().is_none());

    // More than half the base's bytes: the base is the better download.
    publish(&github, Some(31), 32, 450, CHUNKING);
    let (locator_32, target) = at(32);
    assert!(locator_32.find_delta_chain(&target, 30).unwrap().is_none());
    assert!(locator_32.find_delta_chain(&target, 31).unwrap().is_some());

    // A delta of another chunking breaks the chain.
    publish(&github, Some(31), 32, 100, 7);
    let (locator_32, target) = at(32);
    assert!(locator_32.find_delta_chain(&target, 30).unwrap().is_none());

    // Nine steps: one more than the app takes.
    publish(&github, None, 40, 100_000, CHUNKING);
    publish(&github, Some(31), 32, 100, CHUNKING);
    for version in 32..40 {
        publish(&github, Some(version), version + 1, 100, CHUNKING);
    }
    let (locator_40, target) = at(40);
    assert_eq!(
        locator_40
            .find_delta_chain(&target, 32)
            .unwrap()
            .unwrap()
            .len(),
        8
    );
    assert!(locator_40.find_delta_chain(&target, 31).unwrap().is_none());
}

/// The API's rate limit used up: the pages give the tag, the release and its deltas, or say it
/// is unpublished. The API is asked first. Without `web_base`, or once the list goes on past
/// what is read of it, the rate limit is the answer.
#[test]
fn a_used_up_rate_limit_falls_to_the_pages() {
    let github = FakeGithub::start();
    for version in 20..=32 {
        github.publish_library(&tag(version));
    }
    publish(&github, None, 32, 1000, CHUNKING);
    publish(&github, Some(30), 31, 100, CHUNKING);
    publish(&github, Some(31), 32, 100, CHUNKING);
    let by_api = locator(&github, true, None)
        .find_for_library_version(32, None, &[candidate()])
        .unwrap()
        .unwrap();
    github.set_api_limited(true);
    github.clear_log();
    let pages = locator(&github, true, None);
    let found = pages
        .find_for_library_version(32, None, &[candidate()])
        .unwrap()
        .unwrap();
    assert!(github.log()[0].contains(LIST), "{:?}", github.log());
    assert_eq!(asked(&github, TAG_API), 1);
    assert_eq!(found.files[0].download_url, by_api.files[0].download_url);
    assert_eq!(found.files[0].sha256, by_api.files[0].sha256);
    assert_eq!(
        found.published_manifest_sha256,
        by_api.published_manifest_sha256
    );
    let chain = pages.find_delta_chain(&found, 30).unwrap().unwrap();
    assert_eq!(chain.len(), 2);

    // Unpublished: the vectors of a version the second page names, then a version none does.
    for version in [20, 99] {
        let none = pages
            .find_for_library_version(version, None, &[candidate()])
            .unwrap();
        assert!(none.is_none(), "{version}");
    }

    let limited = |locator: Locator, version| {
        let error = locator
            .find_for_library_version(version, None, &[candidate()])
            .unwrap_err();
        assert!(matches!(error, Failure::RateLimited { .. }), "{error}");
    };
    limited(locator(&github, false, None), 32);
    for version in 100..=200 {
        github.publish_library(&tag(version));
    }
    limited(locator(&github, true, None), 32);
}
