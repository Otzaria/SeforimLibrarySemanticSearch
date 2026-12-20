//! Writes the smoke tests' fixture: `cargo run -p seforim-semantic-ffi --features
//! mock-embedding --example make_fixture -- <out dir>`. Prints the paths as JSON.

#[path = "../tests/support/fixture.rs"]
mod fixture;

fn main() {
    let out = std::env::args()
        .nth(1)
        .expect("usage: make_fixture <out dir>");
    let out = std::path::PathBuf::from(out);
    let _ = std::fs::remove_dir_all(&out);
    let fixture = fixture::write(&out);
    println!(
        "{}",
        serde_json::json!({
            "model_path": fixture.model_path,
            "package_dir": fixture.package_dir,
            "index": fixture.index,
            "library_version": fixture::LIBRARY_VERSION,
        })
    );
}
