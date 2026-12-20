//! The release index the engine's updater reads (S2a), from the package directories.
//!
//! ```text
//! release-index <root> [--base-url <prefix>] [--prune] [--out <path>]
//! ```
//!
//! Every directory under `<root>` that holds a release manifest is a package; each file's URL
//! is `<prefix><directory>/<file>` (default prefix: none, the index in `<root>`; `../` for an
//! index published as an asset of its own release beside the packages' releases, each
//! directory named by its release's tag). `--prune` keeps the newest base, the one before it
//! and the deltas since that one. Written to `--out` (default `<root>/index.json`).

use seforim_semantic::release_index::{from_dir, write};
use std::path::{Path, PathBuf};

fn main() {
    if let Err(e) = run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let mut root = None;
    let (mut base_url, mut prune, mut out) = (String::new(), false, None);
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().cloned().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--base-url" => base_url = value()?,
            "--prune" => prune = true,
            "--out" => out = Some(PathBuf::from(value()?)),
            other if !other.starts_with("--") && root.is_none() => {
                root = Some(PathBuf::from(other))
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let root =
        root.ok_or("usage: release-index <root> [--base-url <prefix>] [--prune] [--out <path>]")?;
    let (index, dropped) = from_dir(&root, &base_url, prune).map_err(|e| e.to_string())?;
    let out = out.unwrap_or_else(|| root.join("index.json"));
    write(&index, &out).map_err(|e| e.to_string())?;
    let line = |from: Option<u32>, to: u32, bytes: u64| match from {
        None => format!("base {to}: {bytes} bytes"),
        Some(from) => format!("delta {from} -> {to}: {bytes} bytes"),
    };
    for p in &index.packages {
        println!("{}", line(p.from, p.to, p.bytes()));
    }
    for p in &dropped {
        println!("pruned {}", line(p.from, p.to, p.bytes()));
    }
    println!(
        "latest {}; written {}",
        index.latest,
        Path::new(&out).display()
    );
    Ok(())
}
