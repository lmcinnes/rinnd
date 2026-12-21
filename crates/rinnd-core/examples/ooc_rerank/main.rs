//! Single-query disk reranking experiment. See benchmarks/ooc_rerank.md.

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod bench;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod disk;

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn main() -> std::io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().expect("expected fixture directory");
    let replay = match args.next() {
        None => false,
        Some(flag) if flag == "--ccnews" => true,
        _ => panic!("expected fixture directory and optional --ccnews"),
    };
    let depths = match args.next() {
        None => false,
        Some(flag) if flag == "--depths" => true,
        _ => panic!("expected --depths after --ccnews"),
    };
    assert!(args.next().is_none());
    bench::run(std::path::Path::new(&path), replay, depths)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn main() {
    eprintln!("This cache-bypass benchmark requires Linux or macOS.");
    std::process::exit(1);
}
