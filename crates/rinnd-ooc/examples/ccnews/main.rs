//! Single-client matched-recall benchmark. See benchmarks/ooc_ccnews.md.
#[cfg(target_os = "macos")]
mod bench;

#[cfg(target_os = "macos")]
fn main() -> std::io::Result<()> {
    bench::run()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    panic!("CCNews cache and memory accounting uses macOS proc_pid_rusage and F_NOCACHE");
}
