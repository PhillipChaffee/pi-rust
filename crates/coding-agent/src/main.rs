//! The `pi` binary, upstream's `packages/coding-agent` bin target `pi`
//! (`src/cli.ts` + `src/main.ts`).
//!
//! Runs the entry coordinator on a single-threaded Tokio runtime so
//! thread-bound (`!Send`) interactive TUI components await directly alongside
//! async session and network tasks.

use pi_coding_agent::cli::entry::{EntryOptions, run_cli};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            use std::io::Write as _;
            let _ = writeln!(std::io::stderr(), "Error: failed to start runtime: {error}");
            std::process::exit(1);
        }
    };
    let exit_code = runtime.block_on(run_cli(&args, EntryOptions::default()));
    std::process::exit(exit_code);
}
