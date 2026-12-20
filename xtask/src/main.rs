// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only

//! `cargo xtask` — developer automation for CesiumDB.
//!
//! Zero-dependency by policy: this crate drives the repository's tooling by
//! shelling out to cargo and the repo's own binaries, nothing more. It
//! joins the root workspace (unlike `tools/lints`, which must stay out —
//! its rustc-private dependency universe is ABI-pinned to the toolchain).

#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::{
    path::PathBuf,
    process::{
        Command,
        ExitCode,
    },
};

const USAGE: &str = "usage: cargo xtask <task> [args]

tasks:
  lint [--release] [args…]   run the house lints over the crate
                             (default: --deny; --fix swaps the mode;
                             everything else passes through to
                             cargo-sunbeam-lints; `--` forwards cargo args)
  bench [args…]              run the db_bench-style benchmark binary
                             (args pass through to `bench`)
  callgraph [--release] [args…]
                             generate/traverse the workspace callgraph via
                             the vendored sunbeam-callgraph tool
                             (default: writes target/callgraph.json;
                             args pass through — traverse/mcp pass straight
                             through; `--release` builds the tool in release;
                             `callgraph mcp` execs the MCP server — the Zed
                             project context server points here)

options:
  -h, --help                 print this message";

fn main() -> ExitCode {
    // `cargo run -p xtask -- <task>` puts the task at argv[1]; tolerate the
    // `xtask` echo some aliases forward as argv[1].
    let mut argv = std::env::args().skip(1).peekable();
    if argv.peek().map(String::as_str) == Some("xtask") {
        argv.next();
    }
    match argv.next().as_deref() {
        | Some("lint") => lint(argv.collect()),
        | Some("bench") => bench(argv.collect()),
        | Some("callgraph") => callgraph(argv.collect()),
        | Some("-h" | "--help" | "help") | None => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        },
        | Some(other) => {
            eprintln!("error: unknown task `{other}`\n{USAGE}");
            ExitCode::from(2)
        },
    }
}

/// Repository root: the parent of this crate's manifest directory.
fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask crate always has a parent (the repo root)")
        .to_path_buf()
}

/// Runs the db_bench-style benchmark binary (formerly `src/bin/bench.rs`,
/// now `xtask/src/bin/bench.rs`). Builds it first, then execs it with the
/// caller's arguments. `--release` is the natural mode for benchmarks; the
/// dev profile works too for smoke runs.
fn bench(args: Vec<String>) -> ExitCode {
    let root = repo_root();
    let status = Command::new("cargo")
        .args(["build", "-q", "--bin", "bench"])
        .current_dir(&root)
        .status();
    let Ok(status) = status else {
        eprintln!("error: could not spawn cargo build");
        return ExitCode::FAILURE;
    };
    if !status.success() {
        eprintln!("error: building bench failed");
        return ExitCode::FAILURE;
    }

    // workspace members share the root target dir
    let bin = root.join("target").join("debug").join("bench");
    match Command::new(&bin).args(&args).current_dir(&root).status() {
        | Ok(status) if status.success() => ExitCode::SUCCESS,
        | Ok(_) => ExitCode::FAILURE,
        | Err(error) => {
            eprintln!("error: could not run {}: {error}", bin.display());
            ExitCode::FAILURE
        },
    }
}

/// Builds the vendored cargo-callgraph tool (its own self-rooted workspace —
/// see tools/callgraph/Cargo.toml) and runs it against the repository.
///
/// Default invocation writes `target/callgraph.json` so `cargo xtask
/// callgraph` is useful bare; explicit `--json`/`--dot` win, and the
/// `traverse`/`mcp` subcommands pass straight through untouched.
fn callgraph(args: Vec<String>) -> ExitCode {
    let root = repo_root();
    let callgraph_dir = root.join("tools").join("callgraph");
    let tool_manifest = callgraph_dir.join("Cargo.toml");
    if !tool_manifest.exists() {
        eprintln!(
            "error: callgraph tool not found at {}",
            tool_manifest.display()
        );
        return ExitCode::FAILURE;
    }

    let mut release = false;
    let mut passthrough: Vec<String> = Vec::new();
    for arg in args {
        match arg.as_str() {
            | "--release" => release = true,
            | _ => passthrough.push(arg),
        }
    }

    // 1. Build the tool. Its workspace inherits no config from the repo root
    //    beyond .cargo/config.toml discovery walking up (panic = abort — fine
    //    for a pure-Rust CLI; tools/lints needed unwind only for
    //    librustc_driver, which this does not link). No `-q`: a cold release
    //    build of the ra_ap universe takes many minutes, and cargo's per-crate
    //    progress is the only sign of life (this command is what Zed's context
    //    server spawns).
    let profile = if release { "release" } else { "debug" };
    let mut build = Command::new("cargo");
    build.arg("build");
    if release {
        build.arg("--release");
    }
    let status = build.current_dir(&callgraph_dir).status();
    let Ok(status) = status else {
        eprintln!("error: could not run cargo: could not spawn the build");
        return ExitCode::FAILURE;
    };
    if !status.success() {
        eprintln!("error: building cargo-sunbeam-callgraph failed");
        return ExitCode::FAILURE;
    }

    // 2. Run it from the repo root so manifest auto-detection lands on the
    //    repository's Cargo.toml.
    let bin = callgraph_dir
        .join("target")
        .join(profile)
        .join("cargo-sunbeam-callgraph");

    // Default output when the caller asked for neither JSON nor DOT and is
    // not running a subcommand (traverse reads a graph, mcp serves one).
    let subcommand = passthrough
        .first()
        .is_some_and(|arg| arg == "traverse" || arg == "mcp" || arg == "--help" || arg == "-V");
    let mut command = Command::new(&bin);
    if !subcommand &&
        !passthrough
            .iter()
            .any(|arg| arg == "--json" || arg == "--dot")
    {
        let default_out = root.join("target").join("callgraph.json");
        println!("no --json/--dot given; writing {}", default_out.display());
        command.arg("--json").arg(&default_out);
    }
    command.args(&passthrough).current_dir(&root);

    // The MCP server is a long-running process that a host spawns and
    // kills (e.g. Zed's `context_servers`). Spawn+wait would leave the
    // loaded rust-analyzer database orphaned behind this process when the
    // host kills the front `cargo`, so for `mcp` this process execs into
    // the server instead — host shutdown lands on the server itself, and
    // its stdin EOF (the MCP stdio contract) exits it cleanly.
    if passthrough.first().map(String::as_str) == Some("mcp") {
        #[cfg(unix)]
        {
            let error = command.exec();
            eprintln!("error: could not exec {}: {error}", bin.display());
            return ExitCode::FAILURE;
        }
        #[cfg(not(unix))]
        {
            return match command.status() {
                | Ok(status) if status.success() => ExitCode::SUCCESS,
                | Ok(_) => ExitCode::FAILURE,
                | Err(error) => {
                    eprintln!("error: could not run {}: {error}", bin.display());
                    ExitCode::FAILURE
                },
            };
        }
    }

    match command.status() {
        | Ok(status) if status.success() => ExitCode::SUCCESS,
        | Ok(_) => ExitCode::FAILURE,
        | Err(error) => {
            eprintln!("error: could not run {}: {error}", bin.display());
            ExitCode::FAILURE
        },
    }
}

/// Builds the house-lints driver (its own workspace, rustc_private
/// ABI-pinned to the pinned toolchain) and runs it over the repo crate.
///
/// `RUSTC_BOOTSTRAP` must come from the real environment — cargo
/// special-cases it and ignores config/env tables for it.
fn lint(args: Vec<String>) -> ExitCode {
    let root = repo_root();
    let lints_manifest = root.join("tools").join("lints").join("Cargo.toml");
    if !lints_manifest.exists() {
        eprintln!(
            "error: house lints crate not found at {}",
            lints_manifest.display()
        );
        return ExitCode::FAILURE;
    }

    let mut release = false;
    let mut passthrough: Vec<String> = Vec::new();
    for arg in args {
        match arg.as_str() {
            | "--release" => release = true,
            | _ => passthrough.push(arg),
        }
    }

    // 1. Build the driver. Cargo's incremental machinery makes this a no-op
    //    once built; the first build links the toolchain's rustc_private crates
    //    and takes a few minutes.
    //
    //    CARGO_PROFILE_*_PANIC=unwind: the repo-root .cargo/config.toml sets
    //    panic = "abort", but the driver links librustc_driver (built with
    //    unwind) — a mismatched panic runtime is a hard link error. Env
    //    beats both manifest and config, so this holds regardless of where
    //    cargo discovery picks the root config up from. (tools/lints also
    //    carries its own .cargo/config.toml with the same override for
    //    manual builds.)
    let profile = if release { "release" } else { "debug" };
    let mut build = Command::new("cargo");
    build.args(["build", "-q"]);
    if release {
        build.arg("--release");
    }
    let status = build
        .env("RUSTC_BOOTSTRAP", "1")
        .env("CARGO_PROFILE_DEV_PANIC", "unwind")
        .env("CARGO_PROFILE_RELEASE_PANIC", "unwind")
        .current_dir(root.join("tools").join("lints"))
        .status();
    let Ok(status) = status else {
        eprintln!("error: could not run cargo: could not spawn the build");
        return ExitCode::FAILURE;
    };
    if !status.success() {
        eprintln!("error: building cargo-sunbeam-lints failed");
        return ExitCode::FAILURE;
    }

    // 2. Run it. Subcommand mode (no rustc argv[1]) over the repo crate: --deny
    //    unless the caller asked for --fix (the two are mutually exclusive in
    //    the linter). The cwd is the repo root so the active toolchain resolves
    //    through rust-toolchain.toml, matching what the driver was built
    //    against.
    let bin = root
        .join("tools")
        .join("lints")
        .join("target")
        .join(profile)
        .join("cargo-sunbeam-lints");
    let mut command = Command::new(&bin);
    if !passthrough.iter().any(|arg| arg == "--fix") {
        command.arg("--deny");
    }
    command.args(&passthrough).current_dir(&root);
    match command.status() {
        | Ok(status) if status.success() => ExitCode::SUCCESS,
        | Ok(_) => ExitCode::FAILURE,
        | Err(error) => {
            eprintln!("error: could not run {}: {error}", bin.display());
            ExitCode::FAILURE
        },
    }
}
