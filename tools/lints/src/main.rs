// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available

//! `cargo sunbeam-lints` — Sunbeam Labs house lints as a cargo subcommand.
//!
//! One compiled binary, two roles:
//!
//! * **subcommand** (default): runs `cargo check` over the target workspace
//!   with this binary installed as `RUSTC_WORKSPACE_WRAPPER`, so the lints
//!   compiled into it run on every workspace member. `--deny` upgrades the
//!   diagnostics to hard errors.
//! * **rustc wrapper** (when `SUNBEAM_LINTS_DRIVER=1`, which the subcommand sets
//!   for the inner cargo): behaves as the compiler with the house lints
//!   registered into the `LintStore` — the same architecture as
//!   `clippy-driver`, minus any dylib loading. No dylint machinery, no lint
//!   dylibs, no per-machine driver builds; the binary is self-contained and
//!   works identically on macOS and Linux.
//!
//! The binary is ABI-pinned to the toolchain it was compiled against
//! (it links that toolchain's `librustc_driver`); the subcommand checks the
//! baked rustc commit hash against the active toolchain and tells you to
//! reinstall when they drift.

#![feature(rustc_private)]

extern crate rustc_driver;
extern crate rustc_interface;
extern crate rustc_lint;

use std::process::{
    Command,
    ExitCode,
};

use sunbeam_lints::{
    FALLBACK_METHODS,
    FallbackMethods,
    MODULE_PATHS,
    ModulePaths,
    NESTED_IMPORTS,
    NestedImports,
    OR_DEFAULT_METHODS,
    OrDefaultMethods,
    SUPER_IMPORTS,
    SuperImports,
    UNLOGGED_ERROR_RETURNS,
    UnloggedErrorReturns,
};

/// Set by the subcommand for the inner `cargo check`; its presence flips
/// invocations of this binary into rustc-wrapper (compiler) mode.
const DRIVER_ENV: &str = "SUNBEAM_LINTS_DRIVER";

const USAGE: &str = "usage: cargo sunbeam-lints [--manifest-path <path>] [--workspace] \
                     [-p <spec>] [--deny] [--fix] [-V] [-- <cargo check args>]";

fn main() -> ExitCode {
    // Wrapper-mode autodetect, mirroring clippy-driver: cargo (and `cargo
    // fix` in particular) invokes this binary directly as
    // RUSTC_WORKSPACE_WRAPPER with the real rustc path as argv[1] — no
    // DRIVER_ENV handshake possible, since the env belongs to our own
    // subcommand flow.
    if std::env::args().nth(1).is_some_and(|arg| {
        std::path::Path::new(&arg).file_stem() == Some(std::ffi::OsStr::new("rustc"))
    }) || std::env::var_os(DRIVER_ENV).is_some()
    {
        driver_main();
        // run_compiler only returns on success; it exits the process itself
        // when compilation fails.
        ExitCode::SUCCESS
    } else {
        subcommand_main()
    }
}

// --- rustc-wrapper mode -------------------------------------------------

struct HouseLints;

impl rustc_driver::Callbacks for HouseLints {
    fn config(&mut self, config: &mut rustc_interface::Config) {
        config.register_lints = Some(Box::new(|_sess, lint_store| {
            lint_store.register_lints(&[
                OR_DEFAULT_METHODS,
                FALLBACK_METHODS,
                NESTED_IMPORTS,
                MODULE_PATHS,
                SUPER_IMPORTS,
                UNLOGGED_ERROR_RETURNS,
            ]);
            // 1.100: register_late_pass → register_late_lint_pass, whose
            // factory takes TyCtxt and boxes the closure itself.
            lint_store.register_late_lint_pass(Box::new(|_| Box::new(OrDefaultMethods)));
            lint_store.register_late_lint_pass(Box::new(|_| Box::new(FallbackMethods)));
            lint_store.register_late_lint_pass(Box::new(|_| Box::new(NestedImports)));
            lint_store.register_late_lint_pass(Box::new(|_| Box::new(ModulePaths::new())));
            lint_store.register_late_lint_pass(Box::new(|_| Box::new(SuperImports)));
            lint_store.register_late_lint_pass(Box::new(|_| Box::new(UnloggedErrorReturns)));
        }));
    }
}

fn driver_main() {
    let mut args: Vec<String> = std::env::args().collect();
    // When cargo runs this binary as RUSTC_WORKSPACE_WRAPPER, it passes the
    // real rustc binary as the first argument (RUSTC_WRAPPER protocol) —
    // often as a bare "rustc" that only resolves via PATH and never as a
    // file relative to our cwd, and as "rustc.exe" on Windows. The embedded
    // compiler replaces it, so drop it by name, not by filesystem check.
    if args.len() > 2 &&
        std::path::Path::new(&args[1])
            .file_stem()
            .is_some_and(|name| name == "rustc")
    {
        args.remove(1);
    }
    if args.len() <= 1 || args.iter().any(|arg| arg == "-V") {
        println!(
            "cargo-sunbeam-lints {} (rustc {})",
            env!("CARGO_PKG_VERSION"),
            env!("SUNBEAM_RUSTC_COMMIT")
        );
        return;
    }
    // The binary lives in ~/.cargo/bin, not inside a toolchain layout, so
    // the embedded compiler cannot resolve std on its own. Our subcommand
    // passes --sysroot via RUSTFLAGS for its own `cargo check` flow; under
    // `cargo fix` (which invokes us directly, RUSTFLAGS not under our
    // control) the SYSROOT environment variable carries it — the same
    // convention clippy-driver honors.
    if !args.iter().any(|arg| arg == "--sysroot") &&
        let Some(sysroot) = std::env::var_os("SYSROOT")
    {
        args.extend([
            "--sysroot".into(),
            sysroot.into_string().unwrap_or_default(),
        ]);
    }
    // This nightly's driver entrypoint: takes `&[String]`, drops argv[0]
    // itself, and runs the embedded compiler with our callbacks behind
    // `&mut (dyn Callbacks + Send)`.
    let mut callbacks = HouseLints;
    let callbacks: &mut (dyn rustc_driver::Callbacks + Send) = &mut callbacks;
    rustc_driver::compiler_entrypoint(&args, callbacks);
}

// --- subcommand mode ----------------------------------------------------

fn subcommand_main() -> ExitCode {
    let mut manifest_path: Option<String> = None;
    let mut package: Option<String> = None;
    let mut workspace = false;
    let mut deny = false;
    let mut fix = false;
    let mut passthrough: Vec<String> = Vec::new();

    let mut argv = std::env::args().skip(1).peekable();
    // `cargo sunbeam-lints …` may forward the subcommand name as argv[1].
    if argv.peek().map(String::as_str) == Some("sunbeam-lints") {
        argv.next();
    }
    while let Some(arg) = argv.next() {
        match arg.as_str() {
            | "--manifest-path" => {
                manifest_path = Some(argv.next().expect("value for --manifest-path"))
            },
            | "-p" | "--package" => package = Some(argv.next().expect("value for -p")),
            | "--workspace" => workspace = true,
            | "--deny" => deny = true,
            | "--fix" => fix = true,
            | "-V" | "--version" => {
                println!(
                    "cargo-sunbeam-lints {} (rustc {})",
                    env!("CARGO_PKG_VERSION"),
                    env!("SUNBEAM_RUSTC_COMMIT")
                );
            },
            | "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            },
            | "--" => {
                passthrough.extend(argv);
                break;
            },
            | other => {
                eprintln!("error: unexpected argument `{other}`\n{USAGE}");
                return ExitCode::from(2);
            },
        }
    }

    if let Err(message) = toolchain_check() {
        eprintln!("error: {message}");
        return ExitCode::from(2);
    }

    let self_exe = std::env::current_exe().expect("could not resolve the binary's own path");

    let mut rustflags = std::env::var("RUSTFLAGS").unwrap_or_default();
    if !rustflags.is_empty() {
        rustflags.push(' ');
    }
    // The wrapper binary is not inside a toolchain layout, so the compiler
    // it embeds cannot find std by its own default sysroot resolution;
    // pass the active toolchain's sysroot explicitly.
    let sysroot = rustc_output(&["--print", "sysroot"]).trim().to_string();
    rustflags.push_str(&format!("--sysroot {sysroot}"));
    if deny {
        if fix {
            eprintln!(
                "error: --deny and --fix are mutually exclusive — cargo fix runs its own \
                 --cap-lints=warn, which would silently defeat the deny"
            );
            return ExitCode::from(2);
        }
        for lint in [
            "or_default_methods",
            "fallback_methods",
            "nested_imports",
            "module_paths",
            "super_imports",
            "unlogged_error_returns",
        ] {
            rustflags.push_str(&format!(" -D {lint}"));
        }
    }

    let mut command = Command::new("cargo");
    command.arg(if fix { "fix" } else { "check" });
    if workspace {
        command.arg("--workspace");
    }
    if let Some(package) = &package {
        command.arg("--package").arg(package);
    }
    if let Some(manifest_path) = &manifest_path {
        command.arg("--manifest-path").arg(manifest_path);
    }
    command.args(&passthrough);
    if fix {
        // cargo fix refuses to edit files when it cannot see a VCS; this
        // repo's VCS is invisible to it in the common xtask flow, so pass
        // the flag and rely on the ordinary rollback path (fix on a
        // committed tree).
        command.arg("--allow-no-vcs");
    }
    command
        .env_remove("CARGO")
        .env_remove("RUSTC")
        .env(DRIVER_ENV, "1")
        .env("RUSTC_WORKSPACE_WRAPPER", &self_exe);
    if fix {
        // cargo fix invokes the wrapper directly (autodetected via argv[1]);
        // the driver picks the sysroot up from the environment there, since
        // RUSTFLAGS here would fight cargo fix's own compilation flow.
        command.env("SYSROOT", &sysroot);
    } else {
        command.env("RUSTFLAGS", rustflags.trim());
    }

    match command.status() {
        | Ok(status) if status.success() => ExitCode::SUCCESS,
        | Ok(status) => {
            eprintln!(
                "error: compilation failed{}",
                status
                    .code()
                    .map(|code| format!(" with status {code}"))
                    .unwrap_or_default()
            );
            ExitCode::FAILURE
        },
        | Err(error) => {
            eprintln!("error: could not run cargo: {error}");
            ExitCode::FAILURE
        },
    }
}

fn toolchain_check() -> Result<(), String> {
    let baked = env!("SUNBEAM_RUSTC_COMMIT");
    let active = rustc_output(&["-vV"]);
    let active = active
        .lines()
        .find_map(|line| line.strip_prefix("commit-hash: "))
        .map(str::trim)
        .unwrap_or_default();
    if active != baked {
        return Err(format!(
            "this binary embeds rustc {baked}, but the active toolchain is {active}. \
             Reinstall under the active toolchain: RUSTC_BOOTSTRAP=1 cargo install --path <this crate>"
        ));
    }
    Ok(())
}

fn rustc_output(args: &[&str]) -> String {
    let output = Command::new("rustc")
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("could not run rustc {args:?}: {error}"));
    String::from_utf8(output.stdout).expect("rustc output is utf-8")
}
