// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Bakes two facts about the toolchain compiling this package into the
//! binary:
//!
//! * `CESIUM_RUSTC_COMMIT` — the rustc commit hash. The binary embeds the
//!   compiler (links `librustc_driver`), so it can only lint with the toolchain
//!   it was built against; the subcommand compares this hash against the active
//!   toolchain and refuses to run a mismatched binary.
//! * an rpath to the toolchain's `lib/` directory, so the runtime loader finds
//!   `librustc_driver` on both macOS and Linux without environment setup.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let rustc_output = |args: &[&str]| {
        let output = Command::new(&rustc)
            .args(args)
            .output()
            .unwrap_or_else(|e| panic!("could not run {rustc}: {e}"));
        assert!(
            output.status.success(),
            "{rustc} {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).expect("rustc output is utf-8")
    };

    let version = rustc_output(&["-vV"]);
    let commit = version
        .lines()
        .find_map(|line| line.strip_prefix("commit-hash: "))
        .map(str::trim)
        .filter(|hash| !hash.is_empty() && *hash != "unknown")
        .expect("could not determine the rustc commit hash")
        .to_string();
    println!("cargo:rustc-env=CESIUM_RUSTC_COMMIT={commit}");

    let sysroot = rustc_output(&["--print", "sysroot"]);
    let sysroot = sysroot.trim();
    assert!(!sysroot.is_empty(), "empty rustc sysroot");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{sysroot}/lib");
}
