#!/bin/sh
# SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
# Unit tests for the machine-generated-file classifiers (src/generated.rs).
#
# The crate's lib links rustc_private dylibs, which cannot link into a
# `cargo test` harness — that is why this file is pure `std` and its tests
# run standalone: `rustc --test` compiles the module as its own crate.
set -eu
cd "$(dirname "$0")/.."

: "${RUSTC_BOOTSTRAP:=1}"
export RUSTC_BOOTSTRAP

OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

rustc --test --edition 2024 src/generated.rs -o "$OUT/generated-test"
"$OUT/generated-test"
echo "unit-generated.sh: PASS"
