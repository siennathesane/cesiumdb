#!/bin/sh
# SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
# Verifies both house lints end to end, exactly as a user would run them:
# builds the cargo-sunbeam-lints binary, runs it as a subcommand over
# tests/fixture, and diffs the diagnostics against EXPECTED.out (one golden
# line per EXPECT site; CLEAN sites must stay silent).
set -eu
cd "$(dirname "$0")/.."

: "${RUSTC_BOOTSTRAP:=1}"
export RUSTC_BOOTSTRAP

ACTUAL=$(mktemp)
trap 'rm -f "$ACTUAL"' EXIT

# Cargo replays cached diagnostics when the fixture unit is fresh, which
# would silently test the previous binary's output — force a real check.
touch tests/fixture/src/main.rs

cargo run -q -- --manifest-path tests/fixture/Cargo.toml 2>&1 \
    | grep -E '^(warning: |[[:space:]]*--> )' > "$ACTUAL"

if diff -u tests/fixture/EXPECTED.out "$ACTUAL"; then
    echo "verify.sh: PASS"
else
    echo "verify.sh: FAIL — lint output diverged from tests/fixture/EXPECTED.out" >&2
    echo "verify.sh: if the change is intended, regenerate EXPECTED.out and review the diff" >&2
    exit 1
fi
