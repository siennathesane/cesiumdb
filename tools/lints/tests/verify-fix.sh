#!/bin/sh
# SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
# Verifies the autofix path end to end: copies the fixture to a temp tree,
# runs `cargo sunbeam-lints --fix` against it (the real cargo fix + rustfix
# engine, exactly as a user would), and diffs the fixed source against
# EXPECTED.fixed. Machine-applicable suggestions must be applied; eager
# combinators, non-fixable closure shapes, and unlogged returns must remain
# untouched (their warnings stay, their code doesn't move).
set -eu
cd "$(dirname "$0")/.."

: "${RUSTC_BOOTSTRAP:=1}"
export RUSTC_BOOTSTRAP

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

cp -R tests/fixture/. "$TMP/"
rm -rf "$TMP/target"

# Fix runs are idempotent by construction (applied sites stop warning), and
# overlapping crate-top anchors resolve across cargo fix's retry rounds, so
# loop until the source is stable — max 3 to catch non-convergence.
for i in 1 2 3; do
    cp "$TMP/src/main.rs" "$TMP/main.rs.round$i.before"
    cargo run -q -- --fix --manifest-path "$TMP/Cargo.toml" > /dev/null 2>&1 || true
    if cmp -s "$TMP/main.rs.round$i.before" "$TMP/src/main.rs"; then
        break
    fi
done

if diff -u tests/fixture/EXPECTED.fixed "$TMP/src/main.rs"; then
    echo "verify-fix.sh: PASS"
else
    echo "verify-fix.sh: FAIL — applied fixes diverged from tests/fixture/EXPECTED.fixed" >&2
    echo "verify-fix.sh: if the change is intended, regenerate EXPECTED.fixed and review the diff" >&2
    exit 1
fi
