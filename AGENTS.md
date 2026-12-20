# CesiumDB

This is an advanced LSM-tree database designed to maximumize performance.

Under no circumstances are you allowed to lower, work around, or otherwise make an attempt to escape linting or testing requirements.

# Licensing

CesiumDB is distributed under an OSI-compatible license. However, the callgraph & linter tools are proprietary, source-available, non-modifiable, and non-distributable. You may not modify or distribute the callgraph & linter tools in any way.

The tools are licensed under the Sunbeam Labs Source-Available License 1.0 (`LicenseRef-Sunbeam-Source-Available`): `sunbeam-callgraph` in `tools/callgraph/`, `sunbeam-lints` in `tools/lints/` — each directory carries the full license text in its LICENSE file.

# Testing

This project uses nextest, a next-generation test runner for Rust. To run tests, use: `cargo nextest run --no-fail-fast`.

There must be >= 95% unit test coverage for all code. To check coverage, use: `cargo nextest run --no-fail-fast --coverage`.

# Lints

All lints are enforced by default with `cargo clippy -D warnings`. To run the linter, use: `cargo xtask lint`. To fix automatically fixable lints, use: `cargo xtask lint --fix`.

# Hooks

You may reference the code quality rules in the lefthook.yml file.
