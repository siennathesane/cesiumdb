# sunbeam-lints

Sunbeam Labs lints, shipped as a compiled cargo subcommand. The `cargo
xtask lint` entry point builds it on demand and runs it over the crate:

```sh
cargo xtask lint            # build (cached) + run, house lints as hard errors
cargo xtask lint --fix      # apply machine-applicable fixes instead
cargo xtask lint --release  # build the driver in release first
cargo xtask lint -- --workspace
```

Everything after `--` is forwarded to the linter; `cargo sunbeam-lints -h`
lists its options.

## The lints

### `or_default_methods`

Forbids every method, associated function, free function, and trait item whose
name ends in `_or_default` — `unwrap_or_default`, `ok_or_default`,
`load_or_default`, and any future sibling — at **both call sites and
definitions**. The pattern-level generalization of exact-path
`disallowed-methods` lists in `clippy.toml` files: those lists only cover
entries someone enumerated by hand, so new std/deps methods slip in silently.

### `fallback_methods`

Forbids the fallback-hiding `Option`/`Result` combinators, receiver-resolved
to the std types themselves (a house `fn ok()` or `fn or()` never fires):

- `Option`: `unwrap_or`, `unwrap_or_else`, `or`, `or_else`, `map_or`,
  `map_or_else`, `get_or_insert`, `get_or_insert_with`,
  `get_or_insert_default`
- `Result`: the same minus the `get_or_insert*` trio, plus `ok`

House discipline is **`match`/`?`**: explicit branch arms keep control flow
imperative and machine-legible, and give the failure path a place to log.
`ok_or`/`ok_or_else` (which fabricate an *error*) are allowed; the
`*_or_default` family is owned by `or_default_methods` above; `Entry::or_insert`
and friends stay legal because the fallback is visible at the call site.

Escape hatch for justified exceptions, per site:

```rust
#[allow(or_default_methods, fallback_methods, nested_imports, module_paths, super_imports, unlogged_error_returns)] // justification
let port = config.port.unwrap_or(8080);
```

### `nested_imports`

All imports must be at the **top of the file** (or the top of a nested inline
module). `use` declarations at the point of use are forbidden:

```rust
fn main() {
    use std::collections::HashMap; // forbidden: import is nested inside a body
    let _: HashMap<u32, u32> = HashMap::new();
}
```

Scattered imports hide a file's dependency surface; the top of the file is
the one place that shows everything the file touches.

### `module_paths`

No module layers inside inline paths. At a use site — expressions, patterns,
types, struct literals — a path must **start at the imported item**:

```rust
let ord = std::sync::atomic::Ordering::Relaxed;   // forbidden: four layers
let ord = atomic::Ordering::Relaxed;              // forbidden: one layer
let ord = Ordering::Relaxed;                      // ok: item + associated
let ord = Relaxed;                                // ok: imported variant
```

`crate::`/`self::`/`super::` prefixes count as module layers — import the
item instead. `ok_or`-style error fabrication and the `*_or_default` family
have their own lints; this one is purely about where paths start.

### `super_imports`

Governs `super::` imports:

- `use super::super::…;` — climbing more than one level — is forbidden
  everywhere.
- `use super::*;` is allowed **only inside test contexts**: `#[cfg(test)]`
  modules, `#[test]` functions, or `#[cfg(test)]`-gated uses. The house
  idiom for tests is exactly `mod tests { use super::*; }`.
- Plain `use super::Item;` at the top of a child module stays legal.

### `unlogged_error_returns`

Every explicit error return — `return Err(…)`, a tail `Err(…)`, or a bare
`Err(…)` match arm — must be **narrated by an `error!`-level log in the same
block**, before the return:

```rust
if port.is_none() {
    return Err(ConfigError::MissingPort);      // forbidden: silent error
}
if port.is_none() {
    tracing::error!("no port configured");     // ok: narrated where it happens
    return Err(ConfigError::MissingPort);
}
```

A `warn!`/`info!`/`debug!` does not satisfy the lint: house policy is that
errors are *error-logged* where they are handed upward, so the operator sees
the failure at the level it happened. Detection is by macro name through
expansion, so any facade works (`tracing::error!`, `log::error!`, a house
`error!` shim); `error_span!` opens a span without emitting an event and does
not count.

Deliberately exempt: `?` propagation (it bubbles an already-constructed
error — only sites that *construct and return* an `Err` are checked),
macro-generated returns (`bail!`, `ensure!` — that policy belongs to the
macro's author), bare `|e| Err(rewrite(e))` closures (error transformation,
not fabrication), and bare `Err(…)` arms of non-tail matches (the value is
consumed locally; the `fallback_methods` autofix produces exactly that
shape).

## Autofix

`nested_imports` and the **lazy subset** of `fallback_methods` carry
machine-applicable suggestions; cargo's own rustfix engine applies them:

```sh
cargo xtask lint --fix
```

This drives `cargo fix` with the linter installed as
`RUSTC_WORKSPACE_WRAPPER`, so the full machinery applies: up to four rounds,
overlap resolution, a final verification compile, and revert-on-breakage
unless `--broken-code`. The wrapper is autodetected when cargo invokes the
binary directly, so plain `cargo fix` recipes work too.

What gets fixed, and what deliberately doesn't:

| site | fix |
|---|---|
| `nested_imports` | moved to the top of the enclosing module (multipart: insert above the module's first item in the file, delete in place) |
| `unwrap_or_else`, `or_else`, `map_or_else`, `ok` | rewritten to an explicit `match` with identical evaluation order |
| `unwrap_or`, `or`, `map_or` | **no fix** — the rewrite would move an eager argument into a lazy arm: a behavior change |
| `get_or_insert*` | **no fix** — mutates in place; not expressible as an expression rewrite |
| `*_or_default` calls | **no fix** — the replacement must be a constructed, logged fallback (that's the policy) |

The subcommand passes `--allow-no-vcs` automatically (cargo's VCS gate
cannot see this repo's VCS) — fix on a **committed** tree; rollback is git's.
`--deny` and `--fix` are mutually exclusive (cargo fix runs with its own
`--cap-lints=warn`, which would silently defeat the deny).

## Install & toolchain pinning

The binary is ABI-pinned to the toolchain it was built against (it links that
toolchain's `librustc_driver`, and an rpath to the toolchain's `lib/` is baked
in at build time). Before linting, the subcommand compares the baked rustc
commit hash against the active toolchain and refuses to run on drift.

`cargo xtask lint` handles all of this: it builds the driver under the
repo-root-pinned toolchain and fails with the reinstall command if the
toolchain has drifted. Manual equivalent:

```sh
rustup component add rustc-dev --toolchain nightly
RUSTC_BOOTSTRAP=1 cargo build --manifest-path tools/lints
tools/lints/target/debug/cargo-sunbeam-lints --deny
```

That single binary is the whole tool. It is the cargo subcommand *and* the
compiler driver: the lints are compiled into it, and when cargo invokes it as
`RUSTC_WORKSPACE_WRAPPER` it behaves as the compiler with the lints
registered into the `LintStore` — the same architecture as `clippy-driver`,
minus any dylib loading. No dylint machinery, no lint dylibs, no per-machine
driver builds.

## Integration with the standard clippy process

`cargo clippy` runs only the lints compiled into `clippy-driver` itself —
third-party lints cannot ride inside it (that would require dylib injection,
i.e. exactly the dylint machinery this crate dropped). The house therefore
runs two lanes, which is one command each:

```sh
cargo clippy --all-targets --locked   # clippy policy (workspace lints + clippy.toml)
cargo xtask lint                      # house lints (this crate)
```

The two are complementary: clippy owns `unwrap_used`/`expect_used` and the
`clippy.toml` lists; the house lints own the pattern-level `*_or_default`
ban and the `match`-only combinator discipline, and run identically on every
machine with no per-machine state.

## Layout & invariants

- Lives under `tools/lints` — a compiled cargo subcommand with its own
  empty `[workspace]`: it must not join the root workspace (its
  rustc-private dependency universe is ABI-pinned to the toolchain, not to
  the workspace lockfile). The nested `[workspace]` table excludes it from
  the root automatically.
- Zero crates.io dependencies: everything is hand-rolled against the pinned
  toolchain's private crates. Builds offline.
- `[profile.release] strip = "none"` is load-bearing: cargo's release strip
  can mis-align the symbol string table, which macOS 26+ dyld refuses
  ("mis-aligned LINKEDIT string pool").

## Verification

`tests/verify.sh` builds the binary and runs it over `tests/fixture`, diffing
all diagnostics against a golden file: every EXPECT site must fire (method,
associated, free, and UFCS calls; all definition forms; every banned
combinator) and every CLEAN site must stay silent (house `ok`/`or` methods,
`ok_or_else`, predicates, explicit `match`/`if let`).

`tests/verify-fix.sh` runs the autofix path end to end: it copies the fixture
to a temp tree, drives `cargo fix` through the subcommand until the source
stops changing, and diffs the result against `tests/fixture/EXPECTED.fixed` —
machine-applicable rewrites applied byte-for-byte, non-fixable sites
untouched.

`tests/unit-generated.sh` unit-tests the machine-generated-file classifiers
standalone (`rustc --test`, pure `std`).

```sh
tests/verify.sh && tests/verify-fix.sh && tests/unit-generated.sh
```
