// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available

//! Sunbeam Labs house lints.
//!
//! Hosts the house lints:
//!
//! * `or_default_methods` — forbids every `*_or_default` method at call sites
//!   and definitions; the pattern-level generalization of the exact-path
//!   `disallowed-methods` lists kept in per-component `clippy.toml` files.
//! * `fallback_methods` — forbids the fallback-hiding `Option`/`Result`
//!   combinators (`unwrap_or*`, `or`/`or_else`, `map_or*`, `get_or_insert*`,
//!   `Result::ok`). House discipline is `match`/`?`: explicit branch arms are
//!   the sustainable form of Rust for machines — greppable,
//!   side-effect-transparent, and impossible to misread.
//! * `nested_imports` — all imports must be at the top of the file (or the top
//!   of a nested inline module). Last-mile imports at the point of use are the
//!   tell of machine-generated code.
//! * `module_paths` — no module layers inside inline paths. At a use site a
//!   path must start at the imported item: `Ordering::Relaxed` or `Relaxed`,
//!   never `atomic::Ordering::Relaxed` or
//!   `std::sync::atomic::Ordering::Relaxed`.
//! * `super_imports` — `super::super` is never allowed, and `use super::*;` is
//!   reserved for test modules (`#[cfg(test)]` / `#[test]`).
//! * `unlogged_error_returns` — an error must be narrated where it is returned:
//!   every explicit `return Err(…)` / tail `Err(…)` needs a preceding
//!   `error!`-level log in the same block. `warn!`/`info!` don't count, and
//!   neither does a log in a different branch.
//!
//! `nested_imports` and the lazy subset of `fallback_methods` carry
//! machine-applicable autofixes: run `cargo sunbeam-lints --fix` (or
//! `cargo xtask lint --fix`) and the
//! driver's suggestions are applied by cargo's rustfix engine (see README).
//!
//! Run with:
//!
//! ```text
//! cargo sunbeam-lints --manifest-path <path> [--deny | --fix]
//! ```
//!
//! See this crate's README for recipes and the fixture test.
//!
//! The lints are linked directly into the `cargo-sunbeam-lints` binary
//! (`src/main.rs`), which embeds the compiler driver — no dylint, no lint
//! dylibs, and zero crates.io dependencies, so the
//! tool builds offline against the pinned toolchain.

#![feature(rustc_private)]
#![feature(default_field_values)]
#![warn(unused_extern_crates)]

// NOTE: `rustc_driver` is linked by the binary (src/main.rs), which hosts
// the driver; this library only needs the lint-session-facing crates.
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_errors;
extern crate rustc_hir;
extern crate rustc_lint;
extern crate rustc_lint_defs;
extern crate rustc_span;

use rustc_hir as hir;
use rustc_hir::{
    ExprKind,
    TraitItemKind,
    def::{
        DefKind,
        Res,
    },
    intravisit::{
        self,
        FnKind,
        Visitor,
    },
};
use rustc_lint::{
    Applicability,
    LateContext,
    Lint,
    LintContext,
};
use rustc_span::{
    ExpnKind,
    FileName,
    Span,
    Symbol,
    symbol::Ident,
};

mod generated;
use generated::{
    is_attr_anchored_line,
    is_generated_content_cached,
    is_generated_path,
};

const SUFFIX: &str = "_or_default";

const HELP: &str = "house policy: failures and absence are addressed explicitly \
                    — match, `?`, or `unwrap_or_else` with a logged, constructed fallback — never \
                    a silently fabricated `Default` value";

const FALLBACK_HELP: &str = "house policy: no combinator shortcuts — branch \
                             explicitly with `match`, `?`, or `if let` so both outcomes are \
                             visible arms";

fn has_or_default_suffix(ident: Ident) -> bool {
    ident.name.as_str().ends_with(SUFFIX)
}

/// True when `span` lives in machine-generated source: a file under cargo's
/// build-script output (`…/build/<crate>-<hash>/out/…`) or a file whose
/// header carries a `@generated` marker (prost-build and tonic-prost-build
/// both emit one). The three style lints (module_paths,
/// nested_imports, super_imports) skip such files: their rules exist for the
/// dependency surface of handwritten logic, generated output has none, and
/// both generator families deliberately emit fully-qualified paths and
/// body-level imports — no generator can comply, and per-instance
/// allowances are forbidden anywhere in the tree. Semantic lints
/// (or_default_methods, fallback_methods, unlogged_error_returns) stay global:
/// if a generator ever emitted such a construct the finding is real.
fn is_generated(cx: &LateContext<'_>, span: Span) -> bool {
    let FileName::Real(real) = cx.sess().source_map().span_to_filename(span) else {
        return false;
    };
    // Remapped paths (vendored/remote sources) carry no local path; they are
    // treated as handwritten on purpose — the carve-out must never swallow
    // real code because a path could not be inspected.
    let Some(path) = real.local_path() else {
        return false;
    };
    if is_generated_path(path) {
        return true;
    }
    is_generated_content_cached(path)
}

/// True when the path's span opens on an attribute line in the source file —
/// the ModulePaths guard for derive/attribute-macro artifacts (see
/// [`generated::is_attr_anchored_line`]). Unreadable sources stay handwritten,
/// matching [`is_generated`]'s discipline: the carve-out must never swallow
/// real code because a line could not be inspected.
fn is_attr_anchored(cx: &LateContext<'_>, span: Span) -> bool {
    let sm = cx.sess().source_map();
    // `lookup_char_pos` gives the 1-based line plus its file; `get_line` is
    // 0-based and yields `Option<Cow<'_, str>>`.
    let loc = sm.lookup_char_pos(span.source_callsite().lo());
    let line_index = loc.line.saturating_sub(1);
    let Some(text) = loc.file.get_line(line_index) else {
        return false;
    };
    is_attr_anchored_line(&text)
}

rustc_lint_defs::declare_lint! {
    /// ### What it does
    /// Forbids every `*_or_default` method — `unwrap_or_default`,
    /// `ok_or_default`, `load_or_default`, and any future sibling — at both
    /// call sites and definitions (free functions, associated functions,
    /// inherent methods, and trait items). This is the pattern-level
    /// generalization of the exact-path `disallowed-methods` lists in
    /// per-component `clippy.toml` files, which silently miss anything the
    /// list author didn't enumerate.
    ///
    /// ### Why is this bad?
    /// A `*_or_default` call fabricates a value out of `Default` behind an
    /// innocent-looking suffix. House policy requires the
    /// fallback to be explicit and logged; a quietly invented default hides
    /// exactly the failure the policy exists to surface.
    ///
    /// ### Example
    /// ```rust
    /// let port = config.port.unwrap_or_default();
    /// ```
    /// Use instead:
    /// ```rust
    /// let port = config.port.unwrap_or_else(|| {
    ///     tracing::warn!("no port configured, using 8080");
    ///     8080
    /// });
    /// ```
    pub OR_DEFAULT_METHODS,
    Warn,
    "`*_or_default` methods are forbidden: construct the fallback explicitly instead of pulling it from `Default`",
}

rustc_lint_defs::declare_lint! {
    /// ### What it does
    /// Forbids the fallback-hiding `Option`/`Result` combinators, resolved
    /// to the std types themselves (house methods with the same names are
    /// untouched):
    ///
    /// `unwrap_or`, `unwrap_or_else`, `or`, `or_else`, `map_or`,
    /// `map_or_else`, `get_or_insert`, `get_or_insert_with`,
    /// `get_or_insert_default` on `Option`; the same minus the
    /// `get_or_insert*` trio plus `ok` on `Result`.
    ///
    /// ### Why is this bad?
    /// Every one of these buries one branch — the fallback, or the error —
    /// inside a method call. House discipline is `match`/`?`:
    /// explicit branch arms keep control flow imperative and
    /// machine-legible, and give the failure path a place to log. `*_or_default`
    /// members of the same family are banned by `or_default_methods`;
    /// `ok_or`/`ok_or_else` (which fabricate an *error*) are allowed.
    ///
    /// ### Example
    /// ```rust
    /// let port = config.port.unwrap_or(8080);
    /// ```
    /// Use instead:
    /// ```rust
    /// let port = match config.port {
    ///     Some(p) => p,
    ///     None => {
    ///         tracing::warn!("no port configured, using 8080");
    ///         8080
    ///     }
    /// };
    /// ```
    pub FALLBACK_METHODS,
    Warn,
    "fallback-hiding `Option`/`Result` combinators are forbidden: handle both branches with an explicit `match`",
}

rustc_lint_defs::declare_lint! {
    /// ### What it does
    /// `use` declarations are only allowed at the top of the file (or the
    /// top of a nested inline module). Imports at the point of use — the
    /// "last mile" style typical of machine-generated code — are forbidden.
    ///
    /// ### Why is this bad?
    /// Scattered imports hide a file's dependency surface: you cannot see
    /// what a file touches without reading every body, and
    /// machine-generated code habitually re-imports the same items
    /// function after function.
    ///
    /// ### Example
    /// ```rust
    /// fn main() {
    ///     use std::collections::HashMap; // forbidden
    ///     let _: HashMap<u32, u32> = HashMap::new();
    /// }
    /// ```
    pub NESTED_IMPORTS,
    Warn,
    "all imports must be at the top of the file: no `use` declarations inside bodies",
}

rustc_lint_defs::declare_lint! {
    /// ### What it does
    /// Forbids module layers inside inline paths at use sites — expressions,
    /// patterns, types, struct literals, and macro paths. An inline path
    /// must start at the imported item: `Ordering::Relaxed` and `Relaxed`
    /// are fine; `atomic::Ordering::Relaxed` and
    /// `std::sync::atomic::Ordering::Relaxed` are not. `crate::`/`self::`/
    /// `super::`-prefixed paths count as module layers too.
    ///
    /// ### Why is this bad?
    /// Spelled-out paths at every use site are the other half of the
    /// machine-generated import style: they bury the dependency surface in
    /// the middle of the logic instead of declaring it once, at the top.
    ///
    /// ### Example
    /// ```rust
    /// let _ = std::mem::size_of::<u8>();
    /// ```
    /// Use instead:
    /// ```rust
    /// use std::mem;
    /// // …still no: `mem::size_of` is a module layer. Import the item:
    /// use std::mem::size_of;
    /// let _ = size_of::<u8>();
    /// ```
    pub MODULE_PATHS,
    Warn,
    "no module layers in inline paths: import the item and start the path at its name",
}

rustc_lint_defs::declare_lint! {
    /// ### What it does
    /// Governs `super::` imports. Climbing more than one level
    /// (`use super::super::…;`) is forbidden everywhere. The parent glob
    /// `use super::*;` is allowed only inside test contexts — modules gated
    /// with `#[cfg(test)]` or functions marked `#[test]` (including uses
    /// that are themselves `#[cfg(test)]`-gated).
    ///
    /// ### Why is this bad?
    /// `super::super` couples a module to its grandparent's internals, and a
    /// production glob re-imports everything the parent ever imports; both
    /// are shortcuts that make the dependency surface unreadable. Tests are
    /// the sanctioned exception — `use super::*;` in a test module is the
    /// house idiom.
    ///
    /// ### Example
    /// ```rust
    /// mod outer {
    ///     mod inner {
    ///         use super::super::Config; // forbidden
    ///     }
    /// }
    /// ```
    pub SUPER_IMPORTS,
    Warn,
    "`super::super` is never allowed; `use super::*;` is only allowed in test modules",
}

/// Minimal reimplementation of clippy_utils' `span_lint_and_help` against
/// the 1.96 decorator-style `LintContext` API (via `rustc_errors`'
/// closure-to-decorator adapter), so this crate needs no crates.io
/// dependency on clippy_utils.
fn span_lint_and_help(
    cx: &LateContext<'_>,
    lint: &'static Lint,
    span: Span,
    msg: &str,
    help: &str,
) {
    // Owned, because the decorator must be valid for the diagnostic's
    // higher-ranked lifetime and must not capture borrowed locals.
    let msg = msg.to_string();
    let help = help.to_string();
    cx.opt_span_lint(
        lint,
        Some(span),
        rustc_errors::DiagDecorator(move |diag| {
            diag.primary_message(msg);
            diag.help(help);
        }),
    );
}

/// Same decorator plumbing as `span_lint_and_help`, but attaching a single
/// machine-style span suggestion — the shape cargo's rustfix engine reads
/// out of the JSON diagnostics to apply `--fix` rewrites.
#[allow(clippy::too_many_arguments)]
fn span_lint_and_sugg(
    cx: &LateContext<'_>,
    lint: &'static Lint,
    span: Span,
    msg: &str,
    help: &str,
    sugg: String,
    applicability: Applicability,
) {
    // Owned, so the decorator is valid for the diagnostic's higher-ranked
    // lifetime and captures nothing borrowed.
    let msg = msg.to_string();
    let help = help.to_string();
    cx.opt_span_lint(
        lint,
        Some(span),
        rustc_errors::DiagDecorator(move |diag| {
            diag.primary_message(msg);
            diag.span_suggestion_verbose(span, help, sugg, applicability);
        }),
    );
}

/// Multi-part suggestion: several (span → replacement) edits applied as one
/// unit — the shape rustfix uses for move-style rewrites (insert above the
/// anchor, delete the original site).
fn span_lint_multipart_and_sugg(
    cx: &LateContext<'_>,
    lint: &'static Lint,
    span: Span,
    msg: &str,
    help: &str,
    parts: Vec<(Span, String)>,
    applicability: Applicability,
) {
    let msg = msg.to_string();
    let help = help.to_string();
    cx.opt_span_lint(
        lint,
        Some(span),
        rustc_errors::DiagDecorator(move |diag| {
            diag.primary_message(msg);
            diag.multipart_suggestion(help, parts, applicability);
        }),
    );
}

fn lint_use(cx: &LateContext<'_>, lint: &'static Lint, span: Span, kind: &str, name: Symbol) {
    span_lint_and_help(
        cx,
        lint,
        span,
        &format!("use of forbidden `*_or_default` {kind} `{name}`"),
        HELP,
    );
}

fn lint_def(cx: &LateContext<'_>, span: Span, verb: &str, ident: Ident) {
    span_lint_and_help(
        cx,
        OR_DEFAULT_METHODS,
        span,
        &format!("{verb} of forbidden `*_or_default` fn `{}`", ident.name),
        HELP,
    );
}

/// Same helper as clippy_utils' `qpath_res`: a fully resolved path carries its
/// resolution; a type-relative one (`Type::assoc_fn`) needs typeck.
/// Unresolvable paths yield `Res::Err` and are skipped, which keeps
/// macro-adjacent and generic call sites free of false positives.
fn qpath_res(cx: &LateContext<'_>, qpath: hir::QPath<'_>, id: hir::HirId) -> Res {
    match qpath {
        | hir::QPath::Resolved(_, path) => path.res,
        | hir::QPath::TypeRelative(_, _) => cx.typeck_results().qpath_res(&qpath, id),
    }
}

pub struct OrDefaultMethods;

impl rustc_lint::LintPass for OrDefaultMethods {
    fn name(&self) -> &'static str {
        "or_default_methods"
    }

    fn get_lints(&self) -> Vec<&'static Lint> {
        vec![OR_DEFAULT_METHODS]
    }
}

impl<'tcx> rustc_lint::LateLintPass<'tcx> for OrDefaultMethods {
    fn check_expr(&mut self, cx: &LateContext<'tcx>, expr: &'tcx hir::Expr<'tcx>) {
        if expr.span.from_expansion() {
            return;
        }
        match expr.kind {
            // `receiver.method_or_default(...)`
            | ExprKind::MethodCall(segment, ..) => {
                if has_or_default_suffix(segment.ident) {
                    lint_use(
                        cx,
                        OR_DEFAULT_METHODS,
                        segment.ident.span,
                        "method",
                        segment.ident.name,
                    );
                }
            },
            // `Type::assoc_or_default(...)`, `free_or_default(...)`, and UFCS
            // forms (`<Option<u32>>::unwrap_or_default(x)`).
            | ExprKind::Call(callee, _) => {
                if let ExprKind::Path(qpath) = callee.kind {
                    let res = qpath_res(cx, qpath, callee.hir_id);
                    if let Res::Def(DefKind::Fn | DefKind::AssocFn, did) = res {
                        let name = cx.tcx.item_name(did);
                        if name.as_str().ends_with(SUFFIX) {
                            lint_use(cx, OR_DEFAULT_METHODS, callee.span, "function", name);
                        }
                    }
                }
            },
            | _ => {},
        }
    }

    // Definitions: free functions and method bodies (including trait methods
    // with a default body).
    fn check_fn(
        &mut self,
        cx: &LateContext<'tcx>,
        kind: FnKind<'tcx>,
        _decl: &'tcx hir::FnDecl<'tcx>,
        _body: &'tcx hir::Body<'tcx>,
        span: Span,
        _def_id: rustc_span::def_id::LocalDefId,
    ) {
        if span.from_expansion() {
            return;
        }
        let ident = match kind {
            | FnKind::ItemFn(ident, _, _) | FnKind::Method(ident, _) => ident,
            | FnKind::Closure => return,
        };
        if has_or_default_suffix(ident) {
            lint_def(cx, ident.span, "definition", ident);
        }
    }

    // Trait declarations without a body (ones with a body hit check_fn).
    fn check_trait_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx hir::TraitItem<'tcx>) {
        if item.span.from_expansion() {
            return;
        }
        if let TraitItemKind::Fn(_, hir::TraitFn::Required(_)) = item.kind &&
            has_or_default_suffix(item.ident)
        {
            lint_def(cx, item.ident.span, "declaration", item.ident);
        }
    }
}

/// Short names of the banned combinators; the receiver check below pins them
/// to the std types, so a house `fn ok()` or `fn or()` never fires.
const FALLBACK_NAMES: &[&str] = &[
    "unwrap_or",
    "unwrap_or_else",
    "or",
    "or_else",
    "map_or",
    "map_or_else",
    "get_or_insert",
    "get_or_insert_with",
    "get_or_insert_default",
    "ok",
];

/// Fully-qualified paths of the banned std combinators. `map_or_default`,
/// `unwrap_or_default`, and `Entry::or_default` are deliberately absent —
/// `or_default_methods` already owns the whole `*_or_default` family.
///
/// Matching is structural, not exact: on the 1.96 driver `def_path_str`
/// renders core items with the `std::` prefix and generic parameters
/// (`std::option::Option::<T>::unwrap_or`), so the receiver check below
/// requires a std/core prefix plus the `option::Option`/`result::Result`
/// infix instead of comparing whole paths.
fn is_std_option_or_result_method(path: &str) -> bool {
    let std_prefix = path.starts_with("core::") || path.starts_with("std::");
    let option_or_result =
        path.contains("::option::Option::") || path.contains("::result::Result::");
    std_prefix && option_or_result
}

fn is_fallback_candidate(name: Symbol) -> bool {
    FALLBACK_NAMES.contains(&name.as_str())
}

pub struct FallbackMethods;

impl rustc_lint::LintPass for FallbackMethods {
    fn name(&self) -> &'static str {
        "fallback_methods"
    }

    fn get_lints(&self) -> Vec<&'static Lint> {
        vec![FALLBACK_METHODS]
    }
}

impl FallbackMethods {
    /// Shared gate + emission for one call site — `receiver.name(rest…)` in
    /// method-call or UFCS form. Warns on every std `Option`/`Result`
    /// combinator in the ban list and, for the lazy subset, attaches a
    /// machine-applicable explicit-`match` expansion.
    fn check_site(
        &self,
        cx: &LateContext<'_>,
        span: Span,
        receiver: &hir::Expr<'_>,
        rest: &[hir::Expr<'_>],
        name: Symbol,
        did: rustc_span::def_id::DefId,
    ) {
        let path = cx.tcx.def_path_str(did);
        if !is_std_option_or_result_method(&path) {
            return;
        }
        let pretty = pretty_combinator_path(&path);
        let msg = format!("use of fallback combinator `{pretty}`");
        match fallback_match_fix(cx, receiver, rest, name, &path) {
            | Some((fix, applicability)) => span_lint_and_sugg(
                cx,
                FALLBACK_METHODS,
                span,
                &msg,
                FIX_HELP,
                fix,
                applicability,
            ),
            | None => span_lint_and_help(cx, FALLBACK_METHODS, span, &msg, FALLBACK_HELP),
        }
    }
}

/// `std::option::Option::<T>::unwrap_or` → `Option::unwrap_or`: strips the
/// crate prefix and generic parameters so diagnostics (and golden files)
/// stay stable across toolchains.
fn pretty_combinator_path(path: &str) -> String {
    let start = path
        .find("::option::Option::")
        .map(|i| i + "::option::".len())
        .or_else(|| {
            path.find("::result::Result::")
                .map(|i| i + "::result::".len())
        })
        .unwrap_or(0);
    let tail = &path[start..];
    let mut out = String::with_capacity(tail.len());
    let mut depth = 0usize;
    for c in tail.chars() {
        match c {
            | '<' => depth += 1,
            | '>' => depth = depth.saturating_sub(1),
            | _ if depth == 0 => out.push(c),
            | _ => {},
        }
    }
    // Removing `<T>` from `Option::<T>::unwrap_or` leaves `Option::::…`.
    while let Some(i) = out.find(":::") {
        out.replace_range(i..i + 3, "::");
    }
    out
}

impl<'tcx> rustc_lint::LateLintPass<'tcx> for FallbackMethods {
    fn check_expr(&mut self, cx: &LateContext<'tcx>, expr: &'tcx hir::Expr<'tcx>) {
        if expr.span.from_expansion() {
            return;
        }
        match expr.kind {
            // `receiver.unwrap_or(...)` — typeck carries the resolved method,
            // through autoref and generics, so only std's own defs match.
            | ExprKind::MethodCall(segment, receiver, args, _) => {
                if is_fallback_candidate(segment.ident.name) &&
                    let Some(did) = cx.typeck_results().type_dependent_def_id(expr.hir_id)
                {
                    self.check_site(cx, expr.span, receiver, args, segment.ident.name, did);
                }
            },
            // `Option::unwrap_or(x)` and UFCS `<Option<u32>>::unwrap_or(x)`.
            // Same name gate as the method arm — without it, path calls of
            // `*_or_default` methods would double-fire alongside
            // `or_default_methods`.
            | ExprKind::Call(callee, args) => {
                if let ExprKind::Path(qpath) = callee.kind &&
                    let Res::Def(DefKind::Fn | DefKind::AssocFn, did) =
                        qpath_res(cx, qpath, callee.hir_id) &&
                    is_fallback_candidate(cx.tcx.item_name(did)) &&
                    let Some(receiver) = args.first()
                {
                    let name = cx.tcx.item_name(did);
                    self.check_site(cx, expr.span, receiver, &args[1..], name, did);
                }
            },
            | _ => {},
        }
    }
}

/// The lazy subset of the ban list: the closures these take are already
/// evaluated at most once, on the fallback branch, so an explicit `match`
/// expansion preserves evaluation order. The eager combinators
/// (`unwrap_or`, `or`, `map_or`, `get_or_insert*`) would move an argument
/// out of its eager evaluation position — a behavior change — and get no
/// suggestion; `get_or_insert*` additionally mutates in place, which no
/// expression-level rewrite can express.
const FIXABLE_NAMES: &[&str] = &["unwrap_or_else", "or_else", "map_or_else", "ok"];

const FIX_HELP: &str = "replace with an explicit `match`";

/// Build the explicit-`match` replacement for a fixable lazy combinator
/// site, or `None` to leave the site warning-only (eager combinators, and
/// closures whose parameter can't be transplanted into the match arm).
fn fallback_match_fix(
    cx: &LateContext<'_>,
    receiver: &hir::Expr<'_>,
    rest: &[hir::Expr<'_>],
    name: Symbol,
    path: &str,
) -> Option<(String, Applicability)> {
    if !FIXABLE_NAMES.contains(&name.as_str()) || receiver.span.from_expansion() {
        return None;
    }
    // A scrutinee rooted at a place or a single call evaluates exactly once,
    // like the method form; anything more exotic stays MaybeIncorrect so
    // rustfix defers to a human.
    let applicability = match receiver.kind {
        | ExprKind::Path(_) |
        ExprKind::Field(..) |
        ExprKind::Unary(..) |
        ExprKind::MethodCall(..) |
        ExprKind::Call(..) => Applicability::MachineApplicable,
        | _ => Applicability::MaybeIncorrect,
    };
    let recv = cx.sess().source_map().span_to_snippet(receiver.span).ok()?;
    let is_option = path.contains("::option::Option::");
    let sugg = match (name.as_str(), rest) {
        | ("unwrap_or_else", [fallback]) => {
            let (binding, body) = parse_closure(cx, fallback)?;
            match (is_option, binding) {
                | (true, _) => format!("match {recv} {{ Some(v) => v, None => {body} }}"),
                | (false, Some(e)) => format!("match {recv} {{ Ok(v) => v, Err({e}) => {body} }}"),
                | (false, None) => format!("match {recv} {{ Ok(v) => v, Err(_) => {body} }}"),
            }
        },
        | ("or_else", [fallback]) => {
            let (binding, body) = parse_closure(cx, fallback)?;
            match (is_option, binding) {
                | (true, _) => format!("match {recv} {{ Some(v) => Some(v), None => {body} }}"),
                | (false, Some(e)) => {
                    format!("match {recv} {{ Ok(v) => Ok(v), Err({e}) => {body} }}")
                },
                | (false, None) => format!("match {recv} {{ Ok(v) => Ok(v), Err(_) => {body} }}"),
            }
        },
        | ("map_or_else", [default, f]) => {
            let (dbinding, dbody) = parse_closure(cx, default)?;
            let (fbinding, fbody) = parse_closure(cx, f)?;
            match (is_option, dbinding, fbinding) {
                // Option::map_or_else(default: FnOnce() -> D, f: FnOnce(T) ->
                // D)
                | (true, _, Some(v)) => {
                    format!("match {recv} {{ Some({v}) => {fbody}, None => {dbody} }}")
                },
                | (true, _, None) => return None,
                // Result::map_or_else(default: FnOnce(E) -> D, f: FnOnce(T) ->
                // D)
                | (false, Some(e), Some(v)) => {
                    format!("match {recv} {{ Ok({v}) => {fbody}, Err({e}) => {dbody} }}")
                },
                | (false, Some(e), None) => {
                    format!("match {recv} {{ Ok(_) => {fbody}, Err({e}) => {dbody} }}")
                },
                | (false, None, _) => return None,
            }
        },
        | ("ok", []) => format!("match {recv} {{ Ok(v) => Some(v), Err(_) => None }}"),
        | _ => return None,
    };
    Some((sugg, applicability))
}

/// Pull `(binding, body)` out of a closure argument: the binding when the
/// parameter is a single plain identifier (`|e| …`), `None` for zero-arg
/// closures (`|| …`) — anything else (`|&e|`, `|e: E|`, `|(a, b)|`) can't be
/// transplanted into the match arm mechanically, and the site stays
/// warning-only.
fn parse_closure(cx: &LateContext<'_>, expr: &hir::Expr<'_>) -> Option<(Option<String>, String)> {
    if expr.span.from_expansion() {
        return None;
    }
    let snippet = cx.sess().source_map().span_to_snippet(expr.span).ok()?;
    parse_closure_snippet(&snippet)
}

fn parse_closure_snippet(snippet: &str) -> Option<(Option<String>, String)> {
    let s = snippet.trim();
    let s = s.strip_prefix("move").map(str::trim_start).unwrap_or(s);
    if let Some(body) = s.strip_prefix("||") {
        let body = body.trim();
        return (!body.is_empty()).then(|| (None, body.to_string()));
    }
    let rest = s.strip_prefix('|')?;
    let close = rest.find('|')?;
    let param = rest[..close].trim();
    if !is_plain_ident(param) {
        return None;
    }
    let body = rest[close + 1..].trim();
    (!body.is_empty()).then(|| (Some(param.to_string()), body.to_string()))
}

fn is_plain_ident(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_alphabetic() || c == '_') &&
        chars.all(|c| c.is_alphanumeric() || c == '_')
}

const NESTED_HELP: &str =
    "move the `use` declaration to the top of the file (or the top of its module)";

pub struct NestedImports;

impl rustc_lint::LintPass for NestedImports {
    fn name(&self) -> &'static str {
        "nested_imports"
    }

    fn get_lints(&self) -> Vec<&'static Lint> {
        vec![NESTED_IMPORTS]
    }
}

impl<'tcx> rustc_lint::LateLintPass<'tcx> for NestedImports {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx hir::Item<'tcx>) {
        if !matches!(item.kind, hir::ItemKind::Use(..)) || item.span.from_expansion() {
            return;
        }
        if is_generated(cx, item.span) {
            return;
        }
        // Def-tree parents, not HIR bodies: a top-level `use` sits directly
        // under the crate root or under a nested inline module (whose top is
        // that module's top); anything else — a fn, an impl — means the
        // import was placed at the point of use.
        let top_level = match cx.tcx.opt_parent(item.owner_id.def_id.to_def_id()) {
            | None => true,
            | Some(parent) => matches!(cx.tcx.def_kind(parent), DefKind::Mod),
        };
        if !top_level {
            // Autofix: hoist the declaration above the enclosing module's
            // first item in this file. rustfix applies multipart suggestions
            // within one file only, so the anchor must share the use's file —
            // crate roots with `mod x;` children span many files.
            match top_of_module_anchor(cx, item) {
                | Some(anchor) => {
                    let sm = cx.sess().source_map();
                    let Ok(text) = sm.span_to_snippet(item.span) else {
                        span_lint_and_help(
                            cx,
                            NESTED_IMPORTS,
                            item.span,
                            "import is nested inside a body: all imports must be at the top of the file",
                            NESTED_HELP,
                        );
                        return;
                    };
                    // The insert lands at the anchor line's leading
                    // whitespace — replacing it and re-emitting it after the
                    // moved text. Inserting at `shrink_to_lo()` would leave
                    // the anchor's own indent glued to the front of the
                    // inserted `use` and dedent the anchor's first token.
                    let loc = sm.lookup_char_pos(anchor.lo());
                    let indent = " ".repeat(loc.col_display);
                    // Derive the indent span from the anchor's own context so
                    // the replacement stays in the same source file context.
                    let line_indent_span = Span::new(
                        anchor.lo() - rustc_span::BytePos(loc.col_display as u32),
                        anchor.lo(),
                        anchor.ctxt(),
                        anchor.parent(),
                    );
                    span_lint_multipart_and_sugg(
                        cx,
                        NESTED_IMPORTS,
                        item.span,
                        "import is nested inside a body: all imports must be at the top of the file",
                        NESTED_HELP,
                        vec![
                            (line_indent_span, format!("{indent}{text}\n{indent}")),
                            (item.span, String::new()),
                        ],
                        Applicability::MachineApplicable,
                    );
                },
                | None => span_lint_and_help(
                    cx,
                    NESTED_IMPORTS,
                    item.span,
                    "import is nested inside a body: all imports must be at the top of the file",
                    NESTED_HELP,
                ),
            }
        }
    }
}

/// First top-level item of the enclosing module that lives in the same source
/// file as `item` — the anchor a moved `use` lands above. `None` when the
/// surroundings are macro-generated or the anchor can't be pinned to this
/// file, which leaves the site warning-only.
fn top_of_module_anchor(cx: &LateContext<'_>, item: &hir::Item<'_>) -> Option<Span> {
    // The use's def-tree parent is whatever contains it — usually a fn, not
    // a module — so walk up to the enclosing `Mod` (an inline module or the
    // crate root) before asking for its item list.
    let mut parent = cx.tcx.opt_parent(item.owner_id.def_id.to_def_id())?;
    while !matches!(cx.tcx.def_kind(parent), DefKind::Mod) {
        parent = cx.tcx.opt_parent(parent)?;
    }
    let local = parent.as_local()?;
    let (module, _) = cx
        .tcx
        .hir_get_module(rustc_span::def_id::LocalModId::new_unchecked(local));
    let sm = cx.sess().source_map();
    let item_file = sm.span_to_filename(item.span);
    module
        .item_ids
        .iter()
        .map(|id| cx.tcx.hir_span(id.hir_id()))
        .find(|span| !span.from_expansion() && sm.span_to_filename(*span) == item_file)
}

const MODULE_HELP: &str = "import the item at the top of the file and start the path at its name";

pub struct ModulePaths {
    /// Struct-field declaration spans for the crate. Derive macros reuse
    /// field spans for their generated expressions (clap_derive anchors each
    /// `clap::Arg::new(..)` on its field), so a path overlapping a field
    /// declaration is derive output, not handwritten code.
    field_spans: std::cell::RefCell<Vec<Span>>,
}

impl ModulePaths {
    pub fn new() -> Self {
        Self {
            field_spans: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// Record every field-declaration span of a struct definition, plus the
    /// whole item span: derive macros (clap_derive, serde, …) anchor their
    /// generated expressions on field spans AND attribute spans inside the
    /// struct's extent, and a struct declaration can never contain
    /// handwritten path expressions — anything path-shaped in there is
    /// derive output.
    fn collect_field_spans(&self, item_span: Span, vdata: &hir::VariantData<'_>) {
        let mut spans = self.field_spans.borrow_mut();
        spans.push(item_span);
        for field in vdata.fields() {
            spans.push(field.span);
        }
    }

    /// True when the span overlaps any recorded struct/field declaration.
    fn overlaps_field(&self, span: Span) -> bool {
        self.field_spans
            .borrow()
            .iter()
            .any(|field| field.overlaps(span))
    }
}

impl rustc_lint::LintPass for ModulePaths {
    fn name(&self) -> &'static str {
        "module_paths"
    }

    fn get_lints(&self) -> Vec<&'static Lint> {
        vec![MODULE_PATHS]
    }
}

impl ModulePaths {
    fn check_path(&self, cx: &LateContext<'_>, span: Span, path: &hir::Path<'_>) {
        if is_generated(cx, span) {
            return;
        }
        // Derive/attribute macros emit their generated expressions with
        // call-site spans anchored on the attribute line (clap_derive's
        // `clap::Arg::new(..)` under `#[arg(..)]`), which `from_expansion()`
        // cannot see. A path that opens on an attribute line is the macro's
        // artifact, not a handwritten statement.
        if is_attr_anchored(cx, span) {
            return;
        }
        // clap_derive (and friends) also anchor generated paths on the
        // FIELD declarations of the deriving struct; a path overlapping a
        // field-declaration span is derive output by construction.
        if self.overlaps_field(span) {
            return;
        }
        let Some(first) = path.segments.first() else {
            return;
        };
        // `self` the VALUE (a method-call receiver, `self.field` base) is a
        // one-segment path and has nothing to do with the `self::` module
        // prefix — only fire the name check when a second segment follows.
        let keyword_prefix = path.segments.len() > 1 &&
            matches!(first.ident.name.as_str(), "crate" | "self" | "super");
        // serde's derive (1.0.229+, syn-3 internals) respans generated code
        // onto the `#[serde(...)]` attribute span, so `from_expansion()` can
        // no longer see it; `_serde` is serde's reserved private namespace
        // and unreachable to user code by construction.
        let serde_internal = first.ident.name.as_str() == "_serde";
        let module_layer = matches!(first.res, Res::Def(DefKind::Mod, _)) || keyword_prefix;
        if !module_layer || serde_internal {
            return;
        }
        let text = path
            .segments
            .iter()
            .map(|segment| segment.ident.name.as_str())
            .collect::<Vec<_>>()
            .join("::");
        span_lint_and_help(
            cx,
            MODULE_PATHS,
            span,
            &format!("inline path `{text}` starts at a module"),
            MODULE_HELP,
        );
    }

    fn check_qpath(&self, cx: &LateContext<'_>, span: Span, qpath: hir::QPath<'_>) {
        if let hir::QPath::Resolved(_, path) = qpath {
            self.check_path(cx, span, path);
        }
        // `QPath::TypeRelative` (`<Option<u32>>::unwrap_or`) starts at a
        // type, which is exactly the sanctioned shape; `QPath::Qualified`
        // (`<T as Trait>::Assoc`) is explicit and equally fine.
    }
}

impl<'tcx> rustc_lint::LateLintPass<'tcx> for ModulePaths {
    fn check_item(&mut self, _cx: &LateContext<'tcx>, item: &'tcx hir::Item<'tcx>) {
        // Collect struct-field declarations BEFORE the derive-generated
        // impls are visited (they follow the struct in HIR order), so the
        // field-span overlap check is populated in time. The whole item span
        // is recorded too: derive macros anchor generated paths on attribute
        // lines and field lines inside the struct's extent, and a struct
        // declaration can never contain handwritten path expressions.
        if let hir::ItemKind::Struct(_, _, vdata) = item.kind {
            self.collect_field_spans(item.span, &vdata);
        }
    }

    fn check_expr(&mut self, cx: &LateContext<'tcx>, expr: &'tcx hir::Expr<'tcx>) {
        if expr.span.from_expansion() {
            return;
        }
        match expr.kind {
            | ExprKind::Path(qpath) => self.check_qpath(cx, expr.span, qpath),
            | ExprKind::Struct(qpath, _, _) => self.check_qpath(cx, expr.span, *qpath),
            // A call's callee is itself a path (`clap::Arg::new(..)`) — the
            // generated-code anchors hide exactly there.
            | ExprKind::Call(func, _) => {
                if let hir::ExprKind::Path(qpath) = func.kind {
                    self.check_qpath(cx, func.span, qpath);
                }
            },
            | _ => {},
        }
    }

    fn check_pat(&mut self, cx: &LateContext<'tcx>, pat: &'tcx hir::Pat<'tcx>) {
        if pat.span.from_expansion() {
            return;
        }
        match pat.kind {
            | hir::PatKind::Struct(qpath, ..) | hir::PatKind::TupleStruct(qpath, ..) => {
                self.check_qpath(cx, pat.span, qpath)
            },
            // Path patterns (unit struct/variant/const) live in a
            // `PatExpr` since the 1.96 pattern rework.
            | hir::PatKind::Expr(pat_expr) => {
                if let hir::PatExprKind::Path(qpath) = pat_expr.kind {
                    self.check_qpath(cx, pat.span, qpath);
                }
            },
            | _ => {},
        }
    }

    fn check_ty(&mut self, cx: &LateContext<'tcx>, ty: &'tcx hir::Ty<'tcx, hir::AmbigArg>) {
        if ty.span.from_expansion() {
            return;
        }
        // 1.96 types are kind-parameterized; `check_ty` sees the ambiguous
        // form, which converts to the plain one.
        let ty = ty.as_unambig_ty();
        if let hir::TyKind::Path(qpath) = ty.kind {
            self.check_qpath(cx, ty.span, qpath);
        }
    }
}

const SUPER_SUPER_HELP: &str =
    "import from the crate root at the top of the file, or restructure the modules";

const SUPER_GLOB_HELP: &str =
    "import the specific items; `use super::*;` is reserved for test modules";

pub struct SuperImports;

impl rustc_lint::LintPass for SuperImports {
    fn name(&self) -> &'static str {
        "super_imports"
    }

    fn get_lints(&self) -> Vec<&'static Lint> {
        vec![SUPER_IMPORTS]
    }
}

/// True when the def (or any of its ancestors) is gated for tests: marked
/// `#[test]`, or carries a `#[cfg(test)]`-shaped attribute.
fn in_test_context(cx: &LateContext<'_>, start: rustc_span::def_id::LocalDefId) -> bool {
    // `#[cfg(test)]`-shaped: any cfg entry that selects the `test` cfg —
    // `test`, `test = "…"`, `any(test, …)`, `not(not(test))`, all count.
    fn cfg_selects_test(entry: &rustc_ast::attr::data_structures::CfgEntry) -> bool {
        use rustc_ast::attr::data_structures::CfgEntry;
        match entry {
            | CfgEntry::All(subs, _) | CfgEntry::Any(subs, _) => subs.iter().any(cfg_selects_test),
            | CfgEntry::Not(sub, _) => cfg_selects_test(sub),
            | CfgEntry::Bool(_, _) | CfgEntry::Version(_, _) => false,
            | CfgEntry::NameValue { name, .. } => *name == rustc_span::sym::test,
        }
    }

    let mut current = Some(start.to_def_id());
    while let Some(did) = current {
        if did.is_local() {
            let hir_id = cx
                .tcx
                .local_def_id_to_hir_id(did.as_local().expect("checked is_local"));
            for attr in cx.tcx.hir_attrs(hir_id) {
                match attr {
                    // `#[test]`: a tool attribute whose path is the single
                    // segment `test`.
                    | rustc_attr_ir::Attribute::Tool { item, .. } |
                    rustc_attr_ir::Attribute::DeriveHelper(item) => {
                        if item.path.segments.as_ref() == &[rustc_span::sym::test] {
                            return true;
                        }
                    },
                    // `#[cfg(…)]`: the parsed trace carries the cfg entries.
                    | rustc_attr_ir::Attribute::Parsed(rustc_attr_ir::AttributeKind::CfgTrace(
                        entries,
                    )) => {
                        if entries.iter().any(|(entry, _)| cfg_selects_test(entry)) {
                            return true;
                        }
                    },
                    | _ => {},
                }
            }
        }
        current = cx.tcx.opt_parent(did);
    }
    false
}

impl<'tcx> rustc_lint::LateLintPass<'tcx> for SuperImports {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx hir::Item<'tcx>) {
        if !matches!(item.kind, hir::ItemKind::Use(..)) || item.span.from_expansion() {
            return;
        }
        if is_generated(cx, item.span) {
            return;
        }
        let hir::ItemKind::Use(use_tree) = item.kind else {
            return;
        };
        // 1.100 bundles path + kind into one `UseTree`; the prefix is still a
        // plain `Path`, so segment iteration below is unchanged.
        let use_path = use_tree.prefix;
        let mut supers = 0usize;
        for segment in use_path.segments {
            if segment.ident.name.as_str() == "super" {
                supers += 1;
            } else {
                break;
            }
        }
        if supers >= 2 {
            span_lint_and_help(
                cx,
                SUPER_IMPORTS,
                item.span,
                "import climbs more than one `super` level",
                SUPER_SUPER_HELP,
            );
            return;
        }
        let super_glob = supers == 1 &&
            use_path.segments.len() == 1 &&
            matches!(use_tree.kind, hir::UseKind::Glob);
        if super_glob && !in_test_context(cx, item.owner_id.def_id) {
            span_lint_and_help(
                cx,
                SUPER_IMPORTS,
                item.span,
                "`use super::*;` outside a test module",
                SUPER_GLOB_HELP,
            );
        }
    }
}

const UNLOGGED_HELP: &str = "emit an `error!`-level log describing the failure in the same block, \
                             before the error is returned";

rustc_lint_defs::declare_lint! {
    /// ### What it does
    /// Requires every explicit error return — `return Err(…)`, a tail
    /// `Err(…)`, or a bare `Err(…)` match arm — to be narrated by an
    /// `error!`-level log in the same block, before the return. A `warn!`/
    /// `info!`/`debug!` does not satisfy the lint: house policy is that
    /// errors are *error-logged* where they are handed upward, so the
    /// operator sees the failure at the level it happened. Detection is by
    /// macro name through expansion, so any facade works (`tracing::error!`,
    /// `log::error!`, a house `error!` shim) — but `error_span!` is not an
    /// event and does not count. `?` propagation is exempt: it bubbles an
    /// already-constructed error; only sites that *construct and return* an
    /// `Err` are checked. Macro-generated returns (`bail!`, `ensure!`) are
    /// skipped — the surrounding policy belongs to the macro's author.
    ///
    /// ### Why is this bad?
    /// An error surfacing without a contemporaneous `error!` log leaves the
    /// failure invisible at its origin: the caller may re-log it, collapse
    /// it, or drop it entirely, and the operator loses the one place where
    /// the local context was available. A same-block log is the house's
    /// explicit-branch discipline (see `fallback_methods`) carried through
    /// to the failure path.
    ///
    /// ### Example
    /// ```rust
    /// if port.is_none() {
    ///     return Err(ConfigError::MissingPort);
    /// }
    /// ```
    /// Use instead:
    /// ```rust
    /// if port.is_none() {
    ///     tracing::error!("no port configured");
    ///     return Err(ConfigError::MissingPort);
    /// }
    /// ```
    pub UNLOGGED_ERROR_RETURNS,
    Warn,
    "errors must be narrated: an `error!` log is required before returning an `Err`",
}

/// True when `span` sits inside the expansion of a macro *named* `error`
/// (the last path segment) — `tracing::error!`, `log::error!`, and any house
/// shim by that name. `error_span!` opens a span without emitting an event,
/// so it does not satisfy the lint.
fn is_error_log_span(span: Span) -> bool {
    span.macro_backtrace()
        .any(|expn| matches!(&expn.kind, ExpnKind::Macro(_, name) if name.as_str() == "error"))
}

/// Subtree search for an `error!` invocation — covers logs embedded in the
/// returned expression itself (`Err({ error!("…"); e })`) or in a call
/// feeding it.
struct ErrorLogFinder {
    found: bool,
}

impl<'v> Visitor<'v> for ErrorLogFinder {
    fn visit_expr(&mut self, ex: &'v hir::Expr<'v>) {
        if !self.found && ex.span.from_expansion() && is_error_log_span(ex.span) {
            self.found = true;
            return;
        }
        intravisit::walk_expr(self, ex);
    }
}

fn contains_error_log(root: &hir::Expr<'_>) -> bool {
    let mut finder = ErrorLogFinder { found: false };
    finder.visit_expr(root);
    finder.found
}

/// A single-segment `Err(…)` call — the prelude variant constructor. UFCS
/// (`Result::Err`) and foreign `Err` variants are not matched; the structural
/// check mirrors the other lints in this crate.
fn is_err_construction(expr: &hir::Expr<'_>) -> bool {
    let hir::ExprKind::Call(callee, _) = expr.kind else {
        return false;
    };
    let hir::ExprKind::Path(hir::QPath::Resolved(_, path)) = callee.kind else {
        return false;
    };
    path.segments.len() == 1 && path.segments[0].ident.name.as_str() == "Err"
}

/// The `Err(…)` of a statement-level `return Err(…);`, when it is a direct
/// construction.
fn ret_err_arg<'hir>(stmt: &hir::Stmt<'hir>) -> Option<&'hir hir::Expr<'hir>> {
    let arg = match stmt.kind {
        | hir::StmtKind::Expr(e) | hir::StmtKind::Semi(e) => {
            let hir::ExprKind::Ret(Some(arg)) = e.kind else {
                return None;
            };
            arg
        },
        | _ => return None,
    };
    is_err_construction(arg).then_some(arg)
}

/// A statement that *is* an `error!` invocation (`error!(…);`) — the only
/// form that counts as "the log immediately in this block".
fn stmt_is_error_log(stmt: &hir::Stmt<'_>) -> bool {
    matches!(stmt.kind, hir::StmtKind::Expr(e) | hir::StmtKind::Semi(e)
        if e.span.from_expansion() && is_error_log_span(e.span))
}

pub struct UnloggedErrorReturns;

impl rustc_lint::LintPass for UnloggedErrorReturns {
    fn name(&self) -> &'static str {
        "unlogged_error_returns"
    }

    fn get_lints(&self) -> Vec<&'static Lint> {
        vec![UNLOGGED_ERROR_RETURNS]
    }
}

impl<'tcx> UnloggedErrorReturns {
    fn warn(&self, cx: &LateContext<'_>, span: Span) {
        span_lint_and_help(
            cx,
            UNLOGGED_ERROR_RETURNS,
            span,
            "error is returned without a preceding `error!` log",
            UNLOGGED_HELP,
        );
    }

    /// Every block is its own association scope: a preceding `error!`
    /// statement in *this* block satisfies all of the block's error returns;
    /// a log in an outer or sibling block does not.
    fn scan_block(&mut self, cx: &LateContext<'tcx>, block: &'tcx hir::Block<'tcx>) {
        if block.span.from_expansion() {
            return;
        }
        for (idx, stmt) in block.stmts.iter().enumerate() {
            // Macro-generated returns (`bail!`, `ensure!`) are the macro
            // author's policy, not the call site's.
            if stmt.span.from_expansion() {
                continue;
            }
            let Some(arg) = ret_err_arg(stmt) else {
                continue;
            };
            let logged =
                block.stmts[..idx].iter().any(stmt_is_error_log) || contains_error_log(arg);
            if !logged {
                self.warn(cx, stmt.span);
            }
        }
        if let Some(tail) = block.expr &&
            !tail.span.from_expansion() &&
            is_err_construction(tail) &&
            !contains_error_log(tail) &&
            !block.stmts.iter().any(stmt_is_error_log)
        {
            self.warn(cx, tail.span);
        }
        // Recurse into the nested control-flow blocks, each with its own
        // association scope. Closure bodies are separate HIR bodies and get
        // their own `check_body` call, so they are covered automatically.
        for stmt in block.stmts {
            match stmt.kind {
                | hir::StmtKind::Expr(e) | hir::StmtKind::Semi(e) => self.descend(cx, e, false),
                | hir::StmtKind::Let(local) => {
                    self.descend_opt(cx, local.init, false);
                    if let Some(els) = local.els {
                        self.scan_block(cx, els);
                    }
                },
                | _ => {},
            }
        }
        if let Some(tail) = block.expr {
            self.descend(cx, tail, true);
        }
    }

    fn descend_opt(
        &mut self,
        cx: &LateContext<'tcx>,
        expr: Option<&'tcx hir::Expr<'tcx>>,
        is_tail: bool,
    ) {
        if let Some(expr) = expr {
            self.descend(cx, expr, is_tail);
        }
    }

    /// `is_tail`: the expression carries the enclosing block's value, so a
    /// bare `Err(…)` match arm really is returned upward. Statements and
    /// `let` initializers produce local values — an `Err` arm there is
    /// consumed in place (the rewritten form of the `fallback_methods`
    /// autofix lands exactly there) and must not fire.
    fn descend(&mut self, cx: &LateContext<'tcx>, expr: &'tcx hir::Expr<'tcx>, is_tail: bool) {
        if expr.span.from_expansion() {
            return;
        }
        match expr.kind {
            | hir::ExprKind::Block(b, _) => self.scan_block(cx, b),
            | hir::ExprKind::If(cond, then, els) => {
                self.descend(cx, cond, false);
                self.descend(cx, then, is_tail);
                self.descend_opt(cx, els, is_tail);
            },
            // `loop`/`while` bodies; `for` loops are desugared into
            // expansion-marked shapes and fall out on the guard above.
            | hir::ExprKind::Loop(b, ..) => self.scan_block(cx, b),
            | hir::ExprKind::Match(_, arms, _) => {
                for arm in arms {
                    if arm.body.span.from_expansion() {
                        continue;
                    }
                    match arm.body.kind {
                        | hir::ExprKind::Block(b, _) => self.scan_block(cx, b),
                        // A bare arm `Err(…)`: no block to place a log in,
                        // so only a log woven into the expression itself
                        // satisfies the policy.
                        | _ if is_tail &&
                            is_err_construction(arm.body) &&
                            !contains_error_log(arm.body) =>
                        {
                            self.warn(cx, arm.body.span);
                        },
                        | _ => {},
                    }
                }
            },
            | _ => {},
        }
    }
}

impl<'tcx> rustc_lint::LateLintPass<'tcx> for UnloggedErrorReturns {
    fn check_body(&mut self, cx: &LateContext<'tcx>, body: &hir::Body<'tcx>) {
        if body.value.span.from_expansion() {
            return;
        }
        let hir::ExprKind::Block(block, _) = body.value.kind else {
            // Expression bodies have no statements to carry a preceding log;
            // only a log woven into the expression itself counts. Closures
            // are exempt: a bare `|e| Err(rewrite(e))` is the standard
            // error-transformation idiom — the error is inherited, not
            // fabricated — and the house combinators that take such
            // closures are already policed by `fallback_methods`.
            let owner_is_closure = matches!(
                cx.tcx.def_kind(cx.tcx.hir_body_owner_def_id(body.id())),
                DefKind::Closure
            );
            if !owner_is_closure &&
                is_err_construction(body.value) &&
                !contains_error_log(body.value)
            {
                self.warn(cx, body.value.span);
            }
            return;
        };
        self.scan_block(cx, block);
    }
}
