// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
use std::sync::OnceLock;

use regex::Regex;

use crate::graph::Node;
use crate::traverse::TraversalGraph;

/// Weighted fields used for default token scoring.
struct Field {
    text: String,
    weight: usize,
}

fn node_fields(node: &Node) -> Vec<Field> {
    let mut fields = vec![
        Field {
            text: node.name.clone(),
            weight: 5,
        },
        Field {
            text: node.qualified_path.clone(),
            weight: 3,
        },
        Field {
            text: node.crate_name.clone(),
            weight: 1,
        },
        Field {
            text: node.file_path.clone().unwrap_or_default(),
            weight: 1,
        },
    ];
    if !node.module_path.is_empty() {
        fields.push(Field {
            text: node.module_path.join("::"),
            weight: 1,
        });
    }
    if let Some(ref sig) = node.signature {
        fields.push(Field {
            text: sig.clone(),
            weight: 2,
        });
    }
    if let Some(ref ret) = node.return_type {
        fields.push(Field {
            text: ret.clone(),
            weight: 1,
        });
    }
    if let Some(ref vis) = node.visibility {
        fields.push(Field {
            text: vis.clone(),
            weight: 1,
        });
    }
    fields
}

fn combined_search_text(node: &Node) -> String {
    node_fields(node)
        .into_iter()
        .map(|f| f.text)
        .collect::<Vec<_>>()
        .join(" ")
}

fn normalize(s: &str) -> String {
    s.to_lowercase()
}

/// Convert a simple glob pattern (`*`, `?`) into a regex.
fn glob_to_regex(pattern: &str) -> Option<Regex> {
    let mut out = String::new();
    for ch in pattern.chars() {
        match ch {
            '*' => out.push_str(".*"),
            '?' => out.push('.'),
            _ => out.push_str(&regex::escape(ch.encode_utf8(&mut [0; 4]))),
        }
    }
    Regex::new(&out).ok()
}

fn compile_regex(pattern: &str) -> Option<Regex> {
    // A tiny LRU-style cache is overkill for interactive queries; use a single
    // static slot for the most recent pattern to avoid recompiling the same
    // regex repeatedly across consecutive tool calls.
    static LAST: OnceLock<std::sync::Mutex<Option<(String, Regex)>>> = OnceLock::new();
    let last = LAST.get_or_init(|| std::sync::Mutex::new(None));
    {
        let guard = last.lock().ok()?;
        if let Some((cached, re)) = guard.as_ref()
            && cached == pattern
        {
            return Some(re.clone());
        }
    }
    let re = Regex::new(pattern).ok()?;
    if let Ok(mut guard) = last.lock() {
        *guard = Some((pattern.to_string(), re.clone()));
    }
    Some(re)
}

enum Matcher {
    /// Exact equality against name, qualified path, or display label.
    Exact(String),
    /// Regular expression against the combined search text.
    Regex(Regex),
    /// Glob-style pattern (`*`, `?`) against the combined search text.
    Glob(Regex),
    /// Field filter, e.g. `crate:foo`, `async:true`.
    Field { field: String, value: String },
    /// Default AND token search.
    Tokens(Vec<String>),
}

impl Matcher {
    fn parse(pattern: &str) -> Matcher {
        let pattern = pattern.trim();
        if pattern.is_empty() {
            return Matcher::Tokens(Vec::new());
        }

        if let Some(rest) = pattern.strip_prefix("exact:") {
            return Matcher::Exact(normalize(rest));
        }

        if let Some(rest) = pattern.strip_prefix("regex:") {
            if let Some(re) = compile_regex(rest) {
                return Matcher::Regex(re);
            }
            // Invalid regex: fall back to literal token search.
            return Matcher::Tokens(tokenize(rest));
        }

        if let Some(rest) = pattern.strip_prefix("glob:") {
            if let Some(re) = glob_to_regex(rest) {
                return Matcher::Glob(re);
            }
            return Matcher::Tokens(tokenize(rest));
        }

        if let Some((field, value)) = pattern.split_once(':') {
            let field = field.trim().to_lowercase();
            let value = value.trim();
            if is_known_field(&field) {
                return Matcher::Field {
                    field,
                    value: value.to_string(),
                };
            }
            // Unknown field prefix: fall back to searching the value part.
            return Matcher::Tokens(tokenize(value));
        }

        Matcher::Tokens(tokenize(pattern))
    }

    fn score(&self, node: &Node) -> Option<usize> {
        match self {
            Matcher::Exact(target) => {
                let label = TraversalGraph::display_label(node);
                if normalize(&node.name) == *target
                    || normalize(&node.qualified_path) == *target
                    || normalize(&label) == *target
                {
                    Some(100)
                } else {
                    None
                }
            }
            Matcher::Regex(re) => {
                let text = combined_search_text(node);
                let lower = normalize(&text);
                if re.is_match(&lower) {
                    Some(regex_score(re, node))
                } else {
                    None
                }
            }
            Matcher::Glob(re) => {
                let text = combined_search_text(node);
                let lower = normalize(&text);
                if re.is_match(&lower) {
                    Some(regex_score(re, node))
                } else {
                    None
                }
            }
            Matcher::Field { field, value } => field_score(node, field, value),
            Matcher::Tokens(tokens) => {
                if tokens.is_empty() {
                    return Some(1);
                }
                let fields = node_fields(node);
                let mut total = 0usize;
                for token in tokens {
                    let token_lower = normalize(token);
                    let mut token_matched = false;
                    for field in &fields {
                        if normalize(&field.text).contains(&token_lower) {
                            total += field.weight;
                            token_matched = true;
                        }
                    }
                    if !token_matched {
                        return None;
                    }
                }
                Some(total.max(1))
            }
        }
    }
}

fn tokenize(pattern: &str) -> Vec<String> {
    pattern
        .split_whitespace()
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

fn is_known_field(field: &str) -> bool {
    matches!(
        field,
        "name"
            | "path"
            | "qualified_path"
            | "crate"
            | "module"
            | "file"
            | "visibility"
            | "vis"
            | "signature"
            | "sig"
            | "return"
            | "ret"
            | "async"
            | "unsafe"
            | "extern"
            | "trait"
            | "trait_method"
            | "trait_impl"
            | "workspace"
    )
}

fn bool_value(value: &str) -> Option<bool> {
    match value.to_lowercase().as_str() {
        "true" | "yes" | "1" => Some(true),
        "false" | "no" | "0" => Some(false),
        _ => None,
    }
}

fn field_score(node: &Node, field: &str, value: &str) -> Option<usize> {
    let value_lower = normalize(value);
    match field {
        "name" => {
            if normalize(&node.name).contains(&value_lower) {
                Some(10)
            } else {
                None
            }
        }
        "path" | "qualified_path" => {
            if normalize(&node.qualified_path).contains(&value_lower) {
                Some(8)
            } else {
                None
            }
        }
        "crate" => {
            if normalize(&node.crate_name).contains(&value_lower) {
                Some(6)
            } else {
                None
            }
        }
        "module" => {
            let text = node.module_path.join("::");
            if normalize(&text).contains(&value_lower) {
                Some(6)
            } else {
                None
            }
        }
        "file" => {
            let text = node.file_path.clone().unwrap_or_default();
            if normalize(&text).contains(&value_lower) {
                Some(4)
            } else {
                None
            }
        }
        "visibility" | "vis" => {
            let text = node.visibility.clone().unwrap_or_default();
            if normalize(&text).contains(&value_lower) {
                Some(4)
            } else {
                None
            }
        }
        "signature" | "sig" => {
            let text = node.signature.clone().unwrap_or_default();
            if normalize(&text).contains(&value_lower) {
                Some(6)
            } else {
                None
            }
        }
        "return" | "ret" => {
            let text = node.return_type.clone().unwrap_or_default();
            if normalize(&text).contains(&value_lower) {
                Some(4)
            } else {
                None
            }
        }
        "async" => {
            let wanted = bool_value(value)?;
            if node.is_async == wanted {
                Some(5)
            } else {
                None
            }
        }
        "unsafe" => {
            let wanted = bool_value(value)?;
            if node.is_unsafe == wanted {
                Some(5)
            } else {
                None
            }
        }
        "extern" => {
            let wanted = bool_value(value)?;
            if node.is_extern == wanted {
                Some(5)
            } else {
                None
            }
        }
        "trait" | "trait_method" => {
            let wanted = bool_value(value)?;
            if node.is_trait_method == wanted {
                Some(5)
            } else {
                None
            }
        }
        "trait_impl" => {
            let wanted = bool_value(value)?;
            if node.is_trait_impl == wanted {
                Some(5)
            } else {
                None
            }
        }
        "workspace" => {
            let wanted = bool_value(value)?;
            if node.is_workspace == wanted {
                Some(5)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn regex_score(re: &Regex, node: &Node) -> usize {
    let mut score = 0usize;
    let fields = node_fields(node);
    for field in &fields {
        let lower = normalize(&field.text);
        if re.is_match(&lower) {
            score += field.weight;
        }
    }
    score.max(1)
}

/// Find nodes matching an expressive search pattern.
///
/// Supported syntax:
/// - `exact:foo` — exact match against name, qualified path, or display label.
/// - `regex:foo.*bar` — case-insensitive regex over all searchable fields.
/// - `glob:cache::*` — glob-style pattern (`*`, `?`) over all searchable fields.
/// - `field:value` — filter by field. Supported fields:
///   `name`, `path`/`qualified_path`, `crate`, `module`, `file`, `visibility`/`vis`,
///   `signature`/`sig`, `return`/`ret`, `async`, `unsafe`, `extern`, `trait`/`trait_method`,
///   `trait_impl`, `workspace`.
/// - default — whitespace-separated tokens; all tokens must match (substring, case-insensitive)
///   across name, path, crate, module, file, signature, return type, and visibility.
///
/// Results are ranked by relevance.
pub fn find_nodes<'a>(graph: &'a TraversalGraph, pattern: &str) -> Vec<&'a Node> {
    let matcher = Matcher::parse(pattern);
    let mut scored: Vec<(usize, &Node)> = graph
        .nodes
        .values()
        .filter_map(|node| matcher.score(node).map(|score| (score, node)))
        .collect();
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.qualified_path.cmp(&b.1.qualified_path))
    });
    scored.into_iter().map(|(_, node)| node).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Node, NodeId};
    use crate::traverse::TraversalGraph;

    fn sample_node(
        name: &str,
        qualified_path: &str,
        crate_name: &str,
        signature: &str,
    ) -> Node {
        Node {
            id: NodeId(qualified_path.to_string()),
            name: name.to_string(),
            qualified_path: qualified_path.to_string(),
            crate_name: crate_name.to_string(),
            module_path: vec!["module".to_string()],
            file_path: Some("/src/module.rs".to_string()),
            line: Some(10),
            col: Some(4),
            end_line: Some(20),
            end_col: Some(1),
            visibility: Some("pub(crate)".to_string()),
            signature: Some(signature.to_string()),
            signature_hash: None,
            param_count: Some(2),
            return_type: Some("bool".to_string()),
            is_workspace: true,
            is_trait_method: false,
            is_trait_impl: false,
            is_async: false,
            is_unsafe: false,
            is_extern: false,
        }
    }

    fn sample_graph() -> TraversalGraph {
        let mut graph = TraversalGraph::empty();
        let mut merge = sample_node(
            "merge_sorted_runs",
            "storage::lsm::compaction::tiered::merge_sorted_runs",
            "cesiumdb",
            "fn merge_sorted_runs(runs: &[SortedRun], output: &mut MergeOutput) -> Result<(), CompactionError>",
        );
        merge.return_type = Some("Result<(), CompactionError>".to_string());
        merge.module_path = vec!["storage".into(), "lsm".into(), "compaction".into()];
        merge.file_path = Some("/src/storage/lsm/compaction.rs".into());

        let mut pick = sample_node(
            "pick_compaction_inputs",
            "storage::lsm::compaction::pick_compaction_inputs",
            "cesiumdb",
            "fn pick_compaction_inputs(level: Level) -> Option<CompactionTask>",
        );
        pick.return_type = Some("Option<CompactionTask>".to_string());
        pick.module_path = vec!["storage".into(), "lsm".into(), "compaction".into()];
        pick.file_path = Some("/src/storage/lsm/compaction.rs".into());

        let mut cache = sample_node(
            "cache_dir",
            "cache::cache_dir",
            "cargo_callgraph",
            "fn cache_dir() -> PathBuf",
        );
        cache.return_type = Some("PathBuf".to_string());
        cache.module_path = vec!["cache".into()];
        cache.file_path = Some("/src/cache.rs".into());

        let mut send = sample_node(
            "send_async",
            "net::send_async",
            "cesiumdb",
            "async fn send_async(msg: Message) -> Result<()>",
        );
        send.return_type = Some("Result<()>".to_string());
        send.is_async = true;
        send.module_path = vec!["net".into()];
        send.file_path = Some("/src/net.rs".into());

        let mut read = sample_node(
            "read",
            "io::read",
            "cesiumdb",
            "fn read(buf: &mut [u8]) -> Result<usize>",
        );
        read.return_type = Some("Result<usize>".to_string());
        read.is_trait_method = true;
        read.module_path = vec!["io".into()];
        read.file_path = Some("/src/io.rs".into());

        let mut raw = sample_node(
            "raw_ptr",
            "mem::raw_ptr",
            "cesiumdb",
            "unsafe fn raw_ptr() -> *const u8",
        );
        raw.return_type = Some("*const u8".to_string());
        raw.is_unsafe = true;
        raw.module_path = vec!["mem".into()];
        raw.file_path = Some("/src/mem.rs".into());

        let mut ffi = sample_node(
            "ffi_init",
            "ffi::init",
            "cesiumdb",
            "extern fn init() -> c_int",
        );
        ffi.return_type = Some("c_int".to_string());
        ffi.is_extern = true;
        ffi.module_path = vec!["ffi".into()];
        ffi.file_path = Some("/src/ffi.rs".into());

        let mut display = sample_node(
            "display_mytype",
            "fmt::display_mytype",
            "cesiumdb",
            "fn display_mytype(f: &mut Formatter) -> fmt::Result",
        );
        display.return_type = Some("fmt::Result".to_string());
        display.is_trait_impl = true;
        display.module_path = vec!["fmt".into()];
        display.file_path = Some("/src/fmt.rs".into());

        let mut external = sample_node(
            "external_fn",
            "ext::external_fn",
            "external",
            "fn external_fn() -> bool",
        );
        external.return_type = Some("bool".to_string());
        external.is_workspace = false;
        external.module_path = vec!["ext".into()];
        external.file_path = Some("/src/ext.rs".into());

        let mut standalone = sample_node(
            "standalone",
            "standalone",
            "cargo_callgraph",
            "fn standalone() -> bool",
        );
        standalone.return_type = Some("bool".to_string());
        standalone.module_path = Vec::new();
        standalone.file_path = Some("/src/lib.rs".into());
        standalone.line = Some(9);

        for node in [
            merge, pick, cache, send, read, raw, ffi, display, external, standalone,
        ] {
            graph.nodes.insert(node.id.clone(), node);
        }
        graph
    }

    #[test]
    fn empty_pattern_matches_all() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "");
        assert_eq!(results.len(), 10);
    }

    #[test]
    fn token_search_requires_all_tokens() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "compaction merge");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "merge_sorted_runs");
    }

    #[test]
    fn token_search_matches_across_fields() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "cache");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "cache_dir");
    }

    #[test]
    fn exact_match_takes_priority() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "exact:cache_dir");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "cache_dir");
    }

    #[test]
    fn glob_pattern_works() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "glob:storage::*::compaction::*");
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn regex_pattern_works() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "regex:merge|pick");
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn field_filter_by_crate() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "crate:cargo_callgraph");
        assert_eq!(results.len(), 2);
        let names: Vec<_> = results.iter().map(|n| n.name.as_str()).collect();
        assert!(names.contains(&"cache_dir"));
        assert!(names.contains(&"standalone"));
    }

    #[test]
    fn field_filter_by_visibility() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "visibility:pub(crate)");
        assert_eq!(results.len(), 10);
    }

    #[test]
    fn field_filter_by_async() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "async:true");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "send_async");
    }

    #[test]
    fn field_filter_by_return_type() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "ret:PathBuf");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "cache_dir");
    }

    #[test]
    fn unknown_field_falls_back_to_token_search() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "notafield:compaction");
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn field_filter_by_module() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "module:storage::lsm::compaction");
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn field_filter_by_file() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "file:cache.rs");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "cache_dir");
    }

    #[test]
    fn field_filter_by_signature() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "signature:send_async");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "send_async");
    }

    #[test]
    fn field_filter_by_sig_alias() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "sig:Message");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "send_async");
    }

    #[test]
    fn field_filter_by_return_bool() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "return:bool");
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn field_filter_by_ret_alias() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "ret:PathBuf");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "cache_dir");
    }

    #[test]
    fn field_filter_by_unsafe_true() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "unsafe:true");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "raw_ptr");
    }

    #[test]
    fn field_filter_by_unsafe_false() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "unsafe:false");
        assert_eq!(results.len(), 9);
    }

    #[test]
    fn field_filter_by_extern_true() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "extern:true");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "ffi_init");
    }

    #[test]
    fn field_filter_by_extern_false() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "extern:false");
        assert_eq!(results.len(), 9);
    }

    #[test]
    fn field_filter_by_trait_true() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "trait:true");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "read");
    }

    #[test]
    fn field_filter_by_trait_method_alias() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "trait_method:true");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "read");
    }

    #[test]
    fn field_filter_by_trait_false() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "trait:false");
        assert_eq!(results.len(), 9);
    }

    #[test]
    fn field_filter_by_trait_impl_true() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "trait_impl:true");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "display_mytype");
    }

    #[test]
    fn field_filter_by_trait_impl_false() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "trait_impl:false");
        assert_eq!(results.len(), 9);
    }

    #[test]
    fn field_filter_by_workspace_true() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "workspace:true");
        assert_eq!(results.len(), 9);
    }

    #[test]
    fn field_filter_by_workspace_false() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "workspace:false");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "external_fn");
    }

    #[test]
    fn field_filter_async_false() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "async:false");
        assert_eq!(results.len(), 9);
    }

    #[test]
    fn invalid_regex_falls_back_to_token_search() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "regex:[");
        assert_eq!(results.len(), 2);
        let names: Vec<_> = results.iter().map(|n| n.name.as_str()).collect();
        assert!(names.contains(&"merge_sorted_runs"));
        assert!(names.contains(&"read"));
    }

    #[test]
    fn glob_pattern_with_no_matches_returns_empty() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "glob:no_matches_here");
        assert!(results.is_empty());
    }

    #[test]
    fn exact_match_by_display_label() {
        let graph = sample_graph();
        let results = find_nodes(&graph, "exact:standalone (L10)");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "standalone");
    }
}
