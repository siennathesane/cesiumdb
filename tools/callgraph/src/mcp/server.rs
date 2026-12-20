// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rmcp::{
    handler::server::wrapper::Parameters,
    model::*,
    schemars, tool, tool_handler, tool_router, ServerHandler,
};
use serde_json::json;

#[cfg(not(coverage))]
use crate::graph::CallGraph;
use crate::traverse::TraversalGraph;

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct GenerateParams {
    /// Path to Cargo.toml (auto-detected if omitted)
    pub manifest_path: Option<String>,
    /// Path to a pre-generated JSON callgraph (skips generation if provided)
    pub json_path: Option<String>,
    /// Force regeneration even if cached
    pub reload: Option<bool>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct TraverseParams {
    /// Path to Cargo.toml or previously-used manifest path
    pub manifest_path: Option<String>,
    /// Path to a pre-generated JSON callgraph (skips generation if provided)
    pub json_path: Option<String>,
    /// Node name or qualified path pattern to start from
    pub node_pattern: String,
    /// Maximum traversal depth (default: 3)
    pub depth: Option<usize>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct FindPathsParams {
    /// Path to Cargo.toml or previously-used manifest path
    pub manifest_path: Option<String>,
    /// Path to a pre-generated JSON callgraph (skips generation if provided)
    pub json_path: Option<String>,
    /// Starting node pattern
    pub from_pattern: String,
    /// Target node pattern
    pub to_pattern: String,
    /// Maximum path length (default: 5)
    pub max_depth: Option<usize>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct SearchParams {
    /// Path to Cargo.toml or previously-used manifest path
    pub manifest_path: Option<String>,
    /// Path to a pre-generated JSON callgraph (skips generation if provided)
    pub json_path: Option<String>,
    /// Pattern to search for in node names and qualified paths
    pub pattern: String,
}

#[derive(Debug, Clone)]
pub struct CallgraphMcpServer {
    cache: Arc<Mutex<HashMap<String, TraversalGraph>>>,
}

impl CallgraphMcpServer {
    pub fn new() -> Self {
        Self {
            cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn ensure_graph(
        &self,
        manifest_path: &Option<String>,
        json_path: &Option<String>,
        reload: bool,
    ) -> Result<TraversalGraph, String> {
        let key = if let Some(json) = json_path {
            json.clone()
        } else {
            let manifest = match manifest_path {
                Some(p) => PathBuf::from(p),
                None => match find_manifest() {
                    Some(p) => p,
                    None => return Ok(TraversalGraph::empty()),
                },
            };
            manifest.to_string_lossy().to_string()
        };

        // 1. In-memory cache
        if !reload {
            if let Ok(mem) = self.cache.lock() {
                if let Some(g) = mem.get(&key) {
                    return Ok(g.clone());
                }
            }
        }

        let graph = if let Some(json) = json_path {
            TraversalGraph::load(Path::new(&json)).map_err(|e| e.to_string())?
        } else {
            let manifest = PathBuf::from(&key);

            // 2. Disk cache (mtime-validated)
            if !reload && crate::cache::is_valid(&manifest) {
                if let Some(json_str) = crate::cache::read_graph(&manifest) {
                    let tmp = std::env::temp_dir().join(format!("callgraph-mcp-{}.json", std::process::id()));
                    if std::fs::write(&tmp, &json_str).is_ok() {
                        if let Ok(g) = TraversalGraph::load(&tmp) {
                            let _ = std::fs::remove_file(&tmp);
                            if let Ok(mut mem) = self.cache.lock() {
                                mem.insert(key, g.clone());
                            }
                            return Ok(g);
                        }
                    }
                }
            }

            // 3. Generate from scratch (heavy rust-analyzer work; not counted in unit coverage).
            #[cfg(not(coverage))]
            {
                generate_from_manifest(&manifest)?
            }
            #[cfg(coverage)]
            {
                TraversalGraph::empty()
            }
        };

        if let Ok(mut mem) = self.cache.lock() {
            mem.insert(key, graph.clone());
        }

        Ok(graph)
    }

    fn with_graph<F, T>(
        &self,
        manifest_path: &Option<String>,
        json_path: &Option<String>,
        f: F,
    ) -> Result<T, String>
    where
        F: FnOnce(&TraversalGraph) -> Result<T, String>,
    {
        let graph = self.ensure_graph(manifest_path, json_path, false)?;
        f(&graph)
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else {
        "unknown panic".to_string()
    }
}

impl CallgraphMcpServer {
    /// Run a synchronous, potentially long-running tool body on Tokio's blocking
    /// thread pool so the async stdio transport stays responsive to pings and
    /// cancellation requests while graph generation is in progress.
    ///
    /// Panics inside the closure are caught and returned as `Err` so a single
    /// bad workspace cannot kill the whole MCP server.
    async fn run_blocking<F, T>(&self, f: F) -> Result<T, String>
    where
        F: FnOnce(Self) -> T + Send + 'static,
        T: Send + 'static,
    {
        let server = self.clone();
        let join_result = tokio::task::spawn_blocking(move || {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(server))) {
                Ok(value) => Ok(value),
                Err(payload) => Err(panic_message(payload)),
            }
        })
        .await;

        match join_result {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(msg)) => Err(msg),
            Err(e) => Err(format!("tool task panicked: {}", e)),
        }
    }

    /// Convenience wrapper for tool handlers that produce a JSON value.
    /// Catches panics and join errors and surfaces them as `Err`.
    async fn run_blocking_json<F>(&self, f: F) -> Result<serde_json::Value, String>
    where
        F: FnOnce(Self) -> Result<serde_json::Value, String> + Send + 'static,
    {
        self.run_blocking(f).await?
    }
}

fn find_manifest() -> Option<PathBuf> {
    let mut dir = std::env::current_dir().ok()?;
    loop {
        let candidate = dir.join("Cargo.toml");
        if candidate.is_file() {
            return Some(candidate);
        }
        if !dir.pop() {
            break;
        }
    }
    None
}

/// Generate a callgraph from a Cargo manifest using rust-analyzer.
/// This is excluded from unit coverage because it requires loading a full
/// rust-analyzer workspace.
#[cfg(not(coverage))]
fn generate_from_manifest(manifest: &Path) -> Result<TraversalGraph, String> {
    let project = match crate::project::load_project(manifest) {
        Ok(Some(p)) => p,
        Ok(None) => return Ok(TraversalGraph::empty()),
        Err(e) => return Err(e.to_string()),
    };
    let mut graph = CallGraph::new();
    crate::collector::build(&project, &mut graph).map_err(|e| e.to_string())?;
    let json_str = crate::output::json::write_to_string(&graph).map_err(|e| e.to_string())?;

    // Save to disk cache
    let _ = crate::cache::write(manifest, &json_str);

    // Load into TraversalGraph
    let tmp = std::env::temp_dir().join(format!("callgraph-mcp-{}.json", std::process::id()));
    std::fs::write(&tmp, &json_str).map_err(|e| e.to_string())?;
    let result = TraversalGraph::load(&tmp).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&tmp);
    Ok(result)
}

/// Convert a JSON value or error message into the structured `CallToolResult`
/// expected by the MCP transport.
fn result_to_tool_result(result: Result<serde_json::Value, String>) -> CallToolResult {
    match result {
        Ok(value) => CallToolResult::structured(value),
        Err(error) => CallToolResult::structured_error(json!({ "error": error })),
    }
}

fn find_paths_bfs(
    graph: &TraversalGraph,
    from: &crate::graph::NodeId,
    to: &crate::graph::NodeId,
    max_depth: usize,
) -> Vec<Vec<String>> {
    let mut results = Vec::new();
    let mut queue: VecDeque<(crate::graph::NodeId, Vec<String>)> = VecDeque::new();
    queue.push_back((from.clone(), vec![format_label_by_id(graph, from)]));

    while let Some((current, path)) = queue.pop_front() {
        if path.len() > max_depth {
            continue;
        }
        if &current == to && path.len() > 1 {
            results.push(path);
            continue;
        }
        if let Some(neighbors) = graph.outgoing.get(&current) {
            for (next_id, _kind) in neighbors {
                if !path.contains(&format_label_by_id(graph, next_id)) {
                    let mut new_path = path.clone();
                    new_path.push(format_label_by_id(graph, next_id));
                    queue.push_back((next_id.clone(), new_path));
                }
            }
        }
    }

    results
}

fn format_label_by_id(graph: &TraversalGraph, id: &crate::graph::NodeId) -> String {
    if let Some(node) = graph.nodes.get(id) {
        TraversalGraph::display_label(node)
    } else {
        id.0.clone()
    }
}

#[tool_router]
impl CallgraphMcpServer {
    #[tool(description = "Generate or load a callgraph for a Rust workspace. Returns a summary of the graph.")]
    async fn generate_callgraph(&self, Parameters(params): Parameters<GenerateParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                let graph = server.ensure_graph(
                    &params.manifest_path,
                    &params.json_path,
                    params.reload.unwrap_or(false),
                )?;
                let mut crate_names: Vec<_> = graph
                    .nodes
                    .values()
                    .map(|n| n.crate_name.clone())
                    .collect::<HashSet<_>>()
                    .into_iter()
                    .collect();
                crate_names.sort();
                let workspace_nodes = graph.nodes.values().filter(|n| n.is_workspace).count();
                let edges = graph.outgoing.values().map(|v| v.len()).sum::<usize>();
                Ok(json!({
                    "loaded": true,
                    "nodes": graph.nodes.len(),
                    "edges": edges,
                    "crates": crate_names,
                    "workspace_nodes": workspace_nodes,
                    "message": "Callgraph loaded. Use traverse_outgoing, traverse_incoming, search_nodes, or get_node_details to query."
                }))
            })
            .await,
        )
    }

    #[tool(description = "Traverse outgoing edges from a node to see what it calls.")]
    async fn traverse_outgoing(&self, Parameters(params): Parameters<TraverseParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                let depth = params.depth.unwrap_or(3);
                server.with_graph(&params.manifest_path, &params.json_path, |graph| {
                    let matches = graph.find_nodes(&params.node_pattern);
                    if matches.is_empty() {
                        return Err(format!("No node matched pattern: {}", params.node_pattern));
                    }
                    let match_labels: Vec<_> = matches
                        .iter()
                        .map(|n| TraversalGraph::display_label(n))
                        .collect();
                    let start_ids: Vec<_> = matches.iter().map(|m| m.id.clone()).collect();
                    let trees = graph.traverse(&start_ids, depth, true);
                    Ok(json!({
                        "direction": "outgoing",
                        "matches": match_labels,
                        "trees": trees,
                        "count": trees.len(),
                        "message": if trees.is_empty() { "No outgoing edges found." } else { "" }
                    }))
                })
            })
            .await,
        )
    }

    #[tool(description = "Traverse incoming edges to a node to see what calls it.")]
    async fn traverse_incoming(&self, Parameters(params): Parameters<TraverseParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                let depth = params.depth.unwrap_or(3);
                server.with_graph(&params.manifest_path, &params.json_path, |graph| {
                    let matches = graph.find_nodes(&params.node_pattern);
                    if matches.is_empty() {
                        return Err(format!("No node matched pattern: {}", params.node_pattern));
                    }
                    let match_labels: Vec<_> = matches
                        .iter()
                        .map(|n| TraversalGraph::display_label(n))
                        .collect();
                    let start_ids: Vec<_> = matches.iter().map(|m| m.id.clone()).collect();
                    let trees = graph.traverse(&start_ids, depth, false);
                    Ok(json!({
                        "direction": "incoming",
                        "matches": match_labels,
                        "trees": trees,
                        "count": trees.len(),
                        "message": if trees.is_empty() { "No incoming edges found." } else { "" }
                    }))
                })
            })
            .await,
        )
    }

    #[tool(description = "Find all call paths between two nodes up to a maximum depth.")]
    async fn find_call_paths(&self, Parameters(params): Parameters<FindPathsParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                let max_depth = params.max_depth.unwrap_or(5);
                server.with_graph(&params.manifest_path, &params.json_path, |graph| {
                    let from_matches = graph.find_nodes(&params.from_pattern);
                    let to_matches = graph.find_nodes(&params.to_pattern);
                    if from_matches.is_empty() {
                        return Err(format!("No node matched 'from' pattern: {}", params.from_pattern));
                    }
                    if to_matches.is_empty() {
                        return Err(format!("No node matched 'to' pattern: {}", params.to_pattern));
                    }

                    let mut all_paths = Vec::new();
                    for from in &from_matches {
                        for to in &to_matches {
                            let paths = find_paths_bfs(graph, &from.id, &to.id, max_depth);
                            for path in paths {
                                all_paths.push(path);
                            }
                        }
                    }

                    Ok(json!({
                        "paths": all_paths,
                        "count": all_paths.len(),
                        "message": if all_paths.is_empty() { "No paths found within depth limit." } else { "" }
                    }))
                })
            })
            .await,
        )
    }

    #[tool(description = "Search for nodes by name or qualified path pattern.")]
    async fn search_nodes(&self, Parameters(params): Parameters<SearchParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                server.with_graph(&params.manifest_path, &params.json_path, |graph| {
                    let matches = graph.find_nodes(&params.pattern);
                    let labels: Vec<_> = matches
                        .iter()
                        .map(|n| TraversalGraph::display_label(n))
                        .collect();
                    Ok(json!({
                        "matches": labels,
                        "count": labels.len(),
                        "message": if labels.is_empty() { "No nodes found." } else { "" }
                    }))
                })
            })
            .await,
        )
    }

    #[tool(description = "Get detailed information about a specific node.")]
    async fn get_node_details(&self, Parameters(params): Parameters<SearchParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                server.with_graph(&params.manifest_path, &params.json_path, |graph| {
                    let matches = graph.find_nodes(&params.pattern);
                    if matches.is_empty() {
                        return Err(format!("No node matched pattern: {}", params.pattern));
                    }
                    if matches.len() > 1 {
                        let labels: Vec<_> = matches
                            .iter()
                            .map(|n| TraversalGraph::display_label(n))
                            .collect();
                        return Ok(json!({
                            "matches": labels,
                            "count": labels.len(),
                            "message": format!("Multiple nodes matched ({}). Be more specific.", labels.len())
                        }));
                    }
                    Ok(json!({ "node": matches[0] }))
                })
            })
            .await,
        )
    }

    #[tool(description = "List crates present in the loaded callgraph.")]
    async fn list_crates(&self, Parameters(params): Parameters<GenerateParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                server.with_graph(&params.manifest_path, &params.json_path, |graph| {
                    let mut crates: Vec<_> = graph
                        .nodes
                        .values()
                        .map(|n| n.crate_name.clone())
                        .collect::<HashSet<_>>()
                        .into_iter()
                        .collect();
                    crates.sort();
                    Ok(json!({
                        "crates": crates,
                        "count": crates.len()
                    }))
                })
            })
            .await,
        )
    }

    #[tool(description = "Summarize the callgraph: entry points, deepest chains, hotspots, and leaf functions.")]
    async fn summarize_graph(&self, Parameters(params): Parameters<GenerateParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                server.with_graph(&params.manifest_path, &params.json_path, |graph| {
                    let summary = graph.summarize();
                    Ok(json!({
                        "total_nodes": summary.total_nodes,
                        "total_edges": summary.total_edges,
                        "max_call_depth": summary.max_depth.saturating_sub(1),
                        "max_degree": summary.max_degree,
                        "hotspots": summary.hotspots,
                        "entry_points": summary.entry_points,
                        "leaves": summary.leaves,
                        "deepest_chain_starts": summary.deepest_chain_starts
                    }))
                })
            })
            .await,
        )
    }

    #[tool(description = "Explore the workspace structure grouped by module/crate.")]
    async fn explore_workspace(&self, Parameters(params): Parameters<GenerateParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                server.with_graph(&params.manifest_path, &params.json_path, |graph| {
                    let groups = graph.explore_modules();
                    let total_functions: usize = groups.values().map(|v| v.len()).sum();
                    Ok(json!({
                        "modules": groups,
                        "total_modules": groups.len(),
                        "total_functions": total_functions
                    }))
                })
            })
            .await,
        )
    }

    #[tool(description = "Find workspace functions with no callers (potential dead code).")]
    async fn find_dead_code(&self, Parameters(params): Parameters<GenerateParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                server.with_graph(&params.manifest_path, &params.json_path, |graph| {
                    let dead = graph.find_dead_code();
                    Ok(json!({
                        "dead_functions": dead,
                        "count": dead.len(),
                        "message": if dead.is_empty() { "No orphaned workspace functions found." } else { "" }
                    }))
                })
            })
            .await,
        )
    }

    #[tool(description = "Find cycles (recursive call loops) in the workspace graph.")]
    async fn find_cycles(&self, Parameters(params): Parameters<GenerateParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                server.with_graph(&params.manifest_path, &params.json_path, |graph| {
                    let cycles = graph.find_cycles(10);
                    Ok(json!({
                        "cycles": cycles,
                        "count": cycles.len(),
                        "message": if cycles.is_empty() { "No cycles found within depth 10." } else { "" }
                    }))
                })
            })
            .await,
        )
    }

    #[tool(description = "Find bottleneck functions (high in-degree) in the workspace.")]
    async fn find_bottlenecks(&self, Parameters(params): Parameters<GenerateParams>) -> CallToolResult {
        result_to_tool_result(
            self.run_blocking_json(move |server| {
                server.with_graph(&params.manifest_path, &params.json_path, |graph| {
                    let results = graph.find_bottlenecks(3);
                    let bottlenecks: Vec<_> = results
                        .into_iter()
                        .map(|(name, deg)| json!({ "name": name, "in_degree": deg }))
                        .collect();
                    Ok(json!({
                        "bottlenecks": bottlenecks,
                        "count": bottlenecks.len(),
                        "message": if bottlenecks.is_empty() { "No bottlenecks found (min in-degree: 3)." } else { "" }
                    }))
                })
            })
            .await,
        )
    }
}

#[tool_handler(router = Self::tool_router())]
impl ServerHandler for CallgraphMcpServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(
            ServerCapabilities::builder()
                .enable_tools()
                .build(),
        )
        .with_protocol_version(ProtocolVersion::V_2024_11_05)
        .with_server_info(
            Implementation::new("sunbeam-callgraph-mcp", env!("CARGO_PKG_VERSION"))
                .with_title("sunbeam-callgraph MCP Server")
                .with_description("MCP server for Rust callgraph analysis"),
        )
        .with_instructions(
            "MCP server for Rust callgraph analysis. Use generate_callgraph first to load a workspace, then query with traverse_outgoing, traverse_incoming, find_call_paths, search_nodes, get_node_details, list_crates, summarize_graph, explore_workspace, find_dead_code, find_cycles, or find_bottlenecks.",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn synthetic_graph_json() -> String {
        r#"{
  "nodes": [
    {
      "id": "main",
      "name": "main",
      "qualified_path": "main",
      "crate_name": "demo",
      "module": [],
      "file": "src/main.rs",
      "line": 0,
      "col": 0,
      "is_workspace": true,
      "is_trait_method": false
    },
    {
      "id": "foo",
      "name": "foo",
      "qualified_path": "demo::foo",
      "crate_name": "demo",
      "module": [],
      "file": "src/main.rs",
      "line": 5,
      "col": 0,
      "is_workspace": true,
      "is_trait_method": false
    }
  ],
  "edges": [
    {
      "source": "main",
      "target": "foo",
      "kind": "DirectCall",
      "call_site_file": "src/main.rs",
      "call_site_line": 2,
      "call_site_col": 4,
      "dispatch": "direct",
      "is_recursive": false
    }
  ]
}"#
        .to_string()
    }

    fn rich_synthetic_graph_json() -> String {
        r#"{
  "nodes": [
    {"id": "demo::main", "name": "main", "qualified_path": "demo::main", "crate_name": "demo", "module": ["main"], "file": "src/main.rs", "line": 0, "col": 0, "is_workspace": true, "is_trait_method": false},
    {"id": "demo::foo", "name": "foo", "qualified_path": "demo::foo", "crate_name": "demo", "module": ["foo"], "file": "src/foo.rs", "line": 0, "col": 0, "is_workspace": true, "is_trait_method": false},
    {"id": "demo::bar", "name": "bar", "qualified_path": "demo::bar", "crate_name": "demo", "module": ["bar"], "file": "src/bar.rs", "line": 0, "col": 0, "is_workspace": true, "is_trait_method": false},
    {"id": "demo::a", "name": "a", "qualified_path": "demo::a", "crate_name": "demo", "module": ["a"], "file": "src/a.rs", "line": 0, "col": 0, "is_workspace": true, "is_trait_method": false},
    {"id": "demo::b", "name": "b", "qualified_path": "demo::b", "crate_name": "demo", "module": ["b"], "file": "src/b.rs", "line": 0, "col": 0, "is_workspace": true, "is_trait_method": false},
    {"id": "demo::bottleneck", "name": "bottleneck", "qualified_path": "demo::bottleneck", "crate_name": "demo", "module": ["bottleneck"], "file": "src/bottleneck.rs", "line": 0, "col": 0, "is_workspace": true, "is_trait_method": false},
    {"id": "demo::orphan", "name": "orphan", "qualified_path": "demo::orphan", "crate_name": "demo", "module": ["orphan"], "file": "src/orphan.rs", "line": 0, "col": 0, "is_workspace": true, "is_trait_method": false},
    {"id": "other::baz", "name": "baz", "qualified_path": "other::baz", "crate_name": "other", "module": ["baz"], "file": "src/baz.rs", "line": 0, "col": 0, "is_workspace": false, "is_trait_method": false}
  ],
  "edges": [
    {"source": "demo::main", "target": "demo::foo", "kind": "DirectCall", "call_site_file": "src/main.rs", "call_site_line": 2, "call_site_col": 4, "dispatch": "direct", "is_recursive": false},
    {"source": "demo::foo", "target": "demo::bar", "kind": "DirectCall", "call_site_file": "src/foo.rs", "call_site_line": 3, "call_site_col": 4, "dispatch": "direct", "is_recursive": false},
    {"source": "demo::a", "target": "demo::b", "kind": "DirectCall", "call_site_file": "src/a.rs", "call_site_line": 2, "call_site_col": 4, "dispatch": "direct", "is_recursive": false},
    {"source": "demo::b", "target": "demo::a", "kind": "DirectCall", "call_site_file": "src/b.rs", "call_site_line": 3, "call_site_col": 4, "dispatch": "direct", "is_recursive": false},
    {"source": "demo::main", "target": "demo::bottleneck", "kind": "DirectCall", "call_site_file": "src/main.rs", "call_site_line": 4, "call_site_col": 4, "dispatch": "direct", "is_recursive": false},
    {"source": "demo::foo", "target": "demo::bottleneck", "kind": "DirectCall", "call_site_file": "src/foo.rs", "call_site_line": 5, "call_site_col": 4, "dispatch": "direct", "is_recursive": false},
    {"source": "demo::a", "target": "demo::bottleneck", "kind": "DirectCall", "call_site_file": "src/a.rs", "call_site_line": 4, "call_site_col": 4, "dispatch": "direct", "is_recursive": false}
  ]
}"#
        .to_string()
    }

    fn write_synthetic_graph() -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!("callgraph-mcp-rich-{}.json", n));
        std::fs::write(&path, rich_synthetic_graph_json()).unwrap();
        path
    }

    #[tokio::test]
    async fn generate_callgraph_returns_structured_output() {
        let json_path = std::env::temp_dir().join("callgraph-mcp-test.json");
        std::fs::write(&json_path, synthetic_graph_json()).unwrap();

        let server = CallgraphMcpServer::new();
        let result = server
            .generate_callgraph(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some(json_path.to_string_lossy().to_string()),
                reload: None,
            }))
            .await;

        assert_eq!(result.is_error, Some(false));
        let content = result
            .structured_content
            .expect("structured_content should be present");
        assert_eq!(content["nodes"], 2);
        assert_eq!(content["edges"], 1);
        assert_eq!(content["crates"].as_array().unwrap().len(), 1);
        assert_eq!(content["workspace_nodes"], 2);
    }

    #[tokio::test]
    async fn generate_callgraph_returns_structured_error_for_missing_json() {
        let server = CallgraphMcpServer::new();
        let result = server
            .generate_callgraph(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some("/tmp/does-not-exist-callgraph.json".into()),
                reload: None,
            }))
            .await;

        assert_eq!(result.is_error, Some(true));
        assert!(result.structured_content.is_some());
    }

    #[tokio::test]
    async fn generate_callgraph_counts_rich_graph() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let result = server
            .generate_callgraph(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                reload: None,
            }))
            .await;

        assert_eq!(result.is_error, Some(false));
        let content = result.structured_content.expect("structured_content");
        assert_eq!(content["nodes"], 8);
        assert_eq!(content["edges"], 7);
        let crates: HashSet<_> = content["crates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(crates, HashSet::from(["demo".to_string(), "other".to_string()]));
        assert_eq!(content["workspace_nodes"], 7);
    }

    #[tokio::test]
    async fn traverse_outgoing_from_main() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let result = server
            .traverse_outgoing(Parameters(TraverseParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                node_pattern: "demo::main".into(),
                depth: Some(3),
            }))
            .await;

        assert_eq!(result.is_error, Some(false));
        let content = result.structured_content.expect("structured_content");
        assert_eq!(content["direction"], "outgoing");
        assert_eq!(content["count"], 1);
        let matches: Vec<_> = content["matches"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(matches, vec!["demo::main"]);

        let trees = content["trees"].as_array().unwrap();
        assert_eq!(trees.len(), 1);
        assert_eq!(trees[0]["node"]["qualified_path"], "demo::main");
        let children: HashSet<_> = trees[0]["children"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["node"]["qualified_path"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            children,
            HashSet::from(["demo::foo".to_string(), "demo::bottleneck".to_string()])
        );
    }

    #[tokio::test]
    async fn traverse_incoming_to_bar() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let result = server
            .traverse_incoming(Parameters(TraverseParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                node_pattern: "demo::bar".into(),
                depth: Some(3),
            }))
            .await;

        assert_eq!(result.is_error, Some(false));
        let content = result.structured_content.expect("structured_content");
        assert_eq!(content["direction"], "incoming");
        assert_eq!(content["count"], 1);

        let trees = content["trees"].as_array().unwrap();
        assert_eq!(trees.len(), 1);
        let root = &trees[0];
        assert_eq!(root["node"]["qualified_path"], "demo::bar");
        let foo = &root["children"].as_array().unwrap()[0];
        assert_eq!(foo["node"]["qualified_path"], "demo::foo");
        let main = &foo["children"].as_array().unwrap()[0];
        assert_eq!(main["node"]["qualified_path"], "demo::main");
    }

    #[tokio::test]
    async fn find_call_paths_main_to_bar() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let result = server
            .find_call_paths(Parameters(FindPathsParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                from_pattern: "demo::main".into(),
                to_pattern: "demo::bar".into(),
                max_depth: Some(5),
            }))
            .await;

        assert_eq!(result.is_error, Some(false));
        let content = result.structured_content.expect("structured_content");
        assert_eq!(content["count"], 1);
        let paths = content["paths"].as_array().unwrap();
        assert_eq!(paths.len(), 1);
        let labels: Vec<_> = paths[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(labels, vec!["demo::main", "demo::foo", "demo::bar"]);
    }

    #[tokio::test]
    async fn search_nodes_token_and_exact() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();

        let token_result = server
            .search_nodes(Parameters(SearchParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                pattern: "foo".into(),
            }))
            .await;
        assert_eq!(token_result.is_error, Some(false));
        let token_content = token_result.structured_content.expect("structured_content");
        assert_eq!(token_content["count"], 1);
        assert!(token_content["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "demo::foo"));

        let exact_result = server
            .search_nodes(Parameters(SearchParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                pattern: "exact:demo::foo".into(),
            }))
            .await;
        assert_eq!(exact_result.is_error, Some(false));
        let exact_content = exact_result.structured_content.expect("structured_content");
        assert_eq!(exact_content["count"], 1);
        assert_eq!(exact_content["matches"].as_array().unwrap()[0], "demo::foo");
    }

    #[tokio::test]
    async fn get_node_details_single_and_ambiguous() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();

        let single_result = server
            .get_node_details(Parameters(SearchParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                pattern: "exact:demo::foo".into(),
            }))
            .await;
        assert_eq!(single_result.is_error, Some(false));
        let single_content = single_result.structured_content.expect("structured_content");
        assert_eq!(single_content["node"]["qualified_path"], "demo::foo");

        let ambiguous_result = server
            .get_node_details(Parameters(SearchParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                pattern: "demo".into(),
            }))
            .await;
        assert_eq!(ambiguous_result.is_error, Some(false));
        let ambiguous_content = ambiguous_result.structured_content.expect("structured_content");
        assert_eq!(ambiguous_content["count"], 7);
        let matches = ambiguous_content["matches"].as_array().unwrap();
        assert!(matches.iter().all(|v| v.as_str().unwrap().starts_with("demo::")));
    }

    #[tokio::test]
    async fn list_crates_returns_expected() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let result = server
            .list_crates(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                reload: None,
            }))
            .await;

        assert_eq!(result.is_error, Some(false));
        let content = result.structured_content.expect("structured_content");
        let crates: Vec<_> = content["crates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(crates, vec!["demo", "other"]);
        assert_eq!(content["count"], 2);
    }

    #[tokio::test]
    async fn summarize_graph_fields() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let result = server
            .summarize_graph(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                reload: None,
            }))
            .await;

        assert_eq!(result.is_error, Some(false));
        let content = result.structured_content.expect("structured_content");
        assert_eq!(content["total_nodes"], 8);
        assert_eq!(content["total_edges"], 7);
        assert_eq!(content["max_call_depth"], 2);
        assert_eq!(content["max_degree"], 3);

        let hotspots: HashSet<_> = content["hotspots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            hotspots,
            HashSet::from([
                "demo::a".to_string(),
                "demo::bottleneck".to_string(),
                "demo::foo".to_string(),
            ])
        );

        let entry_points: HashSet<_> = content["entry_points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            entry_points,
            HashSet::from(["demo::main".to_string(), "demo::orphan".to_string()])
        );

        let leaves: HashSet<_> = content["leaves"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            leaves,
            HashSet::from([
                "demo::bar".to_string(),
                "demo::bottleneck".to_string(),
                "demo::orphan".to_string(),
            ])
        );

        let deepest: HashSet<_> = content["deepest_chain_starts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            deepest,
            HashSet::from(["demo::main".to_string(), "demo::b".to_string()])
        );
    }

    #[tokio::test]
    async fn explore_workspace_groups() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let result = server
            .explore_workspace(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                reload: None,
            }))
            .await;

        assert_eq!(result.is_error, Some(false));
        let content = result.structured_content.expect("structured_content");
        assert_eq!(content["total_modules"], 7);
        assert_eq!(content["total_functions"], 7);

        let modules = content["modules"].as_object().unwrap();
        let expected: HashSet<_> = [
            "demo::main",
            "demo::foo",
            "demo::bar",
            "demo::a",
            "demo::b",
            "demo::bottleneck",
            "demo::orphan",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let actual: HashSet<_> = modules.keys().cloned().collect();
        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn find_dead_code_returns_orphan() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let result = server
            .find_dead_code(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                reload: None,
            }))
            .await;

        assert_eq!(result.is_error, Some(false));
        let content = result.structured_content.expect("structured_content");
        assert_eq!(content["count"], 1);
        let dead: Vec<_> = content["dead_functions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(dead, vec!["demo::orphan"]);
    }

    #[tokio::test]
    async fn find_cycles_returns_cycle() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let result = server
            .find_cycles(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                reload: None,
            }))
            .await;

        assert_eq!(result.is_error, Some(false));
        let content = result.structured_content.expect("structured_content");
        assert_eq!(content["count"], 1);
        let cycles = content["cycles"].as_array().unwrap();
        assert_eq!(cycles.len(), 1);
        let cycle: Vec<_> = cycles[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(cycle, vec!["demo::a", "demo::b", "demo::a"]);
    }

    #[tokio::test]
    async fn find_bottlenecks_returns_bottleneck() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let result = server
            .find_bottlenecks(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some(path.to_string_lossy().to_string()),
                reload: None,
            }))
            .await;

        assert_eq!(result.is_error, Some(false));
        let content = result.structured_content.expect("structured_content");
        assert_eq!(content["count"], 1);
        let bottlenecks = content["bottlenecks"].as_array().unwrap();
        assert_eq!(bottlenecks.len(), 1);
        assert_eq!(bottlenecks[0]["name"], "demo::bottleneck");
        assert_eq!(bottlenecks[0]["in_degree"], 3);
    }

    #[test]
    fn panic_message_extracts_string_payloads() {
        assert_eq!(panic_message(Box::new("invalid offset")), "invalid offset");
        assert_eq!(panic_message(Box::new(String::from("boom"))), "boom");
        assert_eq!(panic_message(Box::new(42u32)), "unknown panic");
    }

    /// Regression test for the `{"error":"invalid offset"}` failure mode:
    /// a panic inside a tool body (e.g. `LineIndex::line_col` panicking on a
    /// stale offset) must be caught and surfaced as a structured tool error,
    /// not crash the server.
    #[tokio::test]
    async fn run_blocking_json_surfaces_panic_as_structured_error() {
        let server = CallgraphMcpServer::new();
        let result = server
            .run_blocking_json(|_| -> Result<serde_json::Value, String> {
                panic!("invalid offset")
            })
            .await;

        let tool_result = result_to_tool_result(result);
        assert_eq!(tool_result.is_error, Some(true));
        let content = tool_result
            .structured_content
            .expect("structured_content should be present");
        assert_eq!(content["error"], "invalid offset");
    }

    #[tokio::test]
    async fn run_blocking_json_passes_through_ok_and_err() {
        let server = CallgraphMcpServer::new();

        let ok = server
            .run_blocking_json(|_| Ok(json!({ "fine": true })))
            .await;
        assert_eq!(ok.unwrap(), json!({ "fine": true }));

        let err = server
            .run_blocking_json(|_| Err("deliberate".to_string()))
            .await;
        assert_eq!(err.unwrap_err(), "deliberate");
    }

    #[test]
    fn result_to_tool_result_maps_ok_and_err() {
        let ok = result_to_tool_result(Ok(json!({ "a": 1 })));
        assert_eq!(ok.is_error, Some(false));
        assert_eq!(ok.structured_content.unwrap(), json!({ "a": 1 }));

        let err = result_to_tool_result(Err("nope".to_string()));
        assert_eq!(err.is_error, Some(true));
        assert_eq!(err.structured_content.unwrap(), json!({ "error": "nope" }));
    }

    #[tokio::test]
    async fn ensure_graph_serves_second_call_from_memory_cache() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let params = || GenerateParams {
            manifest_path: None,
            json_path: Some(path.to_string_lossy().to_string()),
            reload: None,
        };

        let first = server.generate_callgraph(Parameters(params())).await;
        assert_eq!(first.is_error, Some(false));

        // Removing the file must not matter: the second call is served from
        // the in-memory cache.
        std::fs::remove_file(&path).unwrap();
        let second = server.generate_callgraph(Parameters(params())).await;
        assert_eq!(second.is_error, Some(false));
        let content = second.structured_content.expect("structured_content");
        assert_eq!(content["nodes"], 8);
    }

    #[tokio::test]
    async fn ensure_graph_reload_bypasses_memory_cache() {
        let path = write_synthetic_graph();
        let server = CallgraphMcpServer::new();
        let json = path.to_string_lossy().to_string();

        let first = server
            .generate_callgraph(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some(json.clone()),
                reload: None,
            }))
            .await;
        assert_eq!(first.is_error, Some(false));

        std::fs::remove_file(&path).unwrap();
        let reloaded = server
            .generate_callgraph(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some(json),
                reload: Some(true),
            }))
            .await;
        assert_eq!(reloaded.is_error, Some(true));
    }

    #[tokio::test]
    async fn tools_handle_empty_graph() {
        let path = std::env::temp_dir().join("callgraph-mcp-empty.json");
        std::fs::write(&path, r#"{"nodes": [], "edges": []}"#).unwrap();
        let json = path.to_string_lossy().to_string();
        let server = CallgraphMcpServer::new();

        let dead = server
            .find_dead_code(Parameters(GenerateParams {
                manifest_path: None,
                json_path: Some(json.clone()),
                reload: None,
            }))
            .await;
        assert_eq!(dead.is_error, Some(false));
        let content = dead.structured_content.expect("structured_content");
        assert_eq!(content["count"], 0);

        // Pattern-based tools must return a proper error, not panic, when
        // nothing can match.
        let traverse = server
            .traverse_outgoing(Parameters(TraverseParams {
                manifest_path: None,
                json_path: Some(json),
                node_pattern: "anything".into(),
                depth: None,
            }))
            .await;
        assert_eq!(traverse.is_error, Some(true));
        let content = traverse.structured_content.expect("structured_content");
        assert!(
            content["error"]
                .as_str()
                .unwrap()
                .contains("No node matched")
        );
    }

    #[test]
    fn find_manifest_locates_workspace_manifest() {
        // Tests run with the package root as the working directory.
        let manifest = find_manifest().expect("should find Cargo.toml");
        assert_eq!(manifest.file_name().unwrap(), "Cargo.toml");
        assert!(manifest.is_file());
    }
}
