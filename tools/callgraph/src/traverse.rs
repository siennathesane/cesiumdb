// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::graph::{EdgeKind, Node, NodeId};

#[derive(Deserialize)]
struct JsonGraph {
    nodes: Vec<Node>,
    edges: Vec<JsonEdge>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct JsonEdge {
    source: String,
    target: String,
    kind: EdgeKind,
    #[serde(default)]
    call_site_file: Option<String>,
    #[serde(default)]
    call_site_line: Option<u32>,
    #[serde(default)]
    call_site_col: Option<u32>,
    #[serde(default)]
    dispatch: String,
    #[serde(default)]
    is_recursive: bool,
}

/// Lightweight graph representation for traversal, built from JSON.
#[derive(Debug, Clone)]
pub struct TraversalGraph {
    pub nodes: HashMap<NodeId, Node>,
    /// outgoing edges: node_id -> [(target_id, edge_kind)]
    pub outgoing: HashMap<NodeId, Vec<(NodeId, EdgeKind)>>,
    /// incoming edges: node_id -> [(source_id, edge_kind)]
    pub incoming: HashMap<NodeId, Vec<(NodeId, EdgeKind)>>,
}

impl TraversalGraph {
    pub fn load(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .with_context(|| format!("Failed to open graph: {}", path.display()))?;
        let json: JsonGraph = serde_json::from_reader(file)
            .with_context(|| format!("Failed to parse graph JSON: {}", path.display()))?;

        let mut nodes = HashMap::new();
        let mut outgoing: HashMap<NodeId, Vec<(NodeId, EdgeKind)>> = HashMap::new();
        let mut incoming: HashMap<NodeId, Vec<(NodeId, EdgeKind)>> = HashMap::new();

        for node in json.nodes {
            nodes.insert(node.id.clone(), node);
        }

        for edge in json.edges {
            let src = NodeId(edge.source);
            let dst = NodeId(edge.target);
            outgoing.entry(src.clone()).or_default().push((dst.clone(), edge.kind));
            incoming.entry(dst).or_default().push((src, edge.kind));
        }

        Ok(TraversalGraph {
            nodes,
            outgoing,
            incoming,
        })
    }

    pub fn empty() -> Self {
        Self {
            nodes: HashMap::new(),
            outgoing: HashMap::new(),
            incoming: HashMap::new(),
        }
    }

    /// Format a node the same way display tools do (e.g. "main (L8)" or "handlers::init_server").
    pub fn display_label(node: &Node) -> String {
        if node.qualified_path.contains("::") {
            node.qualified_path.clone()
        } else if let Some(line) = node.line {
            format!("{} (L{})", node.qualified_path, line + 1)
        } else {
            node.qualified_path.clone()
        }
    }

    /// Find nodes matching an expressive search pattern.
    ///
    /// See `crate::search::find_nodes` for supported syntax.
    pub fn find_nodes(&self, pattern: &str) -> Vec<&Node> {
        crate::search::find_nodes(self, pattern)
    }

    /// Traverse from the given start nodes up to `max_depth`.
    /// `outgoing` = true follows outgoing edges (callees), false follows incoming (callers).
    pub fn traverse(
        &self,
        start_ids: &[NodeId],
        max_depth: usize,
        outgoing: bool,
    ) -> Vec<TreeNode> {
        let mut visited: HashSet<NodeId> = HashSet::new();
        let mut queue: VecDeque<(NodeId, usize)> = VecDeque::new();

        for id in start_ids {
            if self.nodes.contains_key(id) {
                queue.push_back((id.clone(), 0));
                visited.insert(id.clone());
            }
        }

        let adj = if outgoing {
            &self.outgoing
        } else {
            &self.incoming
        };

        // First pass: discover all reachable nodes and build parent->children map.
        let mut children: HashMap<NodeId, Vec<(NodeId, EdgeKind)>> = HashMap::new();

        while let Some((current_id, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }
            if let Some(neighbors) = adj.get(&current_id) {
                for (neighbor_id, kind) in neighbors {
                    children
                        .entry(current_id.clone())
                        .or_default()
                        .push((neighbor_id.clone(), *kind));
                    if visited.insert(neighbor_id.clone()) {
                        queue.push_back((neighbor_id.clone(), depth + 1));
                    }
                }
            }
        }

        // Second pass: build tree from start nodes, pruning to visited set.
        let mut roots = Vec::new();
        for id in start_ids {
            if let Some(node) = self.nodes.get(id) {
                roots.push(self.build_tree_node(&node.id, &children, &visited, max_depth, 0));
            }
        }
        roots
    }

    fn build_tree_node(
        &self,
        id: &NodeId,
        children: &HashMap<NodeId, Vec<(NodeId, EdgeKind)>>,
        visited: &HashSet<NodeId>,
        max_depth: usize,
        depth: usize,
    ) -> TreeNode {
        let node = self.nodes.get(id).cloned().unwrap_or_else(|| Node {
            id: id.clone(),
            name: id.0.clone(),
            qualified_path: id.0.clone(),
            crate_name: "unknown".into(),
            module_path: Vec::new(),
            file_path: None,
            line: None,
            col: None,
            end_line: None,
            end_col: None,
            visibility: None,
            signature: None,
            signature_hash: None,
            param_count: None,
            return_type: None,
            is_workspace: false,
            is_trait_method: false,
            is_trait_impl: false,
            is_async: false,
            is_unsafe: false,
            is_extern: false,
        });

        let mut child_nodes = Vec::new();
        if depth < max_depth {
            if let Some(child_ids) = children.get(id) {
                for (child_id, _kind) in child_ids {
                    if visited.contains(child_id) {
                        child_nodes.push(self.build_tree_node(
                            child_id, children, visited, max_depth, depth + 1,
                        ));
                    }
                }
            }
        }

        TreeNode { node, edge_kinds: child_ids_to_kinds(children.get(id)), children: child_nodes }
    }

    /// Compute graph analytics: entry points, deepest chain, most connected, leaves.
    pub fn summarize(&self) -> GraphSummary {
        let mut entry_points = Vec::new();
        let mut leaves = Vec::new();
        let mut max_degree = 0usize;
        let mut hotspots = Vec::new();
        let mut max_depth = 0usize;
        let mut deepest = Vec::new();

        for (id, node) in &self.nodes {
            let out_deg = self.outgoing.get(id).map(|v| v.len()).unwrap_or(0);
            let in_deg = self.incoming.get(id).map(|v| v.len()).unwrap_or(0);

            if in_deg == 0 && node.is_workspace {
                entry_points.push(Self::display_label(node));
            }
            if out_deg == 0 && node.is_workspace {
                leaves.push(Self::display_label(node));
            }
            let deg = in_deg + out_deg;
            if deg > max_degree {
                max_degree = deg;
                hotspots.clear();
                hotspots.push(Self::display_label(node));
            } else if deg == max_degree && deg > 0 {
                hotspots.push(Self::display_label(node));
            }

            // Longest outgoing path from this node
            let depth = self.longest_path_depth(id, &mut HashSet::new());
            if depth > max_depth {
                max_depth = depth;
                deepest.clear();
                deepest.push(Self::display_label(node));
            } else if depth == max_depth && depth > 0 {
                deepest.push(Self::display_label(node));
            }
        }

        entry_points.sort();
        leaves.sort();
        hotspots.sort();
        deepest.sort();

        GraphSummary {
            total_nodes: self.nodes.len(),
            total_edges: self.outgoing.values().map(|v| v.len()).sum(),
            entry_points,
            leaves,
            max_degree,
            hotspots,
            max_depth,
            deepest_chain_starts: deepest,
        }
    }

    fn longest_path_depth(&self, id: &NodeId, visited: &mut HashSet<NodeId>) -> usize {
        if !visited.insert(id.clone()) {
            return 0;
        }
        let mut max = 0;
        if let Some(neighbors) = self.outgoing.get(id) {
            for (next, _) in neighbors {
                let d = self.longest_path_depth(next, visited);
                if d > max {
                    max = d;
                }
            }
        }
        visited.remove(id);
        max + 1
    }

    /// Find workspace nodes with zero incoming edges that are not obvious entry points.
    pub fn find_dead_code(&self) -> Vec<String> {
        let mut dead = Vec::new();
        for (id, node) in &self.nodes {
            if !node.is_workspace {
                continue;
            }
            let in_deg = self.incoming.get(id).map(|v| v.len()).unwrap_or(0);
            if in_deg == 0 {
                let name = node.name.to_lowercase();
                let path = node.qualified_path.to_lowercase();
                let is_entry = name == "main"
                    || name.starts_with("test_")
                    || path.contains("::main")
                    || path.contains("#test")
                    || node.is_trait_method;
                if !is_entry {
                    dead.push(Self::display_label(node));
                }
            }
        }
        dead.sort();
        dead
    }

    /// Find simple cycles in the workspace call graph.
    pub fn find_cycles(&self, max_depth: usize) -> Vec<Vec<String>> {
        let mut cycles = Vec::new();
        let mut seen_cycles: HashSet<Vec<String>> = HashSet::new();

        for (start_id, node) in &self.nodes {
            if !node.is_workspace {
                continue;
            }
            let mut path = vec![Self::display_label(node)];
            let mut visited = HashSet::new();
            visited.insert(start_id.clone());
            self.cycle_dfs(start_id, start_id, &mut path, &mut visited, &mut cycles, &mut seen_cycles, max_depth);
        }

        cycles
    }

    fn cycle_dfs(
        &self,
        start: &NodeId,
        current: &NodeId,
        path: &mut Vec<String>,
        visited: &mut HashSet<NodeId>,
        cycles: &mut Vec<Vec<String>>,
        seen: &mut HashSet<Vec<String>>,
        max_depth: usize,
    ) {
        if path.len() > max_depth {
            return;
        }
        if let Some(neighbors) = self.outgoing.get(current) {
            for (next, _) in neighbors {
                if next == start && path.len() > 1 {
                    // Normalize the cycle so it always starts from the lexicographically
                    // smallest node. This makes output deterministic and deduplicates
                    // the same cycle discovered from different starting nodes.
                    let min_pos = path.iter().enumerate().min_by_key(|(_, s)| *s).map(|(i, _)| i).unwrap_or(0);
                    let normalized: Vec<_> = path.iter().cycle().skip(min_pos).take(path.len()).cloned().collect();
                    if seen.insert(normalized.clone()) {
                        let mut cycle = normalized.clone();
                        cycle.push(normalized[0].clone());
                        cycles.push(cycle);
                    }
                    continue;
                }
                if visited.insert(next.clone()) {
                    path.push(Self::display_label(self.nodes.get(next).unwrap()));
                    self.cycle_dfs(start, next, path, visited, cycles, seen, max_depth);
                    path.pop();
                    visited.remove(next);
                }
            }
        }
    }

    /// Group nodes by crate and module for exploration.
    pub fn explore_modules(&self) -> HashMap<String, Vec<String>> {
        let mut groups: HashMap<String, Vec<String>> = HashMap::new();
        for node in self.nodes.values() {
            if !node.is_workspace {
                continue;
            }
            let module = if node.module_path.is_empty() {
                node.crate_name.clone()
            } else {
                format!("{}::{}", node.crate_name, node.module_path.join("::"))
            };
            groups.entry(module).or_default().push(Self::display_label(node));
        }
        for list in groups.values_mut() {
            list.sort();
        }
        groups
    }

    /// Find bottleneck nodes (high in-degree workspace nodes).
    pub fn find_bottlenecks(&self, min_in_degree: usize) -> Vec<(String, usize)> {
        let mut results = Vec::new();
        for (id, node) in &self.nodes {
            if !node.is_workspace {
                continue;
            }
            let in_deg = self.incoming.get(id).map(|v| v.len()).unwrap_or(0);
            if in_deg >= min_in_degree {
                results.push((Self::display_label(node), in_deg));
            }
        }
        results.sort_by(|a, b| b.1.cmp(&a.1));
        results
    }
}

#[derive(Debug, Serialize)]
pub struct GraphSummary {
    pub total_nodes: usize,
    pub total_edges: usize,
    pub entry_points: Vec<String>,
    pub leaves: Vec<String>,
    pub max_degree: usize,
    pub hotspots: Vec<String>,
    pub max_depth: usize,
    pub deepest_chain_starts: Vec<String>,
}

fn child_ids_to_kinds(
    children: Option<&Vec<(NodeId, EdgeKind)>>,
) -> HashMap<String, EdgeKind> {
    let mut map = HashMap::new();
    if let Some(list) = children {
        for (id, kind) in list {
            map.insert(id.0.clone(), *kind);
        }
    }
    map
}

#[derive(Serialize)]
pub struct TreeNode {
    pub node: Node,
    pub edge_kinds: HashMap<String, EdgeKind>,
    pub children: Vec<TreeNode>,
}

pub fn print_tree(nodes: &[TreeNode], outgoing: bool) {
    for (i, root) in nodes.iter().enumerate() {
        print_tree_node(root, &[], i == nodes.len() - 1, outgoing);
    }
}

fn print_tree_node(node: &TreeNode, prefix: &[bool], is_last: bool, outgoing: bool) {
    let label = format_label(&node.node);
    let connector = if prefix.is_empty() {
        label
    } else {
        let branch = if is_last { "└── " } else { "├── " };
        let indent: String = prefix
            .iter()
            .map(|&last| if last { "    " } else { "│   " })
            .collect();
        format!("{}{}{}", indent, branch, label)
    };
    println!("{}", connector);

    let mut new_prefix = prefix.to_vec();
    new_prefix.push(is_last);

    for (i, child) in node.children.iter().enumerate() {
        let edge_label = edge_label_for_kind(
            node.edge_kinds.get(&child.node.id.0),
            outgoing,
        );
        let child_is_last = i == node.children.len() - 1;
        let mut child_prefix = new_prefix.clone();
        if !edge_label.is_empty() {
            // Print edge kind annotation as an intermediate node.
            let branch = if child_is_last { "└── " } else { "├── " };
            let indent: String = child_prefix
                .iter()
                .map(|&last| if last { "    " } else { "│   " })
                .collect();
            println!("{}{}[{}]", indent, branch, edge_label);
            child_prefix.push(child_is_last);
        }
        print_tree_node(child, &child_prefix, child_is_last, outgoing);
    }
}

fn format_label(node: &Node) -> String {
    if node.qualified_path.contains("::") {
        node.qualified_path.clone()
    } else if let Some(line) = node.line {
        format!("{} (L{})", node.qualified_path, line + 1)
    } else {
        node.qualified_path.clone()
    }
}

fn edge_label_for_kind(kind: Option<&EdgeKind>, _outgoing: bool) -> String {
    match kind {
        Some(EdgeKind::DirectCall) => "",
        Some(EdgeKind::StaticTraitCall) => "impl",
        Some(EdgeKind::TraitDefCall) => "trait",
        Some(EdgeKind::DynamicDispatch) => "dyn",
        None => "",
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_node(path: &str, crate_name: &str, module: &[&str], workspace: bool) -> Node {
        let name = path.rsplit("::").next().unwrap_or(path).to_string();
        Node {
            id: NodeId(path.to_string()),
            name,
            qualified_path: path.to_string(),
            crate_name: crate_name.to_string(),
            module_path: module.iter().map(|s| s.to_string()).collect(),
            file_path: Some("/src/lib.rs".to_string()),
            line: None,
            col: None,
            end_line: None,
            end_col: None,
            visibility: Some("pub".to_string()),
            signature: Some(format!("fn {}()", path)),
            signature_hash: None,
            param_count: None,
            return_type: Some("()".to_string()),
            is_workspace: workspace,
            is_trait_method: false,
            is_trait_impl: false,
            is_async: false,
            is_unsafe: false,
            is_extern: false,
        }
    }

    fn insert_node(graph: &mut TraversalGraph, node: Node) {
        graph.nodes.insert(node.id.clone(), node);
    }

    fn add_edge(graph: &mut TraversalGraph, src: &str, dst: &str, kind: EdgeKind) {
        let src_id = NodeId(src.to_string());
        let dst_id = NodeId(dst.to_string());
        graph
            .outgoing
            .entry(src_id.clone())
            .or_default()
            .push((dst_id.clone(), kind));
        graph
            .incoming
            .entry(dst_id)
            .or_default()
            .push((src_id, kind));
    }

    #[test]
    fn empty_graph_has_no_nodes_or_edges() {
        let graph = TraversalGraph::empty();
        assert!(graph.nodes.is_empty());
        assert!(graph.outgoing.is_empty());
        assert!(graph.incoming.is_empty());
    }

    #[test]
    fn empty_graph_queries_return_no_results() {
        let graph = TraversalGraph::empty();
        assert!(graph.find_nodes("main").is_empty());
        let summary = graph.summarize();
        assert_eq!(summary.total_nodes, 0);
        assert_eq!(summary.total_edges, 0);
        assert!(graph.find_dead_code().is_empty());
        assert!(graph.find_cycles(10).is_empty());
        assert!(graph.find_bottlenecks(3).is_empty());
        assert!(graph.explore_modules().is_empty());
    }

    #[test]
    fn load_from_json_file() {
        let json = r#"{
            "nodes": [
                {
                    "id": "a::main",
                    "name": "main",
                    "qualified_path": "a::main",
                    "crate_name": "a",
                    "module": ["mod"],
                    "file": "/src/lib.rs",
                    "line": 1,
                    "col": 1,
                    "is_workspace": true,
                    "is_trait_method": false
                },
                {
                    "id": "a::helper",
                    "name": "helper",
                    "qualified_path": "a::helper",
                    "crate_name": "a",
                    "module": ["mod"],
                    "file": "/src/lib.rs",
                    "line": 5,
                    "col": 1,
                    "is_workspace": true,
                    "is_trait_method": false
                }
            ],
            "edges": [
                {"source": "a::main", "target": "a::helper", "kind": "DirectCall"}
            ]
        }"#;
        let path = std::env::temp_dir().join(format!("callgraph_test_{}.json", std::process::id()));
        std::fs::write(&path, json).unwrap();
        let graph = TraversalGraph::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(graph.nodes.len(), 2);
        assert_eq!(
            graph
                .outgoing
                .get(&NodeId("a::main".to_string()))
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn display_label_uses_qualified_path() {
        let node = make_node("crate::module::func", "crate", &["module"], true);
        assert_eq!(TraversalGraph::display_label(&node), "crate::module::func");
    }

    #[test]
    fn display_label_bare_name_with_line() {
        let mut node = make_node("main", "crate", &[], true);
        node.line = Some(9);
        assert_eq!(TraversalGraph::display_label(&node), "main (L10)");
    }

    #[test]
    fn display_label_bare_name_without_line() {
        let node = make_node("main", "crate", &[], true);
        assert_eq!(TraversalGraph::display_label(&node), "main");
    }

    #[test]
    fn traverse_outgoing_chain() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("a", "crate", &[], true));
        insert_node(&mut graph, make_node("b", "crate", &[], true));
        insert_node(&mut graph, make_node("c", "crate", &[], true));
        add_edge(&mut graph, "a", "b", EdgeKind::DirectCall);
        add_edge(&mut graph, "b", "c", EdgeKind::DirectCall);
        let trees = graph.traverse(&[NodeId("a".to_string())], 10, true);
        assert_eq!(trees.len(), 1);
        assert_eq!(trees[0].children.len(), 1);
        assert_eq!(trees[0].children[0].children.len(), 1);
    }

    #[test]
    fn traverse_incoming_chain() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("a", "crate", &[], true));
        insert_node(&mut graph, make_node("b", "crate", &[], true));
        insert_node(&mut graph, make_node("c", "crate", &[], true));
        add_edge(&mut graph, "a", "b", EdgeKind::DirectCall);
        add_edge(&mut graph, "b", "c", EdgeKind::DirectCall);
        let trees = graph.traverse(&[NodeId("c".to_string())], 10, false);
        assert_eq!(trees.len(), 1);
        assert_eq!(trees[0].children.len(), 1);
        assert_eq!(trees[0].children[0].children.len(), 1);
    }

    #[test]
    fn traverse_respects_max_depth() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("a", "crate", &[], true));
        insert_node(&mut graph, make_node("b", "crate", &[], true));
        insert_node(&mut graph, make_node("c", "crate", &[], true));
        add_edge(&mut graph, "a", "b", EdgeKind::DirectCall);
        add_edge(&mut graph, "b", "c", EdgeKind::DirectCall);
        let trees = graph.traverse(&[NodeId("a".to_string())], 1, true);
        assert_eq!(trees[0].children.len(), 1);
        assert!(trees[0].children[0].children.is_empty());
    }

    #[test]
    fn traverse_missing_start_returns_empty() {
        let graph = TraversalGraph::empty();
        let trees = graph.traverse(&[NodeId("missing".to_string())], 10, true);
        assert!(trees.is_empty());
    }

    #[test]
    fn summarize_entry_points_and_leaves() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("main", "crate", &[], true));
        insert_node(&mut graph, make_node("leaf", "crate", &[], true));
        insert_node(&mut graph, make_node("middle", "crate", &[], true));
        add_edge(&mut graph, "main", "middle", EdgeKind::DirectCall);
        add_edge(&mut graph, "middle", "leaf", EdgeKind::DirectCall);
        let summary = graph.summarize();
        assert_eq!(summary.total_nodes, 3);
        assert_eq!(summary.total_edges, 2);
        assert_eq!(summary.entry_points, vec!["main"]);
        assert_eq!(summary.leaves, vec!["leaf"]);
    }

    #[test]
    fn summarize_hotspots() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("hub", "crate", &[], true));
        insert_node(&mut graph, make_node("a", "crate", &[], true));
        insert_node(&mut graph, make_node("b", "crate", &[], true));
        insert_node(&mut graph, make_node("c", "crate", &[], true));
        insert_node(&mut graph, make_node("d", "crate", &[], true));
        add_edge(&mut graph, "a", "hub", EdgeKind::DirectCall);
        add_edge(&mut graph, "b", "hub", EdgeKind::DirectCall);
        add_edge(&mut graph, "hub", "c", EdgeKind::DirectCall);
        add_edge(&mut graph, "hub", "d", EdgeKind::DirectCall);
        let summary = graph.summarize();
        assert_eq!(summary.max_degree, 4);
        assert_eq!(summary.hotspots, vec!["hub"]);
    }

    #[test]
    fn summarize_deepest_chain_starts() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("a", "crate", &[], true));
        insert_node(&mut graph, make_node("b", "crate", &[], true));
        insert_node(&mut graph, make_node("c", "crate", &[], true));
        insert_node(&mut graph, make_node("d", "crate", &[], true));
        add_edge(&mut graph, "a", "b", EdgeKind::DirectCall);
        add_edge(&mut graph, "b", "c", EdgeKind::DirectCall);
        add_edge(&mut graph, "c", "d", EdgeKind::DirectCall);
        let summary = graph.summarize();
        assert_eq!(summary.max_depth, 4);
        assert_eq!(summary.deepest_chain_starts, vec!["a"]);
    }

    #[test]
    fn summarize_empty_graph() {
        let graph = TraversalGraph::empty();
        let summary = graph.summarize();
        assert_eq!(summary.total_nodes, 0);
        assert_eq!(summary.total_edges, 0);
        assert!(summary.entry_points.is_empty());
        assert!(summary.leaves.is_empty());
        assert!(summary.hotspots.is_empty());
        assert!(summary.deepest_chain_starts.is_empty());
    }

    #[test]
    fn find_dead_code_excludes_entries() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("main", "crate", &[], true));
        insert_node(&mut graph, make_node("test_foo", "crate", &[], true));
        insert_node(&mut graph, make_node("outer::main", "crate", &[], true));
        let mut trait_node = make_node("trait_method", "crate", &[], true);
        trait_node.is_trait_method = true;
        insert_node(&mut graph, trait_node);
        insert_node(&mut graph, make_node("dead", "crate", &[], true));
        let dead = graph.find_dead_code();
        assert_eq!(dead, vec!["dead"]);
    }

    #[test]
    fn find_cycles_detects_cycle() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("a", "crate", &[], true));
        insert_node(&mut graph, make_node("b", "crate", &[], true));
        insert_node(&mut graph, make_node("c", "crate", &[], true));
        add_edge(&mut graph, "a", "b", EdgeKind::DirectCall);
        add_edge(&mut graph, "b", "c", EdgeKind::DirectCall);
        add_edge(&mut graph, "c", "a", EdgeKind::DirectCall);
        let cycles = graph.find_cycles(10);
        assert_eq!(cycles.len(), 1);
        assert_eq!(cycles[0].len(), 4);
    }

    #[test]
    fn find_cycles_no_cycle() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("a", "crate", &[], true));
        insert_node(&mut graph, make_node("b", "crate", &[], true));
        add_edge(&mut graph, "a", "b", EdgeKind::DirectCall);
        let cycles = graph.find_cycles(10);
        assert!(cycles.is_empty());
    }

    #[test]
    fn explore_modules_groups_by_crate_and_module() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("a1", "crate_a", &["mod1"], true));
        insert_node(&mut graph, make_node("a2", "crate_a", &["mod1"], true));
        insert_node(&mut graph, make_node("b1", "crate_b", &["mod2"], true));
        insert_node(&mut graph, make_node("root", "crate_a", &[], true));
        let modules = graph.explore_modules();
        assert_eq!(modules.len(), 3);
        assert_eq!(modules.get("crate_a::mod1").unwrap().len(), 2);
        assert_eq!(modules.get("crate_b::mod2").unwrap().len(), 1);
        assert_eq!(modules.get("crate_a").unwrap().len(), 1);
    }

    #[test]
    fn find_bottlenecks_by_in_degree() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("hub", "crate", &[], true));
        insert_node(&mut graph, make_node("a", "crate", &[], true));
        insert_node(&mut graph, make_node("b", "crate", &[], true));
        insert_node(&mut graph, make_node("c", "crate", &[], true));
        add_edge(&mut graph, "a", "hub", EdgeKind::DirectCall);
        add_edge(&mut graph, "b", "hub", EdgeKind::DirectCall);
        add_edge(&mut graph, "c", "hub", EdgeKind::DirectCall);
        let bottlenecks = graph.find_bottlenecks(2);
        assert_eq!(bottlenecks, vec![("hub".to_string(), 3)]);
    }

    #[test]
    fn edge_label_for_kind_variants() {
        assert_eq!(super::edge_label_for_kind(Some(&EdgeKind::DirectCall), true), "");
        assert_eq!(
            super::edge_label_for_kind(Some(&EdgeKind::StaticTraitCall), true),
            "impl"
        );
        assert_eq!(
            super::edge_label_for_kind(Some(&EdgeKind::TraitDefCall), true),
            "trait"
        );
        assert_eq!(
            super::edge_label_for_kind(Some(&EdgeKind::DynamicDispatch), true),
            "dyn"
        );
        assert_eq!(super::edge_label_for_kind(None, true), "");
    }

    #[test]
    fn print_tree_outputs_edge_annotations() {
        let mut graph = TraversalGraph::empty();
        insert_node(&mut graph, make_node("root", "crate", &[], true));
        insert_node(&mut graph, make_node("child1", "crate", &[], true));
        insert_node(&mut graph, make_node("child2", "crate", &[], true));
        add_edge(&mut graph, "root", "child1", EdgeKind::StaticTraitCall);
        add_edge(&mut graph, "root", "child2", EdgeKind::DynamicDispatch);
        let trees = graph.traverse(&[NodeId("root".to_string())], 10, true);

        // Verify edge kinds are propagated to the tree nodes.
        let root = &trees[0];
        assert_eq!(
            root.edge_kinds.get("child1"),
            Some(&EdgeKind::StaticTraitCall)
        );
        assert_eq!(
            root.edge_kinds.get("child2"),
            Some(&EdgeKind::DynamicDispatch)
        );

        // Calling print_tree should not panic for trees with varied edge kinds.
        print_tree(&trees, true);
    }
}
