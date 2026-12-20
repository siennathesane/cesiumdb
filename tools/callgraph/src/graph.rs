// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
use std::collections::HashMap;

use petgraph::graph::{Graph, NodeIndex};
use serde::{Deserialize, Serialize};

/// Stable identifier for a node, used for deduplication across traversal.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NodeId(pub String);

impl NodeId {
    pub fn new(
        _crate_name: &str,
        qualified_path: &str,
        file_path: Option<&str>,
        line: Option<u32>,
    ) -> Self {
        let loc = match (file_path, line) {
            (Some(f), Some(l)) => format!("@{}:{}", f, l),
            (Some(f), None) => format!("@{}", f),
            _ => String::new(),
        };
        NodeId(format!("{}{}", qualified_path, loc))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Node {
    pub id: NodeId,
    pub name: String,
    pub qualified_path: String,
    pub crate_name: String,
    #[serde(rename = "module")]
    pub module_path: Vec<String>,
    #[serde(rename = "file")]
    pub file_path: Option<String>,
    pub line: Option<u32>,
    pub col: Option<u32>,
    #[serde(default)]
    pub end_line: Option<u32>,
    #[serde(default)]
    pub end_col: Option<u32>,
    #[serde(default)]
    pub visibility: Option<String>,
    #[serde(default)]
    pub signature: Option<String>,
    #[serde(default)]
    pub signature_hash: Option<String>,
    #[serde(default)]
    pub param_count: Option<usize>,
    #[serde(default)]
    pub return_type: Option<String>,
    pub is_workspace: bool,
    pub is_trait_method: bool,
    #[serde(default)]
    pub is_trait_impl: bool,
    #[serde(default)]
    pub is_async: bool,
    #[serde(default)]
    pub is_unsafe: bool,
    #[serde(default)]
    pub is_extern: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeKind {
    DirectCall,
    StaticTraitCall,
    TraitDefCall,
    DynamicDispatch,
}

impl EdgeKind {
    /// Human-readable dispatch label matching the plan.md edge schema.
    pub fn dispatch_label(&self) -> &'static str {
        match self {
            EdgeKind::DirectCall => "direct",
            EdgeKind::TraitDefCall => "trait_def",
            EdgeKind::StaticTraitCall => "static_trait",
            EdgeKind::DynamicDispatch => "trait_dyn",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Edge {
    pub kind: EdgeKind,
    pub call_site_file: Option<String>,
    pub call_site_line: Option<u32>,
    #[serde(default)]
    pub call_site_col: Option<u32>,
    #[serde(default)]
    pub dispatch: String,
    #[serde(default)]
    pub is_recursive: bool,
}

pub struct CallGraph {
    pub graph: Graph<Node, Edge>,
    pub node_index_by_id: HashMap<NodeId, NodeIndex>,
}

impl CallGraph {
    pub fn new() -> Self {
        Self {
            graph: Graph::new(),
            node_index_by_id: HashMap::new(),
        }
    }

    /// Get or insert a node. Returns the NodeIndex.
    pub fn get_or_insert_node(&mut self, node: Node) -> NodeIndex {
        if let Some(&idx) = self.node_index_by_id.get(&node.id) {
            idx
        } else {
            let id = node.id.clone();
            let idx = self.graph.add_node(node);
            self.node_index_by_id.insert(id, idx);
            idx
        }
    }

    pub fn add_edge(&mut self, from: NodeIndex, to: NodeIndex, edge: Edge) {
        self.graph.add_edge(from, to, edge);
    }

    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    pub fn edge_count(&self) -> usize {
        self.graph.edge_count()
    }
}

impl Default for CallGraph {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id_path: &str, name: &str, crate_name: &str) -> Node {
        Node {
            id: NodeId::new(crate_name, id_path, None, None),
            name: name.into(),
            qualified_path: id_path.into(),
            crate_name: crate_name.into(),
            module_path: vec![],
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
            is_workspace: true,
            is_trait_method: false,
            is_trait_impl: false,
            is_async: false,
            is_unsafe: false,
            is_extern: false,
        }
    }

    #[test]
    fn node_id_new_with_file_and_line() {
        let id = NodeId::new("crate", "path::to::fn", Some("src/lib.rs"), Some(42));
        assert_eq!(id.0, "path::to::fn@src/lib.rs:42");
    }

    #[test]
    fn node_id_new_with_file_only() {
        let id = NodeId::new("crate", "path::to::fn", Some("src/lib.rs"), None);
        assert_eq!(id.0, "path::to::fn@src/lib.rs");
    }

    #[test]
    fn node_id_new_with_neither() {
        let id = NodeId::new("crate", "path::to::fn", None, None);
        assert_eq!(id.0, "path::to::fn");
    }

    #[test]
    fn edge_kind_dispatch_label() {
        assert_eq!(EdgeKind::DirectCall.dispatch_label(), "direct");
        assert_eq!(EdgeKind::StaticTraitCall.dispatch_label(), "static_trait");
        assert_eq!(EdgeKind::TraitDefCall.dispatch_label(), "trait_def");
        assert_eq!(EdgeKind::DynamicDispatch.dispatch_label(), "trait_dyn");
    }

    #[test]
    fn call_graph_new_and_default_are_empty() {
        let g = CallGraph::new();
        assert_eq!(g.node_count(), 0);
        assert_eq!(g.edge_count(), 0);
        assert!(g.node_index_by_id.is_empty());

        let g = CallGraph::default();
        assert_eq!(g.node_count(), 0);
        assert_eq!(g.edge_count(), 0);
    }

    #[test]
    fn get_or_insert_node_deduplicates_by_id() {
        let mut g = CallGraph::new();
        let first = node("path::func", "func", "crate");
        let mut second = first.clone();
        second.name = "renamed".into();
        let idx_a = g.get_or_insert_node(first);
        let idx_b = g.get_or_insert_node(second);
        assert_eq!(idx_a, idx_b);
        assert_eq!(g.node_count(), 1);
    }

    #[test]
    fn get_or_insert_node_inserts_distinct_ids() {
        let mut g = CallGraph::new();
        let a = node("path::a", "a", "crate");
        let b = node("path::b", "b", "crate");
        let idx_a = g.get_or_insert_node(a);
        let idx_b = g.get_or_insert_node(b);
        assert_ne!(idx_a, idx_b);
        assert_eq!(g.node_count(), 2);
    }

    #[test]
    fn add_edge_tracks_edge_count() {
        let mut g = CallGraph::new();
        let a = node("path::a", "a", "crate");
        let b = node("path::b", "b", "crate");
        let idx_a = g.get_or_insert_node(a);
        let idx_b = g.get_or_insert_node(b);
        g.add_edge(
            idx_a,
            idx_b,
            Edge {
                kind: EdgeKind::DirectCall,
                call_site_file: None,
                call_site_line: None,
                call_site_col: None,
                dispatch: "direct".into(),
                is_recursive: false,
            },
        );
        assert_eq!(g.edge_count(), 1);
    }
}
