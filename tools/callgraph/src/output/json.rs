// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
use std::{
    collections::HashMap,
    fs::File,
    io::BufWriter,
    path::Path,
};

use anyhow::Result;
use petgraph::visit::EdgeRef;
use serde::Serialize;

use crate::graph::CallGraph;

#[derive(Serialize)]
struct JsonOutput {
    nodes: Vec<JsonNode>,
    edges: Vec<JsonEdge>,
}

#[derive(Serialize)]
struct JsonNode {
    id: String,
    name: String,
    qualified_path: String,
    crate_name: String,
    module: Vec<String>,
    file: Option<String>,
    line: Option<u32>,
    col: Option<u32>,
    end_line: Option<u32>,
    end_col: Option<u32>,
    visibility: Option<String>,
    signature: Option<String>,
    signature_hash: Option<String>,
    param_count: Option<usize>,
    return_type: Option<String>,
    is_workspace: bool,
    is_trait_method: bool,
    is_trait_impl: bool,
    is_async: bool,
    is_unsafe: bool,
    is_extern: bool,
}

#[derive(Serialize)]
struct JsonEdge {
    source: String,
    target: String,
    kind: String,
    call_site_file: Option<String>,
    call_site_line: Option<u32>,
    call_site_col: Option<u32>,
    dispatch: String,
    is_recursive: bool,
}

fn build_json(graph: &CallGraph) -> JsonOutput {
    let mut nodes = Vec::new();
    let mut node_id_map: HashMap<_, String> = HashMap::new();

    for node_idx in graph.graph.node_indices() {
        let node = &graph.graph[node_idx];
        let id = node.id.0.clone();
        node_id_map.insert(node_idx, id.clone());

        nodes.push(JsonNode {
            id,
            name: node.name.clone(),
            qualified_path: node.qualified_path.clone(),
            crate_name: node.crate_name.clone(),
            module: node.module_path.clone(),
            file: node.file_path.clone(),
            line: node.line,
            col: node.col,
            end_line: node.end_line,
            end_col: node.end_col,
            visibility: node.visibility.clone(),
            signature: node.signature.clone(),
            signature_hash: node.signature_hash.clone(),
            param_count: node.param_count,
            return_type: node.return_type.clone(),
            is_workspace: node.is_workspace,
            is_trait_method: node.is_trait_method,
            is_trait_impl: node.is_trait_impl,
            is_async: node.is_async,
            is_unsafe: node.is_unsafe,
            is_extern: node.is_extern,
        });
    }

    let mut edges = Vec::new();
    for edge_ref in graph.graph.edge_references() {
        let source = node_id_map
            .get(&edge_ref.source())
            .cloned()
            .unwrap_or_default();
        let target = node_id_map
            .get(&edge_ref.target())
            .cloned()
            .unwrap_or_default();
        let edge = edge_ref.weight();

        edges.push(JsonEdge {
            source,
            target,
            kind: format!("{:?}", edge.kind),
            call_site_file: edge.call_site_file.clone(),
            call_site_line: edge.call_site_line,
            call_site_col: edge.call_site_col,
            dispatch: edge.dispatch.clone(),
            is_recursive: edge.is_recursive,
        });
    }

    JsonOutput { nodes, edges }
}

pub fn write(graph: &CallGraph, path: &Path) -> Result<()> {
    let output = build_json(graph);
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    serde_json::to_writer_pretty(writer, &output)?;
    Ok(())
}

pub fn write_to_string(graph: &CallGraph) -> Result<String> {
    let output = build_json(graph);
    Ok(serde_json::to_string_pretty(&output)?)
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;
    use crate::graph::{
        CallGraph,
        Edge,
        EdgeKind,
        Node,
        NodeId,
    };

    fn make_node(
        id_path: &str,
        name: &str,
        crate_name: &str,
        file: &str,
        line: u32,
        is_workspace: bool,
    ) -> Node {
        Node {
            id: NodeId::new(crate_name, id_path, Some(file), Some(line)),
            name: name.into(),
            qualified_path: id_path.into(),
            crate_name: crate_name.into(),
            module_path: vec!["module".into()],
            file_path: Some(file.into()),
            line: Some(line),
            col: Some(0),
            end_line: Some(line + 5),
            end_col: Some(1),
            visibility: Some("pub".into()),
            signature: Some(format!("fn {}()", name)),
            signature_hash: None,
            param_count: Some(0),
            return_type: Some("()".into()),
            is_workspace,
            is_trait_method: false,
            is_trait_impl: false,
            is_async: false,
            is_unsafe: false,
            is_extern: false,
        }
    }

    fn make_edge(kind: EdgeKind) -> Edge {
        Edge {
            kind,
            call_site_file: Some("src/a.rs".into()),
            call_site_line: Some(10),
            call_site_col: Some(0),
            dispatch: kind.dispatch_label().into(),
            is_recursive: false,
        }
    }

    fn sample_graph() -> CallGraph {
        let mut g = CallGraph::new();
        let a = g.get_or_insert_node(make_node(
            "crate_a::mod1::func_a",
            "func_a",
            "crate_a",
            "src/a.rs",
            10,
            true,
        ));
        let b = g.get_or_insert_node(make_node(
            "crate_a::mod1::func_b",
            "func_b",
            "crate_a",
            "src/a.rs",
            20,
            true,
        ));
        let c = g.get_or_insert_node(make_node(
            "crate_b::Trait::trait_fn",
            "trait_fn",
            "crate_b",
            "src/b.rs",
            5,
            false,
        ));

        g.add_edge(a, b, make_edge(EdgeKind::DirectCall));
        g.add_edge(b, c, make_edge(EdgeKind::StaticTraitCall));
        g.add_edge(c, a, make_edge(EdgeKind::TraitDefCall));
        g.add_edge(a, c, make_edge(EdgeKind::DynamicDispatch));
        g
    }

    #[test]
    fn write_to_string_outputs_expected_json() {
        let graph = sample_graph();
        let json_str = write_to_string(&graph).unwrap();
        let v: Value = serde_json::from_str(&json_str).unwrap();

        let nodes = v["nodes"].as_array().unwrap();
        assert_eq!(nodes.len(), 3);

        assert_eq!(
            nodes[0]["id"].as_str().unwrap(),
            "crate_a::mod1::func_a@src/a.rs:10"
        );
        assert_eq!(nodes[0]["name"].as_str().unwrap(), "func_a");
        assert_eq!(nodes[0]["crate_name"].as_str().unwrap(), "crate_a");
        assert_eq!(nodes[0]["file"].as_str().unwrap(), "src/a.rs");
        assert_eq!(nodes[0]["line"].as_u64().unwrap(), 10);
        assert!(nodes[0]["is_workspace"].as_bool().unwrap());

        assert_eq!(
            nodes[2]["id"].as_str().unwrap(),
            "crate_b::Trait::trait_fn@src/b.rs:5"
        );
        assert!(!nodes[2]["is_workspace"].as_bool().unwrap());

        let edges = v["edges"].as_array().unwrap();
        assert_eq!(edges.len(), 4);

        assert_eq!(
            edges[0]["source"].as_str().unwrap(),
            "crate_a::mod1::func_a@src/a.rs:10"
        );
        assert_eq!(
            edges[0]["target"].as_str().unwrap(),
            "crate_a::mod1::func_b@src/a.rs:20"
        );
        assert_eq!(edges[0]["kind"].as_str().unwrap(), "DirectCall");
        assert_eq!(edges[0]["dispatch"].as_str().unwrap(), "direct");

        assert_eq!(edges[1]["kind"].as_str().unwrap(), "StaticTraitCall");
        assert_eq!(edges[1]["dispatch"].as_str().unwrap(), "static_trait");

        assert_eq!(edges[2]["kind"].as_str().unwrap(), "TraitDefCall");
        assert_eq!(edges[2]["dispatch"].as_str().unwrap(), "trait_def");

        assert_eq!(edges[3]["kind"].as_str().unwrap(), "DynamicDispatch");
        assert_eq!(edges[3]["dispatch"].as_str().unwrap(), "trait_dyn");
    }

    #[test]
    fn write_outputs_json_file() {
        let graph = sample_graph();
        let path = std::env::temp_dir().join("sunbeam-callgraph-json-test.json");
        write(&graph, &path).unwrap();
        let contents = std::fs::read_to_string(&path).unwrap();
        let v: Value = serde_json::from_str(&contents).unwrap();
        assert_eq!(v["nodes"].as_array().unwrap().len(), 3);
        assert_eq!(v["edges"].as_array().unwrap().len(), 4);
        let _ = std::fs::remove_file(&path);
    }
}
