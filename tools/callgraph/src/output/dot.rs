// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::Result;
use petgraph::graph::NodeIndex;
use petgraph::visit::EdgeRef;

use crate::graph::{CallGraph, EdgeKind};

pub fn write(graph: &CallGraph, path: &Path) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);

    writeln!(file, "digraph callgraph {{")?;
    writeln!(file, "    rankdir=TB;")?;
    writeln!(file, "    node [shape=box, fontname=\"Helvetica\"];")?;

    // Group nodes by crate
    let mut crates: BTreeMap<String, Vec<NodeIndex>> = BTreeMap::new();
    for node_idx in graph.graph.node_indices() {
        let node = &graph.graph[node_idx];
        crates
            .entry(node.crate_name.clone())
            .or_default()
            .push(node_idx);
    }

    for (crate_name, nodes) in crates {
        let cluster_id = sanitize_id(&crate_name);
        writeln!(
            file,
            "    subgraph cluster_{} {{",
            cluster_id
        )?;
        writeln!(file, "        label=\"{}\";", escape_label(&crate_name))?;
        writeln!(file, "        style=rounded;")?;
        writeln!(file, "        color=gray;")?;

        for idx in nodes {
            let node = &graph.graph[idx];
            let node_id = format!("node_{}", idx.index());
            // Disambiguate bare names (no container prefix) with line numbers.
            let label = if node.qualified_path.contains("::") {
                escape_label(&node.name)
            } else if let Some(line) = node.line {
                escape_label(&format!("{} (L{})", node.name, line + 1))
            } else {
                escape_label(&node.name)
            };
            let tooltip = escape_label(&node_tooltip(node));
            let color = if node.is_workspace {
                ""
            } else {
                ", color=lightblue, style=filled"
            };
            writeln!(
                file,
                "        {} [label=\"{}\", tooltip=\"{}\"{}];",
                node_id, label, tooltip, color
            )?;
        }

        writeln!(file, "    }}")?;
    }

    // Edges
    for edge_ref in graph.graph.edge_references() {
        let source = format!("node_{}", edge_ref.source().index());
        let target = format!("node_{}", edge_ref.target().index());
        let edge = edge_ref.weight();

        let (style, color) = match edge.kind {
            EdgeKind::DirectCall => ("", "black"),
            EdgeKind::TraitDefCall => ("style=dashed", "blue"),
            EdgeKind::StaticTraitCall => ("style=dashed", "green"),
            EdgeKind::DynamicDispatch => ("style=dotted", "red"),
        };

        if style.is_empty() {
            writeln!(file, "    {} -> {} [color={}];", source, target, color)?;
        } else {
            writeln!(
                file,
                "    {} -> {} [{}, color={}];",
                source, target, style, color
            )?;
        }
    }

    writeln!(file, "}}")?;

    Ok(())
}

fn node_tooltip(node: &crate::graph::Node) -> String {
    let mut lines = vec![node.qualified_path.clone()];
    if let Some(ref vis) = node.visibility {
        lines.push(format!("visibility: {}", vis));
    }
    if let Some(ref sig) = node.signature {
        lines.push(format!("signature: {}", sig));
    }
    if let Some(ref ret) = node.return_type {
        lines.push(format!("return_type: {}", ret));
    }
    if let Some(n) = node.param_count {
        lines.push(format!("params: {}", n));
    }
    if node.is_async {
        lines.push("async".to_string());
    }
    if node.is_unsafe {
        lines.push("unsafe".to_string());
    }
    if node.is_extern {
        lines.push("extern".to_string());
    }
    if node.is_trait_method {
        lines.push("trait method".to_string());
    }
    if node.is_trait_impl {
        lines.push("trait impl".to_string());
    }
    lines.join("\\n")
}

fn sanitize_id(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

fn escape_label(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{CallGraph, Edge, EdgeKind, Node, NodeId};
    use std::fs;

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
        let func_a = g.get_or_insert_node(make_node(
            "crate_a::mod1::func_a",
            "func_a",
            "crate_a",
            "src/a.rs",
            10,
            true,
        ));
        let helper = g.get_or_insert_node(make_node(
            "crate_a::mod1::helper",
            "helper",
            "crate_a",
            "src/a.rs",
            4,
            false,
        ));
        let bare = g.get_or_insert_node(make_node(
            "bare",
            "bare",
            "crate_b",
            "src/b.rs",
            2,
            true,
        ));
        let trait_fn = g.get_or_insert_node(make_node(
            "crate_b::Trait::trait_fn",
            "trait_fn",
            "crate_b",
            "src/b.rs",
            7,
            true,
        ));

        g.add_edge(func_a, helper, make_edge(EdgeKind::DirectCall));
        g.add_edge(helper, bare, make_edge(EdgeKind::StaticTraitCall));
        g.add_edge(bare, trait_fn, make_edge(EdgeKind::TraitDefCall));
        g.add_edge(trait_fn, func_a, make_edge(EdgeKind::DynamicDispatch));
        g
    }

    #[test]
    fn write_generates_expected_dot() {
        let graph = sample_graph();
        let path = std::env::temp_dir().join("sunbeam-callgraph-dot-test.dot");
        write(&graph, &path).unwrap();
        let dot = fs::read_to_string(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert!(dot.starts_with("digraph callgraph {"));
        assert!(dot.contains("subgraph cluster_crate_a {"));
        assert!(dot.contains("subgraph cluster_crate_b {"));
        assert!(dot.contains("label=\"crate_a\";"));
        assert!(dot.contains("label=\"crate_b\";"));

        // Workspace node has no filled color.
        assert!(dot.contains(
            r#"node_0 [label="func_a", tooltip="crate_a::mod1::func_a\\nvisibility: pub\\nsignature: fn func_a()\\nreturn_type: ()\\nparams: 0"#
        ));

        // Non-workspace node is filled.
        assert!(dot.contains(r#"node_1 [label="helper", tooltip="crate_a::mod1::helper"#));
        assert!(dot.contains("color=lightblue, style=filled"));

        // Bare qualified path gets a line-number label.
        assert!(dot.contains(r#"node_2 [label="bare (L3)""#));

        // Every EdgeKind is rendered with the expected style and color.
        assert!(dot.contains("node_0 -> node_1 [color=black];"));
        assert!(dot.contains("node_1 -> node_2 [style=dashed, color=green];"));
        assert!(dot.contains("node_2 -> node_3 [style=dashed, color=blue];"));
        assert!(dot.contains("node_3 -> node_0 [style=dotted, color=red];"));

        assert!(dot.ends_with("}\n"));
    }
}
