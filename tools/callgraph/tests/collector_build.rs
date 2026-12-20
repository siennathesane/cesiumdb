// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
//! End-to-end test that runs the real rust-analyzer pipeline against
//! `examples/tokio-app`, exercising `project::load_project` and
//! `collector::build` — the code unit coverage excludes. Slow (full
//! rust-analyzer workspace load), so it is ignored by default. Run with:
//!
//!     cargo test --test collector_build -- --ignored

#![cfg(not(coverage))]

use std::{
    collections::HashSet,
    path::PathBuf,
};

use sunbeam_callgraph::{
    collector,
    graph::CallGraph,
    project::load_project,
};

#[test]
#[ignore = "slow: loads a full rust-analyzer workspace"]
fn builds_callgraph_for_tokio_app_example() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/tokio-app/Cargo.toml");
    let project = load_project(&manifest)
        .expect("load_project should not error")
        .expect("examples/tokio-app is a Rust workspace");

    let mut graph = CallGraph::new();
    collector::build(&project, &mut graph).expect("collector::build should succeed");

    assert!(graph.node_count() > 0, "expected nodes in the callgraph");
    assert!(graph.edge_count() > 0, "expected edges in the callgraph");

    // The example's workspace functions are discovered by name.
    let workspace_nodes: Vec<_> = graph
        .graph
        .node_weights()
        .filter(|n| n.is_workspace)
        .collect();
    let names: HashSet<_> = workspace_nodes.iter().map(|n| n.name.as_str()).collect();
    for expected in [
        "main",
        "init_server",
        "handle_request",
        "validate",
        "process",
    ] {
        assert!(
            names.contains(expected),
            "missing workspace function `{expected}`; found: {names:?}"
        );
    }

    // Named workspace functions carry source positions (the safe_line_col
    // conversion path).
    for name in ["init_server", "handle_request"] {
        let node = workspace_nodes.iter().find(|n| n.name == name).unwrap();
        assert!(node.line.is_some(), "{name} should have a line number");
        assert!(
            node.file_path
                .as_deref()
                .unwrap_or("")
                .contains("tokio-app"),
            "{name} should be located in the example crate: {:?}",
            node.file_path
        );
    }

    // Attribute population: init_server/handle_request are async fns.
    let init = workspace_nodes
        .iter()
        .find(|n| n.name == "init_server")
        .unwrap();
    assert!(init.is_async, "init_server should be flagged async");
    assert!(
        init.signature_hash.is_some(),
        "init_server should have a signature hash"
    );

    // Trait dispatch: `cfg.validate()` / `req.process()` call through the
    // Validate/Process traits, so the impl methods must appear as nodes.
    let validate_node = workspace_nodes
        .iter()
        .find(|n| n.name == "validate")
        .expect("trait impl method `validate` should be a node");
    assert!(
        validate_node
            .file_path
            .as_deref()
            .unwrap_or("")
            .contains("handlers.rs"),
        "`validate` should be located in handlers.rs: {:?}",
        validate_node.file_path
    );
}
