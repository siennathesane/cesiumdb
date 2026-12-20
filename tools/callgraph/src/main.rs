// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
#![deny(dead_code)]
#![deny(unused)]
#![deny(unused_mut)]
#![deny(clippy::missing_safety_doc)]
#![deny(clippy::undocumented_unsafe_blocks)]
#![cfg_attr(not(test), deny(clippy::expect_used))]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
// for @siennathesane's sanity and to make it clear the scope of error handling. and because it's
// super fucking subtle and i'll miss it in code reviews sorry not sorry
#![deny(clippy::question_mark_used)]
// just keeps syntax consistent
#![deny(clippy::needless_borrow)]

use std::{
    env,
    path::PathBuf,
};

use anyhow::Result;
use clap::{
    Parser,
    Subcommand,
};
use sunbeam_callgraph::{
    collector,
    graph,
    output,
    project,
    traverse,
};

use crate::graph::CallGraph;

#[derive(Parser, Debug)]
#[command(name = "sunbeam-callgraph")]
#[command(bin_name = "cargo sunbeam-callgraph")]
#[command(about = "Generate and traverse callgraphs for Rust workspaces")]
#[command(args_conflicts_with_subcommands = true)]
#[command(version)]
struct Cli {
    #[command(flatten)]
    generate: GenerateArgs,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Traverse a pre-generated callgraph JSON file
    Traverse(TraverseArgs),
    /// Start the MCP server (stdio transport)
    Mcp,
}

#[derive(Parser, Debug)]
struct GenerateArgs {
    /// Path to Cargo.toml (auto-detected if omitted)
    #[arg(long)]
    manifest_path: Option<PathBuf>,

    /// Output JSON file
    #[arg(long)]
    json: Option<PathBuf>,

    /// Output Graphviz DOT file
    #[arg(long)]
    dot: Option<PathBuf>,
}

#[derive(Parser, Debug)]
struct TraverseArgs {
    /// Path to the JSON callgraph file
    #[arg(long, short)]
    graph: PathBuf,

    /// Starting node(s), by name or qualified path
    #[arg(long, short = 'i')]
    input: Vec<String>,

    /// Maximum traversal depth
    #[arg(long, short = 'n', default_value = "10")]
    depth: usize,

    /// Traverse outgoing edges (callees); omit for incoming (callers)
    #[arg(long, short = 'o')]
    outgoing: bool,
}

fn find_manifest() -> Option<PathBuf> {
    let mut dir = match env::current_dir() {
        | Ok(d) => d,
        | Err(_) => return None,
    };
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

fn run_generate(args: GenerateArgs) -> Result<()> {
    let manifest_path = match args.manifest_path {
        | Some(p) => Some(p),
        | None => find_manifest(),
    };

    let project = match manifest_path {
        | Some(ref path) => match project::load_project(path) {
            | Ok(Some(p)) => {
                eprintln!("Loading workspace: {}", path.display());
                Some(p)
            },
            | Ok(None) => {
                eprintln!(
                    "Warning: {} does not look like a Rust workspace; generating empty callgraph.",
                    path.display()
                );
                None
            },
            | Err(e) => return Err(e),
        },
        | None => {
            eprintln!(
                "Warning: Could not find Cargo.toml in current directory or any parent directory; generating empty callgraph."
            );
            None
        },
    };

    let mut graph = CallGraph::new();
    if let Some(ref project) = project {
        eprintln!("Loaded {} workspace crates", project.workspace_crates.len());
        if let Err(e) = collector::build(project, &mut graph) {
            return Err(e);
        }
    }

    eprintln!(
        "Callgraph complete: {} nodes, {} edges",
        graph.node_count(),
        graph.edge_count()
    );

    if let Some(path) = args.json {
        if let Err(e) = output::json::write(&graph, &path) {
            return Err(e);
        }
        eprintln!("Wrote JSON: {}", path.display());
    }

    if let Some(path) = args.dot {
        if let Err(e) = output::dot::write(&graph, &path) {
            return Err(e);
        }
        eprintln!("Wrote DOT: {}", path.display());
    }

    Ok(())
}

fn run_traverse(args: TraverseArgs) -> Result<()> {
    let graph = match traverse::TraversalGraph::load(&args.graph) {
        | Ok(g) => g,
        | Err(e) => return Err(e),
    };

    let mut start_nodes = Vec::new();
    for pattern in &args.input {
        let matches = graph.find_nodes(pattern);
        if matches.is_empty() {
            eprintln!("Warning: no node matched pattern: {}", pattern);
        } else {
            for m in matches {
                start_nodes.push(m.id.clone());
            }
        }
    }

    if start_nodes.is_empty() {
        anyhow::bail!("No starting nodes found. Use -i to specify input node(s).");
    }

    let mut seen = std::collections::HashSet::new();
    start_nodes.retain(|id| seen.insert(id.clone()));

    let trees = graph.traverse(&start_nodes, args.depth, args.outgoing);
    traverse::print_tree(&trees, args.outgoing);

    Ok(())
}

async fn run_mcp() -> Result<()> {
    use rmcp::{
        ServiceExt,
        transport::stdio,
    };

    std::panic::set_hook(Box::new(|info| {
        eprintln!("sunbeam-callgraph MCP server panicked: {}", info);
    }));

    let server = sunbeam_callgraph::mcp::server::CallgraphMcpServer::new();
    let service = match server.serve(stdio()).await {
        | Ok(s) => s,
        | Err(e) => return Err(e.into()),
    };

    match service.waiting().await {
        | Ok(_reason) => Ok(()),
        | Err(e) => {
            // The client closing the stdio connection is a normal shutdown
            // path; don't return an error that makes the host report a crash.
            eprintln!("sunbeam-callgraph MCP server transport closed: {}", e);
            Ok(())
        },
    }
}

fn strip_cargo_subcommand(mut args: Vec<String>) -> Vec<String> {
    match args.get(1) {
        | Some(a) if a == "callgraph" => {
            args.remove(1);
        },
        | _ => {},
    }
    args
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = strip_cargo_subcommand(env::args().collect());
    let cli = Cli::parse_from(args);

    match cli.command {
        | Some(Commands::Traverse(t)) => run_traverse(t),
        | Some(Commands::Mcp) => match run_mcp().await {
            | Ok(()) => Ok(()),
            | Err(e) => Err(e),
        },
        | None => run_generate(cli.generate),
    }
}
