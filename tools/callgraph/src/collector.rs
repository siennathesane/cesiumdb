// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
use std::collections::{
    HashSet,
    VecDeque,
};

use ra_ap_base_db::Crate;
use ra_ap_hir::{
    AsAssocItem,
    HasSource,
    ModuleDef,
    attach_db,
};
use ra_ap_ide::{
    CallHierarchyConfig,
    FilePosition,
    NavigationTarget,
    TryToNav,
};
use ra_ap_ide_db::{
    RootDatabase,
    ra_fixture::RaFixtureConfig,
};
use ra_ap_syntax::ast::{
    AstNode,
    HasGenericParams,
    HasVisibility,
};

use crate::{
    graph::{
        CallGraph,
        Edge,
        EdgeKind,
        Node,
        NodeId,
    },
    project::LoadedProject,
    resolve::resolve_trait_impls,
};

pub fn build(project: &LoadedProject, graph: &mut CallGraph) -> anyhow::Result<()> {
    attach_db(&project.db, || build_inner(project, graph))
}

fn build_inner(project: &LoadedProject, graph: &mut CallGraph) -> anyhow::Result<()> {
    let db = &project.db;
    let analysis = &project.analysis;

    let mut work_queue: VecDeque<(petgraph::graph::NodeIndex, NavigationTarget)> = VecDeque::new();
    let mut visited: HashSet<NodeId> = HashSet::new();

    // Seed the queue with all functions in workspace crates.
    for krate in ra_ap_hir::Crate::all(db) {
        if !project.workspace_crates.contains(&krate.base()) {
            continue;
        }
        let modules = krate.modules(db);
        for module in modules {
            let decls = module.declarations(db);
            for decl in decls {
                if let ModuleDef::Function(func) = decl {
                    if let Some(nav) = nav_target_for_function(db, func) {
                        let module_path = module_path_for_function(db, func);
                        let is_trait = func
                            .as_assoc_item(db)
                            .and_then(|a| a.container_trait(db))
                            .is_some();
                        let is_trait_impl = func
                            .as_assoc_item(db)
                            .and_then(|a| a.implemented_trait(db))
                            .is_some();
                        let mut node = nav_target_to_node(db, analysis, &project.vfs, &nav, true);
                        node.module_path = module_path;
                        node.is_trait_method = is_trait;
                        node.is_trait_impl = is_trait_impl;
                        populate_node_attributes(&mut node, db, analysis, func, &nav);
                        let id = node.id.clone();
                        let idx = graph.get_or_insert_node(node);
                        if visited.insert(id) {
                            work_queue.push_back((idx, nav));
                        }
                    }
                }
            }
        }
    }

    eprintln!(
        "Discovered {} workspace functions to analyze",
        work_queue.len()
    );

    let config = CallHierarchyConfig {
        exclude_tests: false,
        ra_fixture: RaFixtureConfig::default(),
    };

    let goto_impl_config = ra_ap_ide::GotoImplementationConfig {
        filter_adjacent_derive_implementations: true,
    };

    while let Some((caller_idx, caller_nav)) = work_queue.pop_front() {
        let position = FilePosition {
            file_id: caller_nav.file_id,
            offset: caller_nav.focus_or_full_range().start(),
        };

        let outgoing = match analysis.outgoing_calls(&config, position) {
            | Ok(Some(calls)) => calls,
            | Ok(None) => continue,
            | Err(_) => continue, // Canceled
        };

        for call_item in outgoing {
            let callee_nav = call_item.target;
            let is_workspace =
                is_workspace_target(analysis, &callee_nav, &project.workspace_crates);

            // Trait resolution: check if callee is a trait method and find
            // concrete impls. Only resolve for workspace callees to avoid
            // exploding the graph with std trait impls.
            let impls = if is_workspace {
                resolve_trait_impls(analysis, &goto_impl_config, &callee_nav)
            } else {
                Vec::new()
            };

            // Determine whether callee_nav is a trait def or an impl method.
            // goto_implementation on a trait def returns all impls (excluding
            // the def itself). goto_implementation on an impl method returns
            // all impls (including itself).
            let callee_is_impl = impls.iter().any(|i| {
                i.file_id == callee_nav.file_id &&
                    i.focus_or_full_range() == callee_nav.focus_or_full_range()
            });
            let is_trait_def = !impls.is_empty() && !callee_is_impl;

            let mut callee_node =
                nav_target_to_node(db, analysis, &project.vfs, &callee_nav, is_workspace);
            callee_node.is_trait_method = is_trait_def;
            let callee_id = callee_node.id.clone();
            let callee_idx = graph.get_or_insert_node(callee_node);

            // Add call site info from the first range.
            let (call_site_file, call_site_line, call_site_col) = call_item
                .ranges
                .first()
                .map(|fr| {
                    let file_id = fr.file_id;
                    let (line, col) = analysis
                        .file_line_index(file_id)
                        .ok()
                        .map(|idx| safe_line_col(&idx, fr.range.start()))
                        .unwrap_or((None, None));
                    let path = project.vfs.file_path(file_id).to_string();
                    (Some(path), line, col)
                })
                .unwrap_or((None, None, None));

            let caller_id = graph.graph[caller_idx].id.clone();
            let is_recursive = caller_id == callee_id;

            if is_trait_def {
                // Edge to the trait definition.
                graph.add_edge(
                    caller_idx,
                    callee_idx,
                    Edge {
                        kind: EdgeKind::TraitDefCall,
                        call_site_file: call_site_file.clone(),
                        call_site_line,
                        call_site_col,
                        dispatch: EdgeKind::TraitDefCall.dispatch_label().to_string(),
                        is_recursive,
                    },
                );

                // Additional edges to each concrete implementation.
                for impl_nav in &impls {
                    let is_impl_workspace =
                        is_workspace_target(analysis, impl_nav, &project.workspace_crates);
                    let impl_node =
                        nav_target_to_node(db, analysis, &project.vfs, impl_nav, is_impl_workspace);
                    let impl_id = impl_node.id.clone();
                    let impl_idx = graph.get_or_insert_node(impl_node);
                    graph.add_edge(
                        caller_idx,
                        impl_idx,
                        Edge {
                            kind: EdgeKind::StaticTraitCall,
                            call_site_file: call_site_file.clone(),
                            call_site_line,
                            call_site_col,
                            dispatch: EdgeKind::StaticTraitCall.dispatch_label().to_string(),
                            is_recursive: caller_id == impl_id,
                        },
                    );
                    if is_impl_workspace && visited.insert(impl_id) {
                        work_queue.push_back((impl_idx, impl_nav.clone()));
                    }
                }
            } else {
                // Direct call (concrete function or impl method).
                graph.add_edge(
                    caller_idx,
                    callee_idx,
                    Edge {
                        kind: EdgeKind::DirectCall,
                        call_site_file: call_site_file.clone(),
                        call_site_line,
                        call_site_col,
                        dispatch: EdgeKind::DirectCall.dispatch_label().to_string(),
                        is_recursive,
                    },
                );
            }

            // If callee is in workspace and we haven't traversed it yet, queue
            // it.
            if is_workspace && visited.insert(callee_id) {
                work_queue.push_back((callee_idx, callee_nav));
            }
        }
    }

    Ok(())
}

fn nav_target_for_function(
    db: &RootDatabase,
    func: ra_ap_hir::Function,
) -> Option<NavigationTarget> {
    let sema = ra_ap_hir::Semantics::new(db);
    func.try_to_nav(&sema).map(|r| r.call_site)
}

fn module_path_for_function(db: &RootDatabase, func: ra_ap_hir::Function) -> Vec<String> {
    let module = func.module(db);
    let path = module.path_to_root(db);
    path.into_iter()
        .rev()
        .filter_map(|m| m.name(db).map(|n| n.as_str().to_string()))
        .collect()
}

fn nav_target_to_node(
    db: &RootDatabase,
    analysis: &ra_ap_ide::Analysis,
    vfs: &ra_ap_vfs::Vfs,
    nav: &NavigationTarget,
    is_workspace: bool,
) -> Node {
    let qualified_path = qualified_path_for_nav(nav);
    let file_path: Option<String> = Some(vfs.file_path(nav.file_id).to_string());
    let crate_name = crate_name_for_file(db, analysis, nav.file_id);

    let (line, col) = analysis
        .file_line_index(nav.file_id)
        .ok()
        .map(|idx| safe_line_col(&idx, nav.focus_or_full_range().start()))
        .unwrap_or((None, None));

    Node {
        id: NodeId::new(&crate_name, &qualified_path, file_path.as_deref(), line),
        name: nav.name.to_string(),
        qualified_path,
        crate_name,
        module_path: Vec::new(),
        file_path,
        line,
        col,
        end_line: None,
        end_col: None,
        visibility: None,
        signature: None,
        signature_hash: None,
        param_count: None,
        return_type: None,
        is_workspace,
        is_trait_method: false,
        is_trait_impl: false,
        is_async: false,
        is_unsafe: false,
        is_extern: false,
    }
}

fn crate_name_for_file(
    db: &RootDatabase,
    analysis: &ra_ap_ide::Analysis,
    file_id: ra_ap_vfs::FileId,
) -> String {
    match analysis.crates_for(file_id) {
        | Ok(crates) if !crates.is_empty() => {
            let krate = &crates[0];
            krate
                .extra_data(db)
                .display_name
                .as_ref()
                .map(|n| n.to_string())
                .unwrap_or_else(|| "unknown".to_string())
        },
        | _ => "unknown".to_string(),
    }
}

fn is_workspace_target(
    analysis: &ra_ap_ide::Analysis,
    nav: &NavigationTarget,
    workspace_crates: &HashSet<Crate>,
) -> bool {
    match analysis.crates_for(nav.file_id) {
        | Ok(crates) if !crates.is_empty() => workspace_crates.contains(&crates[0]),
        | _ => false,
    }
}

fn signature_hash(signature: &str) -> String {
    use sha2::{
        Digest,
        Sha256,
    };
    let mut hasher = Sha256::new();
    hasher.update(signature.as_bytes());
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect()
}

fn build_signature_string(ast_fn: &ra_ap_syntax::ast::Fn, name: &str) -> String {
    let mut parts = Vec::new();
    if let Some(vis) = ast_fn.visibility() {
        parts.push(vis.syntax().text().to_string());
    }
    if ast_fn.unsafe_token().is_some() {
        parts.push("unsafe".to_string());
    }
    if ast_fn.async_token().is_some() {
        parts.push("async".to_string());
    }
    if let Some(abi) = ast_fn.abi() {
        parts.push(abi.syntax().text().to_string());
    }
    parts.push("fn".to_string());
    parts.push(name.to_string());
    if let Some(generics) = ast_fn.generic_param_list() {
        parts.push(generics.syntax().text().to_string());
    }
    if let Some(params) = ast_fn.param_list() {
        parts.push(params.syntax().text().to_string());
    } else {
        parts.push("()".to_string());
    }
    if let Some(ret) = ast_fn.ret_type() {
        parts.push(ret.syntax().text().to_string());
    }
    if let Some(where_clause) = ast_fn.where_clause() {
        parts.push(where_clause.syntax().text().to_string());
    }
    parts.join(" ")
}

fn populate_node_attributes(
    node: &mut Node,
    db: &RootDatabase,
    analysis: &ra_ap_ide::Analysis,
    func: ra_ap_hir::Function,
    nav: &NavigationTarget,
) {
    node.is_async = func.is_async(db);
    node.is_unsafe = func.is_unsafe(db);
    node.param_count = Some(func.num_params(db));

    let Some(source) = func.source(db) else {
        node.is_extern = func.extern_block(db).is_some();
        return;
    };
    let ast_fn = source.value;
    node.is_extern = func.extern_block(db).is_some() || ast_fn.abi().is_some();

    node.visibility = ast_fn
        .visibility()
        .map(|v| v.syntax().text().to_string())
        .or(Some("private".to_string()));

    node.return_type = ast_fn
        .ret_type()
        .and_then(|r| r.ty().map(|t| t.syntax().text().to_string()))
        .or(Some("()".to_string()));

    let signature = build_signature_string(&ast_fn, &nav.name.to_string());
    node.signature_hash = Some(signature_hash(&signature));
    node.signature = Some(signature);

    if let Ok(idx) = analysis.file_line_index(nav.file_id) {
        let end = ast_fn.syntax().text_range().end();
        let (end_line, end_col) = safe_line_col(&idx, end);
        node.end_line = end_line;
        node.end_col = end_col;
    }
}

/// Convert a text offset to a (line, col) pair without panicking.
///
/// `LineIndex::line_col` panics with "invalid offset" when the offset is out
/// of range, which can happen for stale or macro-generated navigation
/// targets. That panic used to abort graph generation entirely; fall back to
/// `None` for the position instead.
fn safe_line_col(
    idx: &ra_ap_ide_db::line_index::LineIndex,
    offset: ra_ap_syntax::TextSize,
) -> (Option<u32>, Option<u32>) {
    match idx.try_line_col(offset) {
        | Some(lc) => (Some(lc.line), Some(lc.col)),
        | None => (None, None),
    }
}

fn qualified_path_for_nav(nav: &NavigationTarget) -> String {
    match &nav.container_name {
        | Some(container) => format!("{}::{}", container, nav.name),
        | None => nav.name.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use ra_ap_ide_db::line_index::LineIndex;
    use ra_ap_syntax::TextSize;

    use super::safe_line_col;

    #[test]
    fn safe_line_col_first_line() {
        let idx = LineIndex::new("fn main() {}\nfn foo() {}\n");
        assert_eq!(safe_line_col(&idx, TextSize::from(0)), (Some(0), Some(0)));
        assert_eq!(safe_line_col(&idx, TextSize::from(4)), (Some(0), Some(4)));
    }

    #[test]
    fn safe_line_col_second_line() {
        let idx = LineIndex::new("fn main() {}\nfn foo() {}\n");
        assert_eq!(safe_line_col(&idx, TextSize::from(13)), (Some(1), Some(0)));
        assert_eq!(safe_line_col(&idx, TextSize::from(16)), (Some(1), Some(3)));
    }

    #[test]
    fn safe_line_col_end_of_text_is_valid() {
        let text = "fn main() {}\n";
        let idx = LineIndex::new(text);
        // An offset exactly at the end of the text is still a valid position.
        assert_eq!(
            safe_line_col(&idx, TextSize::from(text.len() as u32)),
            (Some(1), Some(0))
        );
    }

    /// Regression test: `LineIndex::line_col` panics with "invalid offset"
    /// for out-of-range offsets (e.g. stale or macro-generated navigation
    /// targets), which used to crash callgraph generation and surfaced in the
    /// MCP server as `{"error":"invalid offset"}`. `safe_line_col` must
    /// return `(None, None)` instead of panicking.
    #[test]
    fn safe_line_col_past_end_returns_none_without_panicking() {
        let idx = LineIndex::new("fn main() {}\n");
        assert_eq!(safe_line_col(&idx, TextSize::from(1000)), (None, None));
    }

    #[test]
    fn safe_line_col_empty_text() {
        let idx = LineIndex::new("");
        assert_eq!(safe_line_col(&idx, TextSize::from(0)), (Some(0), Some(0)));
        assert_eq!(safe_line_col(&idx, TextSize::from(1)), (None, None));
    }
}
