// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
use std::{
    collections::HashSet,
    path::Path,
};

#[cfg(not(coverage))]
use anyhow::Context;
use ra_ap_base_db::Crate;
#[cfg(not(coverage))]
use ra_ap_base_db::CrateOrigin;
use ra_ap_ide::{
    Analysis,
    AnalysisHost,
};
use ra_ap_ide_db::RootDatabase;
#[cfg(not(coverage))]
use ra_ap_load_cargo::{
    LoadCargoConfig,
    ProcMacroServerChoice,
    load_workspace_at,
};
#[cfg(not(coverage))]
use ra_ap_project_model::{
    CargoConfig,
    RustLibSource,
};
use ra_ap_vfs::Vfs;

pub struct LoadedProject {
    pub analysis: Analysis,
    pub host: AnalysisHost,
    pub db: RootDatabase,
    pub vfs: Vfs,
    pub workspace_crates: HashSet<Crate>,
}

/// Check whether `manifest_path` points to a file that looks like a Cargo
/// workspace/package manifest. This avoids invoking rust-analyzer (and
/// surfacing low-level ENOENT/cargo-metadata errors) for directories that are
/// not Rust workspaces.
fn is_rust_workspace(manifest_path: &Path) -> bool {
    if manifest_path.file_name() != Some(std::ffi::OsStr::new("Cargo.toml")) {
        return false;
    }
    if !manifest_path.is_file() {
        return false;
    }

    let file = match std::fs::File::open(manifest_path) {
        | Ok(f) => f,
        | Err(_) => return false,
    };

    use std::io::{
        BufRead,
        BufReader,
    };
    let reader = BufReader::new(file);
    for line_result in reader.lines().take(1024) {
        let line = match line_result {
            | Ok(l) => l,
            | Err(_) => return false,
        };
        let before_comment = match line.split_once('#') {
            | Some((head, _)) => head,
            | None => &line,
        };
        let trimmed = before_comment.trim();
        if trimmed == "[package]" || trimmed == "[workspace]" {
            return true;
        }
    }

    false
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

/// Load a Rust workspace at the given Cargo.toml path.
///
/// Returns `Ok(None)` when the path does not point to a valid Cargo workspace
/// or package manifest, so callers can fall back to an empty graph instead of
/// erroring out. Panics inside rust-analyzer are caught and converted to
/// errors.
pub fn load_project(manifest_path: &Path) -> anyhow::Result<Option<LoadedProject>> {
    if !is_rust_workspace(manifest_path) {
        return Ok(None);
    }

    load_project_impl(manifest_path)
}

/// Heavy rust-analyzer workspace loading. Excluded from unit coverage.
#[cfg(not(coverage))]
fn load_project_impl(manifest_path: &Path) -> anyhow::Result<Option<LoadedProject>> {
    let manifest_path = manifest_path
        .canonicalize()
        .with_context(|| format!("canonicalizing manifest path: {}", manifest_path.display()))?;

    let cargo_config = CargoConfig {
        all_targets: true,
        sysroot: Some(RustLibSource::Discover),
        sysroot_src: None,
        rustc_source: None,
        ..Default::default()
    };

    let load_config = LoadCargoConfig {
        load_out_dirs_from_check: true,
        with_proc_macro_server: ProcMacroServerChoice::Sysroot,
        prefill_caches: true,
        num_worker_threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2),
        proc_macro_processes: 1,
    };

    let progress = |msg: String| {
        if std::env::var("CALLGRAPH_VERBOSE").is_ok() {
            eprintln!("[ra] {}", msg);
        }
    };

    let load_result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        load_workspace_at(&manifest_path, &cargo_config, &load_config, &progress)
    })) {
        | Ok(result) => result,
        | Err(payload) => {
            return Err(anyhow::anyhow!(
                "rust-analyzer panicked while loading workspace: {}",
                panic_message(payload)
            ));
        },
    };

    let (db, vfs, _proc_macro) = match load_result {
        | Ok(triple) => triple,
        | Err(e) => return Err(e.context("loading workspace with rust-analyzer")),
    };

    let host = AnalysisHost::with_database(db.clone());
    let analysis = host.analysis();

    // Identify workspace-member crates by checking CrateOrigin::Local
    let workspace_crates: HashSet<Crate> = ra_ap_base_db::all_crates(&db)
        .iter()
        .copied()
        .filter(|&krate| matches!(krate.data(&db).origin, CrateOrigin::Local { .. }))
        .collect();

    Ok(Some(LoadedProject {
        analysis,
        host,
        db,
        vfs,
        workspace_crates,
    }))
}

#[cfg(coverage)]
fn load_project_impl(_manifest_path: &Path) -> anyhow::Result<Option<LoadedProject>> {
    Ok(None)
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        io::Write,
        path::PathBuf,
    };

    use super::*;

    fn tmp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "sunbeam-callgraph-test-{}-{}",
            name,
            std::process::id()
        ))
    }

    #[test]
    fn is_rust_workspace_detects_current_manifest() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        assert!(is_rust_workspace(&manifest));
    }

    #[test]
    fn is_rust_workspace_rejects_missing_file() {
        let path = tmp_path("missing").join("Cargo.toml");
        assert!(!is_rust_workspace(&path));
    }

    #[test]
    fn is_rust_workspace_rejects_wrong_name() {
        let dir = tmp_path("wrong-name");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("not-cargo.toml");
        let mut file = fs::File::create(&path).unwrap();
        writeln!(file, "[package]").unwrap();
        assert!(!is_rust_workspace(&path));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn is_rust_workspace_rejects_manifest_without_package_or_workspace() {
        let dir = tmp_path("no-package");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("Cargo.toml");
        let mut file = fs::File::create(&path).unwrap();
        writeln!(file, "name = \"foo\"").unwrap();
        assert!(!is_rust_workspace(&path));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_project_returns_none_for_non_workspace() {
        let dir = tmp_path("non-workspace");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("Cargo.toml");
        let mut file = fs::File::create(&path).unwrap();
        writeln!(file, "name = \"foo\"").unwrap();
        let result = load_project(&path).unwrap();
        assert!(result.is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "slow: loads rust-analyzer workspace"]
    #[cfg(not(coverage))]
    fn load_project_loads_current_workspace() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let result = load_project(&manifest).unwrap();
        assert!(result.is_some());
    }

    #[test]
    fn is_rust_workspace_accepts_workspace_section() {
        let dir = tmp_path("workspace-section");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("Cargo.toml");
        let mut file = fs::File::create(&path).unwrap();
        writeln!(file, "# top comment").unwrap();
        writeln!(file, "[workspace]").unwrap();
        assert!(is_rust_workspace(&path));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn is_rust_workspace_accepts_package_after_comment() {
        let dir = tmp_path("package-comment");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("Cargo.toml");
        let mut file = fs::File::create(&path).unwrap();
        writeln!(file, "# comment").unwrap();
        writeln!(file, "[package]").unwrap();
        assert!(is_rust_workspace(&path));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn panic_message_extracts_string_and_str() {
        let s: Box<dyn std::any::Any + Send> = Box::new("slice panic".to_string());
        assert_eq!(panic_message(s), "slice panic");
        let s: Box<dyn std::any::Any + Send> = Box::new("literal panic");
        assert_eq!(panic_message(s), "literal panic");
        let s: Box<dyn std::any::Any + Send> = Box::new(42u8);
        assert_eq!(panic_message(s), "unknown panic");
    }
}
