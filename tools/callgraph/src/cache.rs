// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
    time::SystemTime,
};

use serde::{
    Deserialize,
    Serialize,
};

#[derive(Serialize, Deserialize)]
struct CacheMeta {
    manifest_path: String,
    manifest_mtime: u64,
    generated_at_secs: u64,
}

fn cache_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".cache").join("sunbeam-callgraph")
}

fn ensure_dir() -> std::io::Result<PathBuf> {
    let dir = cache_dir();
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn manifest_hash(manifest: &Path) -> String {
    let canonical = manifest
        .canonicalize()
        .unwrap_or_else(|_| manifest.to_path_buf());
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&canonical, &mut hasher);
    format!("{:016x}", std::hash::Hasher::finish(&hasher))
}

fn graph_path(manifest: &Path) -> PathBuf {
    cache_dir().join(format!("{}.json", manifest_hash(manifest)))
}

fn meta_path(manifest: &Path) -> PathBuf {
    cache_dir().join(format!("{}.meta.json", manifest_hash(manifest)))
}

fn file_mtime(path: &Path) -> Option<u64> {
    let metadata = fs::metadata(path).ok()?;
    let mtime = metadata.modified().ok()?;
    let epoch = mtime.duration_since(SystemTime::UNIX_EPOCH).ok()?;
    Some(epoch.as_secs())
}

/// Check whether a cached graph for this manifest is still valid.
pub fn is_valid(manifest: &Path) -> bool {
    let meta_path = meta_path(manifest);
    if !meta_path.exists() {
        return false;
    }
    let Ok(meta_str) = fs::read_to_string(&meta_path) else {
        return false;
    };
    let Ok(meta): Result<CacheMeta, _> = serde_json::from_str(&meta_str) else {
        return false;
    };
    let Some(current_mtime) = file_mtime(manifest) else {
        return false;
    };
    meta.manifest_mtime == current_mtime
}

/// Read a cached graph JSON string for this manifest.
pub fn read_graph(manifest: &Path) -> Option<String> {
    let path = graph_path(manifest);
    fs::read_to_string(&path).ok()
}

/// Write a generated graph and its metadata to the cache.
pub fn write(manifest: &Path, graph_json: &str) -> std::io::Result<()> {
    ensure_dir()?;
    fs::write(graph_path(manifest), graph_json)?;

    let mtime = file_mtime(manifest).unwrap_or(0);
    let meta = CacheMeta {
        manifest_path: manifest.to_string_lossy().to_string(),
        manifest_mtime: mtime,
        generated_at_secs: SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    };
    fs::write(meta_path(manifest), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{
        ffi::OsString,
        sync::Mutex,
    };

    use super::*;

    static CACHE_LOCK: Mutex<()> = Mutex::new(());

    struct TempHome {
        _guard: std::sync::MutexGuard<'static, ()>,
        old: Option<OsString>,
        dir: PathBuf,
    }

    impl TempHome {
        fn new(name: &str) -> (Self, PathBuf) {
            let guard = CACHE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let old = std::env::var_os("HOME");
            let dir = std::env::temp_dir().join(format!("sunbeam-callgraph-test-{}", name));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            unsafe { std::env::set_var("HOME", &dir) }
            let manifest = dir.join("Cargo.toml");
            fs::write(
                &manifest,
                "[package]\nname = \"test\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            )
            .unwrap();
            (
                Self {
                    _guard: guard,
                    old,
                    dir,
                },
                manifest,
            )
        }
    }

    impl Drop for TempHome {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
            match self.old.take() {
                | Some(v) => unsafe { std::env::set_var("HOME", v) },
                | None => unsafe { std::env::remove_var("HOME") },
            }
        }
    }

    #[test]
    fn cache_dir_uses_home() {
        let (_home, manifest) = TempHome::new("cache_dir");
        let expected = manifest
            .parent()
            .unwrap()
            .join(".cache")
            .join("sunbeam-callgraph");
        assert_eq!(cache_dir(), expected);
    }

    #[test]
    fn ensure_dir_creates_cache_directory() {
        let (_home, _manifest) = TempHome::new("ensure_dir");
        let dir = ensure_dir().unwrap();
        assert!(dir.exists());
        assert_eq!(dir, cache_dir());
    }

    #[test]
    fn manifest_hash_is_stable() {
        let (_home, manifest) = TempHome::new("manifest_hash");
        let h1 = manifest_hash(&manifest);
        let h2 = manifest_hash(&manifest);
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 16);

        let other = manifest.with_file_name("Other.toml");
        fs::write(&other, "[package]\nname = \"other\"\nversion = \"0.1.0\"\n").unwrap();
        let h3 = manifest_hash(&other);
        assert_ne!(h1, h3);
    }

    #[test]
    fn graph_path_and_meta_path_use_hash() {
        let (_home, manifest) = TempHome::new("paths");
        let hash = manifest_hash(&manifest);

        let gp = graph_path(&manifest);
        assert_eq!(gp.parent().unwrap(), cache_dir());
        assert_eq!(
            gp.file_name().unwrap().to_str().unwrap(),
            format!("{}.json", hash)
        );

        let mp = meta_path(&manifest);
        assert_eq!(mp.parent().unwrap(), cache_dir());
        assert_eq!(
            mp.file_name().unwrap().to_str().unwrap(),
            format!("{}.meta.json", hash)
        );
    }

    #[test]
    fn file_mtime_returns_epoch_seconds() {
        let (_home, manifest) = TempHome::new("mtime");
        let mtime = file_mtime(&manifest).unwrap();
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        assert!(mtime <= now);
        assert!(now - mtime <= 2);
    }

    #[test]
    fn is_valid_false_when_meta_missing() {
        let (_home, manifest) = TempHome::new("invalid");
        assert!(!is_valid(&manifest));
    }

    #[test]
    fn read_graph_returns_none_when_missing() {
        let (_home, manifest) = TempHome::new("read_none");
        assert!(read_graph(&manifest).is_none());
    }

    #[test]
    fn write_read_and_is_valid_roundtrip() {
        let (_home, manifest) = TempHome::new("write_valid");
        // Refresh manifest mtime just before writing to keep is_valid stable.
        fs::write(
            &manifest,
            "[package]\nname = \"test\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        let json = r#"{"nodes":[],"edges":[]}"#;
        write(&manifest, json).unwrap();

        assert!(graph_path(&manifest).exists());
        assert!(meta_path(&manifest).exists());
        assert!(is_valid(&manifest));
        assert_eq!(read_graph(&manifest).as_deref(), Some(json));
    }
}
