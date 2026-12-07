//! Typed module defaults. Scene builders copy their resolved settings into the world.
pub(crate) mod regions;
pub mod simulation;
pub(crate) mod streaming;
use anyhow::{Context, Result, ensure};
use serde::de::DeserializeOwned;
use std::{fs, io::ErrorKind, path::Path};

pub(crate) struct Checked<T> {
    pub(crate) values: T,
    pub(crate) error: Option<String>,
}

impl<T: DeserializeOwned> Checked<T> {
    pub(crate) fn load(name: &str, embedded: &str, validate: fn(&T) -> Result<()>) -> Self {
        let checked = module(name, embedded).and_then(|value| {
            validate(&value).with_context(|| format!("invalid config/{name}"))?;
            Ok(value)
        });
        match checked {
            Ok(values) => Self {
                values,
                error: None,
            },
            Err(error) => Self {
                // Infallible constructors can be called before engine startup (e.g. by asset tools).
                // The fallible assembly boundary still reports the original configuration error.
                values: serde_json::from_str(embedded)
                    .expect("invalid embedded simulation defaults"),
                error: Some(format!("{error:#}")),
            },
        }
    }
}

#[derive(Clone, Copy, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Rhi {
    pub persistent_heap_mib: u32,
    pub transient_heap_mib: u32,
    pub transient_image_heap_mib: u32,
    pub standby_submissions: u64,
}
pub(crate) fn rhi() -> Result<Rhi> {
    let cfg: Rhi = module("rhi.json", include_str!("../config/rhi.json"))?;
    ensure!(
        (1..=4095).contains(&cfg.persistent_heap_mib)
            && (1..=4095).contains(&cfg.transient_heap_mib)
            && (1..=4095).contains(&cfg.transient_image_heap_mib),
        "config/rhi.json: heap sizes must be 1..=4095 MiB"
    );
    ensure!(
        cfg.standby_submissions > 0,
        "config/rhi.json: standby_submissions must be positive"
    );
    Ok(cfg)
}

/// Read on setup, never in a simulation substep or frame pass.
pub(crate) fn module<T: DeserializeOwned>(name: &str, embedded: &str) -> Result<T> {
    if let Some(dir) = std::env::var_os("RENDER_LAB_CONFIG_DIR") {
        let dir = Path::new(&dir);
        ensure!(
            dir.is_dir(),
            "RENDER_LAB_CONFIG_DIR is not a directory: {}",
            dir.display()
        );
        return read(dir, name, embedded);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
        && parent.join("config").is_dir()
    {
        return read(&parent.join("config"), name, embedded);
    }
    let cwd_config = Path::new("config");
    if cwd_config.is_dir() {
        return read(cwd_config, name, embedded);
    }
    #[cfg(any(debug_assertions, test))]
    {
        let manifest_config = Path::new(env!("CARGO_MANIFEST_DIR")).join("config");
        if manifest_config.is_dir() {
            return read(&manifest_config, name, embedded);
        }
    }
    serde_json::from_str(embedded).with_context(|| format!("parse embedded config/{name}"))
}

pub(crate) fn read_from_dir<T: DeserializeOwned>(
    dir: &Path,
    name: &str,
    embedded: &str,
) -> Result<T> {
    read(dir, name, embedded)
}

fn read<T: DeserializeOwned>(dir: &Path, name: &str, embedded: &str) -> Result<T> {
    let path = dir.join(name);
    match fs::read(&path) {
        Ok(data) => {
            serde_json::from_slice(&data).with_context(|| format!("parse {}", path.display()))
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {
            serde_json::from_str(embedded).with_context(|| format!("parse embedded config/{name}"))
        }
        Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_module_falls_back_and_invalid_override_reports_its_file() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let load = || read::<usize>(dir.path(), "module.json", "2");
        assert_eq!(load()?, 2);
        fs::write(dir.path().join("module.json"), "5")?;
        assert_eq!(load()?, 5);
        fs::write(dir.path().join("module.json"), "invalid")?;
        assert!(load().unwrap_err().to_string().contains("module.json"));
        Ok(())
    }
}
