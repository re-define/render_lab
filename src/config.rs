//! Typed module defaults. Scene builders copy their resolved settings into the world.
pub(crate) mod citadel;
pub(crate) mod builtin_presets {
    include!(concat!(env!("OUT_DIR"), "/builtin_presets.rs"));
}
pub(crate) mod simulation;
use anyhow::{Context, Result, ensure};
use serde::de::DeserializeOwned;
use std::{fs, io::ErrorKind, path::Path};

#[derive(Clone, Copy, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Rhi {
    /// Zero selects exact-size allocation for opted-in transient buffers.
    pub(crate) transient_buffer_quantum_bytes: u64,
    /// Growth reserve for opted-in dedicated buffers.
    #[serde(default = "legacy_dedicated_growth_percent")]
    pub(crate) dedicated_buffer_growth_percent: u8,
    /// Maximum timeline-retired dedicated buffer memory awaiting driver release.
    #[serde(default)]
    pub(crate) retired_buffer_mib: u32,
}

// Preserve the sizing policy of existing configuration overrides that omit this field.
fn legacy_dedicated_growth_percent() -> u8 {
    25
}

pub(crate) fn rhi() -> Result<Rhi> {
    let config: Rhi = module("rhi.json", include_str!("../config/rhi.json"))?;
    ensure!(
        config.transient_buffer_quantum_bytes <= u64::from(u32::MAX),
        "config/rhi.json: transient_buffer_quantum_bytes exceeds the Vulkan storage buffer range"
    );
    ensure!(
        config.dedicated_buffer_growth_percent <= 100,
        "config/rhi.json: dedicated_buffer_growth_percent must be at most 100"
    );
    Ok(config)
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
    read(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("config"),
        name,
        embedded,
    )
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
