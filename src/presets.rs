//! Named experiments and file-backed scenes accepted by the executable and runtime map transitions.
pub use crate::experiments::{PRESETS, SceneBuilder, load_target};
use crate::{
    experiments::{citadel, mistwood, motion_gym},
    import,
    render::clusters,
    scene::World,
};
use anyhow::{Result, bail, ensure};
use std::path::Path;

pub fn load(name: &str, path: Option<&Path>, npcs: Option<usize>) -> Result<World> {
    if let Some(npcs) = npcs {
        ensure!(
            path.is_none() && matches!(name, "citadel" | "mistwood" | "motion-gym"),
            "--npcs applies to a new citadel, mistwood, or motion-gym world"
        );
        return match name {
            "citadel" => citadel::scene_with_npcs(npcs),
            "mistwood" => mistwood::scene_with_population(Some(npcs)),
            "motion-gym" => motion_gym::scene_with_npcs(npcs),
            _ => unreachable!(),
        };
    }
    let Some(path) = path else {
        if name.is_empty() {
            return Ok(World::demo());
        }
        if let Some((_, build)) = PRESETS.iter().find(|(key, _)| *key == name) {
            return build();
        }
        bail!("unknown experiment {name:?}; use --list-experiments");
    };
    let saved = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    match name {
        "" | "clusters" => {
            let mut world = if saved {
                World::load(path)?
            } else {
                let mut world = World::default();
                import::import(&mut world, path)?;
                world
            };
            if name == "clusters" {
                clusters::prepare(&mut world)?;
            }
            Ok(world)
        }
        _ => bail!("--scene supports the default and clusters loaders"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn npc_override_requires_a_supported_world() {
        assert!(load("highlands", None, Some(0)).is_err());
        assert!(load("mistwood", Some(Path::new("world.json")), Some(8)).is_err());
        assert!(load("citadel", Some(Path::new("world.json")), Some(8)).is_err());
        assert!(load("citadel", None, Some(citadel::MAX_NPCS + 1)).is_err());
    }

    #[test]
    fn published_experiments_are_unique_and_documented() {
        let catalog = include_str!("../docs/experiment-catalog.md");
        let mut names = BTreeSet::new();
        for (name, _) in PRESETS {
            assert!(names.insert(*name), "duplicate experiment {name}");
            assert!(
                catalog.contains(&format!("`{name}`")),
                "missing experiment {name}"
            );
        }
    }
}
