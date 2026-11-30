//! Named experiments and file-backed scenes accepted by the executable.
use anyhow::{Result, bail, ensure};
use render_lab::{
    experiments::{
        cartoon, clusters, composition, effects, gaussian, ibl, lighting, mixed, motion, restir,
        texture, vegetation,
    },
    import,
    scene::World,
};
use std::path::Path;

type SceneBuilder = fn() -> Result<World>;

pub(super) const PRESETS: &[(&str, SceneBuilder)] = &[
    ("city", render_lab::experiments::city::scene),
    ("city-gi", render_lab::experiments::city::gi_scene),
    ("clusters", clusters::scene),
    ("vegetation", vegetation::scene),
    ("forest-library", vegetation::streaming::woodland),
    ("river-forest", vegetation::river_forest),
    ("forest-karst", restir::karst_study),
    ("confluence", composition::scene),
    ("movement", render_lab::experiments::movement_lab::scene),
    ("hair", render_lab::experiments::hair::scene),
    ("water", effects::water),
    ("destruction", effects::destruction),
    ("motion", motion::silver::scene),
    ("silver-contact", motion::silver::contact::scene),
    ("silver-contact-duo", motion::silver::contact::duo_scene),
    ("toon", cartoon::scene),
    ("texture", texture::scene),
    ("gaussian", || gaussian::scene(None)),
    ("gi", || lighting::scene(lighting::Kind::Gi)),
    ("shadow", || lighting::scene(lighting::Kind::Shadow)),
    ("rt", || lighting::scene(lighting::Kind::Rt)),
    ("restir", restir::scene),
    ("gi12-forest", restir::forest_study),
    ("gi12-silver", restir::silver_study),
    ("ibl", ibl::scene),
    ("mixed", mixed::scene),
];

pub(super) fn load(name: &str, path: Option<&Path>, npcs: Option<usize>) -> Result<World> {
    if let Some(npcs) = npcs {
        ensure!(
            name == "forest-library" && path.is_none(),
            "--npcs applies to a new forest-library world"
        );
        return vegetation::streaming::woodland_population(
            vegetation::streaming::DEFAULT_PIXEL_ERROR,
            npcs,
        );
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
        "gaussian" => gaussian::scene(Some(path)),
        "toon" if saved => {
            let world = World::load(path)?;
            ensure!(
                world.first_raw_component(cartoon::SETTING).is_some(),
                "scene has no cartoon settings"
            );
            Ok(world)
        }
        "toon" => cartoon::from_gltf(path),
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
        _ => bail!("--scene supports the default, clusters, toon and gaussian loaders"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn npc_override_requires_a_new_forest() {
        assert!(load("movement", None, Some(0)).is_err());
        assert!(load("forest-library", Some(Path::new("world.json")), Some(8)).is_err());
        assert!(
            load(
                "forest-library",
                None,
                Some(vegetation::streaming::MAX_NPCS + 1)
            )
            .is_err()
        );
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
        for retired in [
            "forest-mega",
            "forest-stream",
            "forest-stream-scale",
            "forest-stream-silver",
            "vegetation-scale",
        ] {
            assert!(load(retired, None, None).is_err());
        }
    }
}
