//! Import a glTF rig and cook each immutable skinned primitive into its own virtual geometry asset.
use anyhow::{Context, Result, ensure};
use render_lab::{import, render::clusters, scene::World};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let source = args
        .next()
        .context("usage: cook_skinned_scene INPUT.gltf OUTPUT_DIRECTORY")?;
    let out = args.next().context("missing output directory")?;
    ensure!(args.next().is_none(), "unexpected additional arguments");
    let mut world = World::default();
    import::import(&mut world, &source)?;
    let cooked = clusters::archive::cook_skinned_world(&mut world, &out)?;
    for (id, summary) in &cooked {
        println!(
            "mesh {id}: {} groups, {} streamed pages",
            summary.dag_groups, summary.streamed_pages
        );
    }
    if !cooked.is_empty() {
        world.spawn(render_lab::scene::Entity {
            components: [(clusters::SETTING.into(), 1.0.into())].into(),
            ..Default::default()
        });
    }
    world.save(&out.join("scene.json"))?;
    Ok(())
}
