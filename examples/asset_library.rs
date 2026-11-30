//! Cook reusable engine scenes and a machine-readable inventory from the shipped asset sources.
use anyhow::{Context, Result, ensure};
use render_lab::{assets::library, scene::World};
use serde_json::{Value, json};
use std::{collections::BTreeSet, path::Path};

fn publish(dir: &Path, id: &str, source: &str, w: World) -> Result<Value> {
    let scene = format!("{id}.json");
    let path = dir.join(&scene);
    w.save(&path).with_context(|| format!("saving {id}"))?;
    drop(w);
    let w = World::load(&path).with_context(|| format!("reloading {id}"))?;
    let mut meshes = 0;
    let mut triangles = 0;
    let mut vertices = 0;
    for m in w.entities.values().filter_map(|e| e.mesh.as_ref()) {
        meshes += 1;
        triangles += m.indices.len() / 3;
        vertices += m.positions.len();
    }
    ensure!(triangles > 0, "{id} contains no triangles");
    Ok(
        json!({"id":id,"source":source,"scene":scene,"meshes":meshes,"vertices":vertices,"triangles":triangles,
        "instances":w.entities.values().filter(|e|e.instance.is_some()).count(),
        "skins":w.entities.values().filter(|e|e.skin.is_some()).count(),
        "plant_rigs":w.entities.values().filter(|e|e.plant.is_some()).count(),
        "textures":w.entities.values().filter(|e|e.texture.is_some()).count()}),
    )
}
fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let dir =
        std::path::PathBuf::from(args.next().unwrap_or_else(|| "target/asset-library".into()));
    ensure!(
        args.next().is_none(),
        "usage: asset_library [OUTPUT_DIRECTORY]"
    );
    std::fs::create_dir_all(&dir)?;
    let mut entries = vec![];
    for model in library::MODELS {
        entries.push(publish(&dir, model.id, model.source, model.load()?)?);
    }
    for (id, build) in library::PRIMITIVES {
        entries.push(publish(
            &dir,
            id,
            "procedural",
            library::mesh_scene(id, build()),
        )?);
    }
    for plant in library::plants() {
        entries.push(publish(&dir, plant.id(), "procedural", plant.prepare()?)?);
    }
    entries.push(publish(
        &dir,
        "limestone-outcrops",
        "procedural",
        library::limestone()?,
    )?);
    let ids: BTreeSet<_> = entries.iter().map(|v| v["id"].as_str().unwrap()).collect();
    ensure!(ids.len() == entries.len(), "duplicate library id");
    let mut index = tempfile::NamedTempFile::new_in(&dir)?;
    serde_json::to_writer_pretty(index.as_file_mut(), &json!({"version":1,"assets":entries}))?;
    index.persist(dir.join("index.json"))?;
    println!("Cooked and reloaded {} assets", entries.len());
    Ok(())
}
