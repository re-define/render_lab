//! Instance-local CPU morph targets. Skinning consumes the deformed bind-space geometry.
use super::*;
use crate::{
    engine::{Edit, System},
    scene::Mesh,
};
use glam::Vec3;

const TARGETS: &str = "animation.morph_targets";
const SURFACE: &str = "animation.morph_surface";

pub(super) fn restore(w: &mut World) -> Result<()> {
    w.hydrate_components::<Vec<Delta>>(TARGETS)?;
    w.hydrate_components::<Surface>(SURFACE)
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Delta {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Surface {
    node: Id,
    base: Id,
    applied: Vec<f32>,
}

pub(crate) fn store(w: &mut World, base: Id, deltas: Vec<Delta>) -> Result<()> {
    if deltas.is_empty() {
        return Ok(());
    }
    let mesh = w.entities[&base]
        .mesh
        .as_ref()
        .context("missing morph mesh")?;
    for delta in &deltas {
        for (v, len) in [
            (&delta.positions, mesh.positions.len()),
            (&delta.normals, mesh.normals.len()),
        ] {
            ensure!(
                v.is_empty() || (v.len() == len && v.iter().flatten().all(|v| v.is_finite())),
                "invalid morph target for mesh {base}"
            );
        }
    }
    w.set_typed_component(base, TARGETS, deltas);
    Ok(())
}

fn deform(mesh: &Mesh, deltas: &[Delta], weights: &[f32]) -> Result<Mesh> {
    ensure!(
        deltas.len() == weights.len() && weights.iter().all(|v| v.is_finite()),
        "morph weight count or values invalid"
    );
    let mut out = mesh.clone();
    for (d, &weight) in deltas.iter().zip(weights).filter(|(_, w)| **w != 0.) {
        for (value, delta) in out.positions.iter_mut().zip(&d.positions) {
            *value = (Vec3::from(*value) + Vec3::from(*delta) * weight).to_array();
        }
        for (value, delta) in out.normals.iter_mut().zip(&d.normals) {
            *value = (Vec3::from(*value) + Vec3::from(*delta) * weight).to_array();
        }
    }
    for n in &mut out.normals {
        *n = Vec3::from(*n).normalize_or_zero().to_array();
    }
    Ok(out)
}

pub(crate) fn instantiate(
    w: &mut World,
    node: Id,
    base: Id,
    weights: Option<&[f32]>,
) -> Result<Id> {
    let Some(deltas) = w.typed_component::<Vec<Delta>>(base, TARGETS)? else {
        return Ok(base);
    };
    let weights = weights
        .map(<[f32]>::to_vec)
        .unwrap_or_else(|| vec![0.; deltas.len()]);
    let mesh = deform(
        w.entities[&base]
            .mesh
            .as_ref()
            .context("missing morph source mesh")?,
        &deltas,
        &weights,
    )?;
    let output = w.spawn(Entity {
        name: format!("{} morph surface", w.entities[&base].name),
        mesh: Some(Arc::new(mesh)),
        ..Default::default()
    });
    w.set_typed_component(
        output,
        SURFACE,
        Surface {
            node,
            base,
            applied: weights.clone(),
        },
    );
    w.set_typed_component(node, WEIGHTS, weights);
    Ok(output)
}

struct Morphs;
impl System for Morphs {
    fn update(&self, w: &World, _: f32) -> Result<Edit> {
        let mut changed = Vec::new();
        for &id in w.entities.component_owners(SURFACE) {
            let surface = w
                .typed_component::<Surface>(id, SURFACE)?
                .context("missing morph surface")?;
            let weights = w
                .typed_component::<Vec<f32>>(surface.node, WEIGHTS)?
                .context("missing morph weights")?;
            if surface.applied == *weights {
                continue;
            }
            let mesh = w
                .entities
                .get(&surface.base)
                .and_then(|e| e.mesh.as_ref())
                .context("missing morph source mesh")?;
            let deltas = w
                .typed_component::<Vec<Delta>>(surface.base, TARGETS)?
                .context("missing morph target deltas")?;
            let modified = deform(mesh, &deltas, &weights)?;
            let mut surface = surface.into_owned();
            surface.applied = weights.into_owned();
            changed.push((id, Arc::new(modified), surface));
        }
        Ok(Box::new(move |world| {
            for (id, mesh, surface) in changed {
                world.entities.get_mut(&id).unwrap().mesh = Some(mesh);
                world.set_typed_component(id, SURFACE, surface);
            }
        }))
    }
}
pub(super) fn register(w: &World, schedule: &mut Schedule) -> Result<()> {
    let has_morphs = !w.entities.component_owners(SURFACE).is_empty()
        || w.regions.as_ref().is_some_and(|r| {
            r.prototypes
                .iter()
                .any(|p| p.interactive && p.entity.components.contains_key(SURFACE))
        });
    if has_morphs {
        schedule.add_frame_system(SURFACE, Arc::new(Morphs))?;
    }
    Ok(())
}
