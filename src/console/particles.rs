//! Console commands for spawning, inspecting, and tuning GPU compute particle emitters.
use crate::{
    engine::Engine,
    render::particles::{
        MAX_PARTICLE_CAPACITY, MIN_PARTICLE_CAPACITY, PARTICLE_EMITTER, ParticleEmitter,
        ParticlePreset,
    },
    scene::{Entity, Id, World},
};
use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Vec3};
use std::sync::Arc;

fn ensure_emitter(world: &mut World, camera_target: Vec3) -> Result<(Id, ParticleEmitter)> {
    if let Some(&id) = world.entities.component_owners(PARTICLE_EMITTER).first() {
        let em = world
            .typed_component::<ParticleEmitter>(id, PARTICLE_EMITTER)?
            .context("missing particle emitter")?
            .into_owned();
        return Ok((id, em));
    }
    let pos = camera_target + Vec3::new(0.0, 1.5, 0.0);
    let mut entity = Entity {
        name: "GPU Particle Emitter".into(),
        local: Mat4::from_translation(pos),
        ..Default::default()
    };
    let emitter = ParticleEmitter::default();
    entity
        .components
        .insert(PARTICLE_EMITTER.into(), serde_json::to_value(&emitter)?);
    let id = world.spawn(entity);
    Ok((id, emitter))
}

pub(super) fn command(engine: &mut Engine, raw_args: &str) -> Result<String> {
    let args: Vec<_> = raw_args.split_whitespace().collect();
    match args.as_slice() {
        // Read-only status avoids triggering CoW `Arc::make_mut(&mut engine.world)`.
        [] | ["status"] => {
            let owners = engine.world.entities.component_owners(PARTICLE_EMITTER);
            if owners.is_empty() {
                return Ok(
                    "GPU particles: no emitter in scene (try `particles preset fireflies|sparks|embers|snow|fountain`)"
                        .into(),
                );
            }
            let mut total_cap = 0u32;
            let mut active = 0usize;
            for &id in owners {
                if let Some(em) = engine
                    .world
                    .typed_component::<ParticleEmitter>(id, PARTICLE_EMITTER)?
                {
                    total_cap = total_cap.saturating_add(em.max_particles);
                    if em.enabled {
                        active += 1;
                    }
                }
            }
            Ok(format!(
                "GPU particles: {active}/{} emitters active, total capacity {total_cap}",
                owners.len()
            ))
        }
        ["preset", name] => {
            let preset = ParticlePreset::parse(name).with_context(|| {
                format!("unknown preset {name:?} (fireflies/sparks/embers/snow/fountain)")
            })?;
            let world = Arc::make_mut(&mut engine.world);
            let (id, prev) = ensure_emitter(world, engine.camera.target)?;
            let mut next = ParticleEmitter::from_preset(preset);
            next.reset_revision = prev.reset_revision.wrapping_add(1);
            world.set_typed_component(id, PARTICLE_EMITTER, next);
            Ok(format!("GPU particles preset -> {preset:?}"))
        }
        ["burst", count] => {
            let n: u32 = count.parse().context("particles burst expects u32 count")?;
            let world = Arc::make_mut(&mut engine.world);
            let (id, mut em) = ensure_emitter(world, engine.camera.target)?;
            em.enabled = true;
            em.burst = n.min(em.max_particles);
            em.burst_revision = em.burst_revision.wrapping_add(1);
            world.set_typed_component(id, PARTICLE_EMITTER, em);
            Ok(format!("GPU particles burst {n}"))
        }
        ["rate", rate] => {
            let r: f32 = rate.parse().context("particles rate expects f32")?;
            ensure!(r.is_finite() && r >= 0.0, "particles rate must be >= 0");
            let world = Arc::make_mut(&mut engine.world);
            let (id, mut em) = ensure_emitter(world, engine.camera.target)?;
            em.enabled = true;
            em.emit_rate = r;
            world.set_typed_component(id, PARTICLE_EMITTER, em);
            Ok(format!("GPU particles emit_rate = {r:.1}/s"))
        }
        ["count", cap] => {
            let n: u32 = cap
                .parse()
                .context("particles count expects u32 capacity")?;
            ensure!(
                (MIN_PARTICLE_CAPACITY..=MAX_PARTICLE_CAPACITY).contains(&n),
                "particles count must be in [{MIN_PARTICLE_CAPACITY}, {MAX_PARTICLE_CAPACITY}]"
            );
            let world = Arc::make_mut(&mut engine.world);
            let (id, mut em) = ensure_emitter(world, engine.camera.target)?;
            em.max_particles = n;
            em.reset_revision = em.reset_revision.wrapping_add(1);
            world.set_typed_component(id, PARTICLE_EMITTER, em);
            Ok(format!("GPU particles capacity = {n}"))
        }
        ["clear"] => {
            let world = Arc::make_mut(&mut engine.world);
            let (id, mut em) = ensure_emitter(world, engine.camera.target)?;
            em.reset_revision = em.reset_revision.wrapping_add(1);
            world.set_typed_component(id, PARTICLE_EMITTER, em);
            Ok("GPU particles cleared".into())
        }
        ["on"] | ["off"] => {
            let enabled = args[0] == "on";
            let world = Arc::make_mut(&mut engine.world);
            let (id, mut em) = ensure_emitter(world, engine.camera.target)?;
            em.enabled = enabled;
            world.set_typed_component(id, PARTICLE_EMITTER, em);
            Ok(format!(
                "GPU particles {}",
                if enabled { "enabled" } else { "disabled" }
            ))
        }
        _ => bail!(
            "particles status | preset fireflies/sparks/embers/snow/fountain | burst N | rate R | count N | clear | on/off"
        ),
    }
}
