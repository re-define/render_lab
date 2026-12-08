//! GPU compute-driven particle system integrated with RDG and [`ParticleAlgorithm`].
//!
//! Pipeline architecture (4 Slang compute passes, zero CPU per-particle loops):
//! 1. `particle_simulate.comp` — advances active particles in double-buffered
//!    RDG history storage (gravity, wind, 3D curl-noise turbulence, drag,
//!    floating-origin rebase, optional reverse-Z depth-buffer collision bounce)
//!    and compacts survivors.
//! 2. `particle_emit.comp` — GPU PCG-seeded spawning for all active emitters
//!    (Point / Sphere / Box / Cone shapes, velocity spread, HDR color curves).
//! 3. `particle_bin.comp` — publishes live particle count, frustum-culls and
//!    projects billboards / velocity-stretched streaks, and bins particle indices
//!    into 16x16 screen tiles.
//! 4. `particle_shade.comp` — per-tile depth-tested soft-particle additive &
//!    alpha HDR composition directly into linear scene radiance before TAA/DLSS
//!    and tone mapping.

pub mod settings;
#[cfg(test)]
mod tests;

pub use settings::{
    DEFAULT_PARTICLE_CAPACITY, EmitterShape, ExtractedEmitter, ExtractedParticles,
    MAX_PARTICLE_CAPACITY, MIN_PARTICLE_CAPACITY, PARTICLE_EMITTER, ParticleBlend, ParticleEmitter,
    ParticlePreset, SNAPSHOT,
};

use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Shader},
    render::{
        FrameGraph, SceneLayers, Snapshot,
        pipeline::modules::{
            AlgorithmMeta, DepthSlot, HdrColorSlot, ParticleAlgorithm, ParticleStatsSlot,
            RenderAlgorithm, RenderModuleKind,
        },
        spirv,
    },
    scene::Id,
};
use Access::{ComputeRead as R, ComputeReadWrite as RW, ComputeSample as S, ComputeWrite as W};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::{
    collections::{HashMap, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    sync::{Arc, Mutex},
};

const PARTICLE_STRIDE_BYTES: usize = 80;
const PROJECTED_STRIDE_BYTES: usize = 64;
const TILE_SIZE: u32 = 16;
const MAX_PER_TILE: u32 = 128;
const FLAG_ALPHA_BLEND: u32 = 1;
const FLAG_DEPTH_COLLIDE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuEmitterDesc {
    origin_shape: [f32; 4],
    shape_params: [f32; 4],
    direction_speed: [f32; 4],
    speed_life: [f32; 4],
    gravity_turb: [f32; 4],
    turb_wind_size: [f32; 4],
    color_start: [f32; 4],
    color_end: [f32; 4],
    render_params: [f32; 4],
    spawn_counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuFrameParams {
    view_proj: [f32; 16],
    inv_view_proj: [f32; 16],
    camera_pos_dt: [f32; 4],
    camera_right_time: [f32; 4],
    camera_up_near: [f32; 4],
    rebase_shift_far: [f32; 4],
    wind_soft: [f32; 4],
    dims: [u32; 4],
    counts: [u32; 4],
    flags: [u32; 4],
}

#[derive(Clone)]
struct CachedStep {
    frame_index: u64,
    elapsed_time: f32,
    dt: f32,
    rebase_shift: Vec3,
    needs_reset: bool,
    gpu_emitters: Vec<GpuEmitterDesc>,
    total_spawn: u32,
}

#[derive(Default)]
struct SimulationClock {
    frame_index: u64,
    elapsed_time: f32,
    last_capacity: u32,
    last_region_origin: Option<[i64; 2]>,
    last_world_time: Option<f64>,
    last_step: Option<CachedStep>,
    spawn_carry: HashMap<Id, f32>,
    last_burst_rev: HashMap<Id, u64>,
    last_reset_rev: HashMap<Id, u64>,
}

/// Default GPU compute particle algorithm implementing [`ParticleAlgorithm`].
///
/// Simulation state is shared per `world_epoch` (with power-of-two capacity bucketing so adding
/// or removing emitters does not wipe existing live particles) and idempotent across duplicate
/// builds or secondary views rendered at the same `world_time`.
#[derive(Default)]
pub struct GpuComputeParticleAlgorithm {
    worlds: Mutex<HashMap<u64, SimulationClock>>,
}

impl GpuComputeParticleAlgorithm {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Construct the engine's default pluggable [`ParticleAlgorithm`].
pub fn default_algorithm() -> Arc<dyn ParticleAlgorithm> {
    Arc::new(GpuComputeParticleAlgorithm::new())
}

pub(in crate::render) fn prewarm(shaders: &mut Vec<Shader>) {
    shaders.extend([
        Shader::Compute(spirv!("particle_simulate.comp")),
        Shader::Compute(spirv!("particle_emit.comp")),
        Shader::Compute(spirv!("particle_bin.comp")),
        Shader::Compute(spirv!("particle_shade.comp")),
    ]);
}

impl RenderAlgorithm for GpuComputeParticleAlgorithm {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "particles.gpu_compute",
            label: "GPU Compute Tiled Particle System",
            module: RenderModuleKind::Particles,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        prewarm(shaders);
    }
}

impl ParticleAlgorithm for GpuComputeParticleAlgorithm {
    fn render_particles(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        layers: SceneLayers,
    ) -> Result<()> {
        let Some(extracted) = s.scene.derived::<ExtractedParticles>(PARTICLE_EMITTER) else {
            return Ok(());
        };
        if extracted.emitters.is_empty() {
            return Ok(());
        }

        let raw_capacity: u32 = extracted
            .emitters
            .iter()
            .map(|e| e.config.max_particles)
            .sum::<u32>()
            .clamp(MIN_PARTICLE_CAPACITY, MAX_PARTICLE_CAPACITY);
        let capacity = raw_capacity
            .checked_next_power_of_two()
            .unwrap_or(MAX_PARTICLE_CAPACITY)
            .clamp(MIN_PARTICLE_CAPACITY, MAX_PARTICLE_CAPACITY);

        let mut worlds = self.worlds.lock().unwrap_or_else(|e| e.into_inner());
        // Drop stale epochs when the world changes to bound memory.
        if worlds.len() > 8 {
            worlds.retain(|&epoch, _| epoch == s.world_epoch);
        }
        let clock = worlds.entry(s.world_epoch).or_default();
        // Secondary views at the same `world_time` render the shared world particle state
        // read-only without advancing simulation or consuming spawn carry a second time.
        let same_timestamp = s.world_time > 0.0 && clock.last_world_time == Some(s.world_time);
        let simulate_this_pass = s.view_id.is_primary() || clock.last_step.is_none();
        let step = if same_timestamp
            && let Some(cached) = &clock.last_step
            && clock.last_capacity == capacity
        {
            cached.clone()
        } else if !simulate_this_pass
            && let Some(cached) = &clock.last_step
            && clock.last_capacity == capacity
        {
            cached.clone()
        } else {
            let mut needs_reset = clock.last_capacity != capacity;
            if needs_reset {
                clock.last_capacity = capacity;
                clock.spawn_carry.clear();
            }

            let dt = extracted
                .emitters
                .iter()
                .map(|e| e.config.fixed_dt)
                .find(|&v| v > 0.0 && v.is_finite())
                .unwrap_or(s.delta_time)
                .clamp(0.0, 0.1);

            let rebase_shift = match clock.last_region_origin {
                Some(prev) if prev != s.region_origin => {
                    crate::scene::regions::cell_offset(prev, s.region_origin)
                }
                _ => Vec3::ZERO,
            };
            clock.last_region_origin = Some(s.region_origin);

            let frame_index = clock.frame_index;
            clock.frame_index = clock.frame_index.wrapping_add(1);
            clock.elapsed_time += dt;
            let elapsed_time = clock.elapsed_time;

            // Prune removed emitter tracking entries without resetting surviving emitters.
            clock
                .spawn_carry
                .retain(|id, _| extracted.emitters.iter().any(|e| e.id == *id));
            clock
                .last_burst_rev
                .retain(|id, _| extracted.emitters.iter().any(|e| e.id == *id));
            clock
                .last_reset_rev
                .retain(|id, _| extracted.emitters.iter().any(|e| e.id == *id));

            let mut gpu_emitters = Vec::with_capacity(extracted.emitters.len());
            let mut total_spawn: u32 = 0;

            for em in &extracted.emitters {
                let prev_reset = clock.last_reset_rev.insert(em.id, em.config.reset_revision);
                if prev_reset.is_some_and(|r| r != em.config.reset_revision) {
                    needs_reset = true;
                    clock.spawn_carry.insert(em.id, 0.0);
                }

                let carry = clock.spawn_carry.entry(em.id).or_insert(0.0);
                *carry += em.config.emit_rate * dt;
                let rate_spawn = carry.floor() as u32;
                *carry -= rate_spawn as f32;

                let mut burst_spawn = 0u32;
                let prev_burst = clock.last_burst_rev.get(&em.id).copied();
                if em.config.burst > 0
                    && (prev_burst.is_none() || prev_burst != Some(em.config.burst_revision))
                {
                    burst_spawn = em.config.burst;
                    clock.last_burst_rev.insert(em.id, em.config.burst_revision);
                }

                let spawn_count = rate_spawn
                    .saturating_add(burst_spawn)
                    .min(capacity.saturating_sub(total_spawn));

                let (shape_kind, shape_params): (u32, [f32; 3]) = match em.config.shape {
                    EmitterShape::Point => (0, [0.0; 3]),
                    EmitterShape::Sphere { radius } => (1, [radius.max(0.0), 0.0, 0.0]),
                    EmitterShape::Box { half_extents } => (
                        2,
                        [
                            half_extents[0].max(0.0),
                            half_extents[1].max(0.0),
                            half_extents[2].max(0.0),
                        ],
                    ),
                    EmitterShape::Cone { radius, angle_deg } => {
                        (3, [radius.max(0.0), angle_deg.to_radians().max(0.0), 0.0])
                    }
                };
                let mut flags = 0u32;
                if em.config.blend == ParticleBlend::Alpha {
                    flags |= FLAG_ALPHA_BLEND;
                }
                if em.config.depth_collision {
                    flags |= FLAG_DEPTH_COLLIDE;
                }
                let seed = ((em.id as u32) ^ ((em.id >> 32) as u32)).wrapping_mul(0x9E37_79B9);

                gpu_emitters.push(GpuEmitterDesc {
                    origin_shape: [
                        em.world_origin.x,
                        em.world_origin.y,
                        em.world_origin.z,
                        f32::from_bits(shape_kind),
                    ],
                    shape_params: [
                        shape_params[0],
                        shape_params[1],
                        shape_params[2],
                        em.config.spread,
                    ],
                    direction_speed: [
                        em.world_direction.x,
                        em.world_direction.y,
                        em.world_direction.z,
                        em.config.speed[0],
                    ],
                    speed_life: [
                        em.config.speed[1],
                        em.config.lifetime[0],
                        em.config.lifetime[1],
                        em.config.drag,
                    ],
                    gravity_turb: [
                        em.config.gravity[0],
                        em.config.gravity[1],
                        em.config.gravity[2],
                        em.config.turbulence_strength,
                    ],
                    turb_wind_size: [
                        em.config.turbulence_frequency,
                        em.config.wind_scale,
                        em.config.size_start,
                        em.config.size_end,
                    ],
                    color_start: em.config.color_start,
                    color_end: em.config.color_end,
                    render_params: [
                        em.config.velocity_stretch,
                        em.config.soft_depth_fade,
                        em.config.bounce,
                        f32::from_bits(flags),
                    ],
                    spawn_counts: [total_spawn, spawn_count, seed, 0],
                });
                total_spawn = total_spawn.saturating_add(spawn_count);
            }

            let step = CachedStep {
                frame_index,
                elapsed_time,
                dt,
                rebase_shift,
                needs_reset,
                gpu_emitters,
                total_spawn,
            };
            clock.last_world_time = (s.world_time > 0.0).then_some(s.world_time);
            clock.last_step = Some(step.clone());
            step
        };
        drop(worlds);

        let CachedStep {
            frame_index,
            elapsed_time,
            dt,
            rebase_shift,
            needs_reset,
            gpu_emitters,
            total_spawn,
        } = step;
        let run_simulation = s.view_id.is_primary() || !same_timestamp;

        // Key particle history strictly by (world_epoch, capacity) so adding/removing individual
        // emitters within the capacity bucket preserves all other live particles.
        let mut history_hasher = DefaultHasher::new();
        s.world_epoch.hash(&mut history_hasher);
        capacity.hash(&mut history_hasher);

        let depth = g
            .blackboard
            .get::<DepthSlot>()
            .copied()
            .unwrap_or(layers.depth);
        let hdr_color = g
            .blackboard
            .get::<HdrColorSlot>()
            .copied()
            .unwrap_or(layers.color);

        let [width, height] = s.extent;
        let tiles_x = width.div_ceil(TILE_SIZE);
        let tiles_y = height.div_ceil(TILE_SIZE);
        let tile_total = (tiles_x as usize) * (tiles_y as usize);

        let vp: Mat4 = s.view_projection();
        let inv_vp = vp.inverse();
        let eye = s.camera.eye();
        let right = s.camera.right();
        let forward = s.camera.forward();
        let up = right.cross(forward).normalize_or_zero();
        let near_plane = s.camera.near_plane();
        let far_plane = (s.camera.distance * 1000.0).max(near_plane + 1.0);

        let motion_slot = g
            .blackboard
            .get::<crate::render::pipeline::modules::MotionSlot>()
            .copied();
        let has_motion = motion_slot.is_some();
        let motion_buf =
            motion_slot.unwrap_or_else(|| g.input("Dummy particle motion", vec![0u8; 24]));
        let frame_params = GpuFrameParams {
            view_proj: vp.to_cols_array(),
            inv_view_proj: inv_vp.to_cols_array(),
            camera_pos_dt: [eye.x, eye.y, eye.z, dt],
            camera_right_time: [right.x, right.y, right.z, elapsed_time],
            camera_up_near: [up.x, up.y, up.z, near_plane],
            rebase_shift_far: [rebase_shift.x, rebase_shift.y, rebase_shift.z, far_plane],
            wind_soft: [1.2, 0.0, 0.4, 1.0],
            dims: [width, height, tiles_x, tiles_y],
            counts: [
                capacity,
                u32::try_from(gpu_emitters.len())?,
                total_spawn,
                frame_index as u32,
            ],
            flags: [
                u32::from(needs_reset),
                MAX_PER_TILE,
                u32::from(!run_simulation),
                u32::from(has_motion),
            ],
        };

        // Use resolution-independent geometry history so viewport resizes preserve live particles.
        let key_base = history_hasher.finish();
        let ping = (frame_index & 1) == 0;
        let state_bytes = (capacity as usize) * PARTICLE_STRIDE_BYTES;
        let buf_a = g.geometry_history(
            "GPU particles buffer A",
            key_base ^ 0x5041_5254_0000_0001,
            state_bytes,
        );
        let buf_b = g.geometry_history(
            "GPU particles buffer B",
            key_base ^ 0x5041_5254_0000_0002,
            state_bytes,
        );
        let (particles_src, particles_dst) = if ping { (buf_a, buf_b) } else { (buf_b, buf_a) };
        let history_state = g.geometry_history(
            "GPU particle history state",
            key_base ^ 0x5041_5254_0000_0003,
            16,
        );

        let params_buf = g.input(
            "Particle frame params",
            bytemuck::bytes_of(&frame_params).to_vec(),
        );
        let emitters_buf = g.input(
            "Particle emitter descriptors",
            bytemuck::cast_slice(&gpu_emitters).to_vec(),
        );
        let counters_buf = g.input("Particle frame counters", vec![0u8; 64]);
        g.prefer_local_buffer(counters_buf);
        let bin_indirect_buf = g.input(
            "Particle bin indirect",
            bytemuck::cast_slice(&[1u32, 1, 1, 0]).to_vec(),
        );
        g.prefer_local_buffer(bin_indirect_buf);
        let projected_buf = g.local_buffer(
            "Projected particles",
            (capacity as usize) * PROJECTED_STRIDE_BYTES,
        );
        let tile_counts_buf = g.input("Particle tile counts", vec![0u8; tile_total * 4]);
        g.prefer_local_buffer(tile_counts_buf);
        let tile_lists_buf = g.local_buffer(
            "Particle tile lists",
            tile_total * (MAX_PER_TILE as usize) * 4,
        );

        // Pass 1 & 2: Simulate existing particles + emit newly spawned particles (primary view only
        // when secondary views render the same world timestamp).
        let sim_groups = [capacity.div_ceil(64), 1, 1];
        if run_simulation {
            g.pass_in(
                PassPhase::Shade,
                "GPU particles: simulate",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(spirv!("particle_simulate.comp")),
                        bindings: vec![
                            (params_buf, R),
                            (emitters_buf, R),
                            (history_state, R),
                            (particles_src, R),
                            (depth, S),
                            (particles_dst, W),
                            (counters_buf, RW),
                            (bin_indirect_buf, RW),
                        ],
                        push: Vec::new(),
                    },
                    groups: sim_groups,
                },
            );

            if total_spawn > 0 {
                g.pass_in(
                    PassPhase::Shade,
                    "GPU particles: emit",
                    Op::Compute {
                        program: Dispatch {
                            shader: Shader::Compute(spirv!("particle_emit.comp")),
                            bindings: vec![
                                (params_buf, R),
                                (emitters_buf, R),
                                (particles_dst, RW),
                                (counters_buf, RW),
                                (bin_indirect_buf, RW),
                            ],
                            push: Vec::new(),
                        },
                        groups: [total_spawn.div_ceil(64), 1, 1],
                    },
                );
            }
        }

        // Pass 3: Publish active particle count + project & bin into 16x16 screen tiles.
        // Simulated views dispatch indirectly strictly over live particle workgroups.
        let bin_program = Dispatch {
            shader: Shader::Compute(spirv!("particle_bin.comp")),
            bindings: vec![
                (params_buf, R),
                (emitters_buf, R),
                (particles_dst, R),
                (counters_buf, RW),
                (history_state, RW),
                (projected_buf, W),
                (tile_counts_buf, RW),
                (tile_lists_buf, W),
            ],
            push: Vec::new(),
        };
        let bin_op = if run_simulation {
            Op::ComputeIndirect {
                program: bin_program,
                args: bin_indirect_buf,
                offset: 0,
            }
        } else {
            Op::Compute {
                program: bin_program,
                groups: sim_groups,
            }
        };
        g.pass_in(PassPhase::Shade, "GPU particles: project & bin", bin_op);

        // Pass 4: Per-tile depth-sorted soft-particle HDR composition (1 16x16 workgroup per tile).
        g.pass_in(
            PassPhase::Shade,
            "GPU particles: soft HDR shade",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(spirv!("particle_shade.comp")),
                    bindings: vec![
                        (params_buf, R),
                        (projected_buf, R),
                        (tile_counts_buf, R),
                        (tile_lists_buf, R),
                        (depth, S),
                        (hdr_color, RW),
                        (motion_buf, RW),
                    ],
                    push: Vec::new(),
                },
                groups: [tiles_x, tiles_y, 1],
            },
        );

        // Publish live GPU particle count into both RDG counters & FrameBlackboard.
        g.pass(
            "Count active GPU particles",
            Op::Counters {
                buffer: counters_buf,
                first: 1,
                labels: vec!["Active particles"],
            },
        );
        g.blackboard.publish::<ParticleStatsSlot>(counters_buf);
        Ok(())
    }
}
