//! Diffuse screen probes and the two-bounce world radiance cache from GI-1.2.
//! Separate RDG passes make cache publication and one-frame feedback explicit.
mod trace;
use crate::render::FrameGraph;
use crate::render::Snapshot;
use crate::render::accel::RayScene;
use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader},
    render::{
        Atlas, accel,
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
    },
};
use Access::{ComputeRead as R, ComputeReadWrite as RW, ComputeWrite as W};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::hash::{DefaultHasher, Hash, Hasher};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DiffuseGi {
    #[default]
    Direct,
    Single,
    Multi,
    Uncached,
}

/// Independent scene component key configuring diffuse GI without `lab.restir`.
pub const SETTING: &str = "engine.lighting.gi";

/// Independent scene-authored diffuse GI settings for `engine.lighting.gi`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffuseGiSettings {
    #[serde(default)]
    pub mode: DiffuseGi,
    #[serde(default)]
    pub gi_revision: u64,
}

pub fn decode_settings(raw: &serde_json::Value) -> Result<DiffuseGiSettings> {
    Ok(DiffuseGiSettings::deserialize(raw)?)
}

macro_rules! shader {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/gi12_", $name, ".comp.spv"))
    };
}

/// Pluggable global-illumination algorithm interface publishing [`super::Signal::IndirectDiffuse`].
///
/// Alternative GI pipelines (e.g., GI-1.2 screen probes + world radiance cache,
/// DDGI, ReSTIR GI, or voxel cone tracing) implement this trait and plug directly
/// into the RDG lighting DAG without touching callers or material shaders.
pub trait GlobalIlluminationAlgorithm: RenderAlgorithm {
    fn mode(&self) -> DiffuseGi;
    fn uses_shadow_rays_for(&self, _s: &Snapshot) -> bool {
        self.mode() != DiffuseGi::Direct
    }
    fn needs_motion(&self, _s: &Snapshot) -> bool {
        matches!(self.mode(), DiffuseGi::Single | DiffuseGi::Multi)
    }
    fn stage<'a>(&'a self, s: &'a Snapshot) -> super::AddLight<'a>;
    fn stage_for<'a>(&'a self, s: &'a Snapshot) -> Result<Option<super::AddLight<'a>>> {
        Ok(Some(self.stage(s)))
    }
}

/// GI-1.2 screen-probe + two-bounce world radiance hash cache algorithm.
#[derive(Clone, Copy, Debug)]
pub struct Gi12ScreenProbeGi {
    pub mode: DiffuseGi,
}

impl Gi12ScreenProbeGi {
    pub const fn new(mode: DiffuseGi) -> Self {
        Self { mode }
    }
}

impl RenderAlgorithm for Gi12ScreenProbeGi {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: match self.mode {
                DiffuseGi::Direct => "gi.disabled",
                DiffuseGi::Single => "gi.gi12.single_bounce",
                DiffuseGi::Multi => "gi.gi12.multi_bounce",
                DiffuseGi::Uncached => "gi.gi12.uncached",
            },
            label: match self.mode {
                DiffuseGi::Direct => "Disabled Diffuse GI",
                DiffuseGi::Single => "GI-1.2 Screen Probes (Single Bounce)",
                DiffuseGi::Multi => "GI-1.2 Screen Probes + World Cache (Multi Bounce)",
                DiffuseGi::Uncached => "GI-1.2 Uncached Screen Probes",
            },
            module: RenderModuleKind::GlobalIllumination,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        if self.mode == DiffuseGi::Direct {
            return;
        }
        shaders.extend([
            Shader::Compute(shader!("clear")),
            Shader::Compute(shader!("trace")),
            Shader::Compute(shader!("inline")),
            Shader::Compute(shader!("cache")),
            Shader::Compute(shader!("probe")),
            Shader::Compute(shader!("uncached")),
            Shader::Compute(shader!("resolve")),
            Shader::Compute(shader!("store")),
            Shader::RayTracing(
                include_bytes!(concat!(env!("OUT_DIR"), "/gi12_proxy.rgen.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/gi12_hit.rmiss.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/gi12_hit.rchit.spv")),
            ),
            Shader::ClusterRays(
                include_bytes!(concat!(env!("OUT_DIR"), "/gi12_mega.rgen.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/gi12_hit.rmiss.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/mega_gi.rahit.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/gi12_cluster.rchit.spv")),
            ),
        ]);
    }
}

impl GlobalIlluminationAlgorithm for Gi12ScreenProbeGi {
    fn mode(&self) -> DiffuseGi {
        self.mode
    }

    fn stage<'a>(&'a self, s: &'a Snapshot) -> super::AddLight<'a> {
        stage(s, self.mode)
    }
}

/// Neutral disabled GI implementation publishing zeroed indirect diffuse irradiance.
#[derive(Default)]
pub struct DisabledGi;

impl RenderAlgorithm for DisabledGi {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "gi.disabled",
            label: "Disabled Diffuse GI",
            module: RenderModuleKind::GlobalIllumination,
        }
    }
}

impl GlobalIlluminationAlgorithm for DisabledGi {
    fn mode(&self) -> DiffuseGi {
        DiffuseGi::Direct
    }

    fn stage<'a>(&'a self, _s: &'a Snapshot) -> super::AddLight<'a> {
        use super::{AddLight, Contribution, Signal};
        AddLight::new(
            "Disabled indirect diffuse",
            &[],
            Signal::IndirectDiffuse,
            |g, _, _| {
                Ok(Contribution::IndirectDiffuse(
                    g.input("Disabled indirect diffuse", vec![0; 16]),
                ))
            },
        )
    }
}

/// Construct the concrete [`GlobalIlluminationAlgorithm`] for a requested [`DiffuseGi`] mode.
pub fn algorithm(mode: DiffuseGi) -> Box<dyn GlobalIlluminationAlgorithm> {
    match mode {
        DiffuseGi::Direct => Box::new(DisabledGi),
        other => Box::new(Gi12ScreenProbeGi::new(other)),
    }
}

struct Inputs<'a> {
    pub scene: &'a RayScene,
    pub raster: [Resource; 3],
    pub surface: Resource,
    pub surface_hits: Resource,
    pub config: Resource,
    pub lights: Resource,
    pub history: Resource,
    pub old_pixels: Resource,
}
#[cfg(test)]
mod tests;

const CELLS: u32 = 131072;
fn dispatch(
    g: &mut FrameGraph,
    name: &str,
    shader: &'static [u8],
    bindings: Vec<(Resource, Access)>,
    groups: [u32; 3],
) {
    g.pass_in(
        PassPhase::Lighting,
        name,
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(shader),
                bindings,
                push: Vec::new(),
            },
            groups,
        },
    );
}
pub fn stage(s: &Snapshot, mode: DiffuseGi) -> super::AddLight<'_> {
    match mode {
        DiffuseGi::Direct => DisabledGi.stage(s),
        other => {
            use super::{AddLight, Contribution, Signal};
            AddLight::new(
                "Diffuse GI",
                &[Signal::Surfaces],
                Signal::IndirectDiffuse,
                move |g, _, products| {
                    let scene = products.surfaces()?;
                    let inputs = Inputs {
                        scene: scene.material_hits.as_ref().unwrap_or(&scene.occluders),
                        raster: scene.raster,
                        surface: scene.current,
                        surface_hits: scene.surface_hits,
                        config: scene.config,
                        lights: scene.lights,
                        history: scene.clock,
                        old_pixels: scene.indices,
                    };
                    Ok(Contribution::IndirectDiffuse(build(
                        g,
                        s,
                        other,
                        scene.history_key,
                        inputs,
                    )?))
                },
            )
        }
    }
}

fn build(
    g: &mut FrameGraph,
    s: &Snapshot,
    mode: DiffuseGi,
    key: u64,
    i: Inputs,
) -> Result<Resource> {
    let [w, h] = g.extent;
    let tiles = [w.div_ceil(8), h.div_ceil(8), 1];
    let probes = tiles[0] * tiles[1];
    let (materials, signature) = Atlas::gi_hit_table(&s.scene, g)?;
    let atlas = g
        .material
        .material_atlas
        .expect("scene atlas registered before lighting");
    let paths = accel::buffer(g, "GI-1.2 diffuse paths", probes as usize * 8 * 96);
    let current = accel::buffer(g, "GI-1.2 current probes", probes as usize * 48);
    let probe_groups = [probes.div_ceil(64), 1, 1];
    if mode == DiffuseGi::Uncached {
        // The common ray-pipeline ABI has two cache slots. This mode never reads
        // or writes them, and allocates no world grid, scratch grid or probe history.
        let cache = g.input("Unused world cell", vec![0; 112]);
        let scratch = g.input("Unused world sample", vec![0; 48]);
        trace(g, &i, [materials, atlas], [cache, scratch, paths], tiles)?;
        dispatch(
            g,
            "Uncached GI: average first-hit radiance",
            shader!("uncached"),
            vec![(i.surface, R), (paths, R), (current, W)],
            probe_groups,
        );
        return Ok(resolve(g, &i, current, tiles));
    }
    let mut history = |name: &str, bytes: usize| {
        let mut hash = DefaultHasher::new();
        (name, key, signature, mode).hash(&mut hash);
        g.history_buffer(name, hash.finish(), bytes)
    };
    let cache = history("GI-1.2 world radiance cells", CELLS as usize * 112);
    let old = history("GI-1.2 reprojected probes", probes as usize * 48);
    let scratch = accel::buffer(g, "GI-1.2 world samples", CELLS as usize * 48);
    let cells = [CELLS.div_ceil(64), 1, 1];
    dispatch(
        g,
        "GI-1.2 clear samples and expire stale cells",
        shader!("clear"),
        vec![(cache, RW), (scratch, W), (i.history, R)],
        cells,
    );
    trace(g, &i, [materials, atlas], [cache, scratch, paths], tiles)?;
    dispatch(
        g,
        "GI-1.2 resolve direct and delayed second bounce",
        shader!("cache"),
        vec![(cache, RW), (scratch, R), (i.history, R), (paths, R)],
        cells,
    );
    dispatch(
        g,
        "GI-1.2 integrate probes and transfer second hits",
        shader!("probe"),
        vec![
            (i.config, R),
            (i.surface, R),
            (paths, R),
            (cache, RW),
            (i.old_pixels, R),
            (old, R),
            (current, W),
        ],
        probe_groups,
    );
    dispatch(
        g,
        "GI-1.2 store probe history",
        shader!("store"),
        vec![(current, R), (old, W)],
        probe_groups,
    );
    Ok(resolve(g, &i, current, tiles))
}

fn trace(
    g: &mut FrameGraph,
    i: &Inputs,
    [materials, atlas]: [Resource; 2],
    [cache, scratch, paths]: [Resource; 3],
    tiles: [u32; 3],
) -> Result<()> {
    let mut trace_inputs = vec![
        (i.surface, R),
        (i.lights, R),
        (i.config, R),
        (i.history, R),
        (materials, R),
    ];
    trace_inputs.extend(
        trace::probe_inputs(i.scene, atlas)?
            .into_iter()
            .map(|r| (r, R)),
    );
    trace_inputs.extend([(cache, RW), (scratch, RW), (paths, W)]);
    if let RayScene::Hardware(native) = i.scene {
        if native.inline_queries {
            trace_inputs.push((i.surface_hits, R));
            g.pass_in(
                crate::rdg::PassPhase::Lighting,
                "GI-1.2 trace inline probe paths",
                native.inline(tiles, shader!("inline"), trace_inputs),
            );
        } else {
            let bindings = trace_inputs
                .into_iter()
                .map(|(r, a)| {
                    (
                        r,
                        match a {
                            R => Access::RayRead,
                            W => Access::RayWrite,
                            RW => Access::RayReadWrite,
                            _ => unreachable!(),
                        },
                    )
                })
                .collect();
            trace::trace_probes(
                native,
                g,
                [tiles[0] * 8, tiles[1]],
                bindings,
                i.raster,
                i.surface_hits,
            );
        }
    } else {
        trace_inputs.push((i.surface_hits, R));
        dispatch(
            g,
            "GI-1.2 trace diffuse probe paths",
            shader!("trace"),
            trace_inputs,
            tiles,
        );
    }
    Ok(())
}

fn resolve(g: &mut FrameGraph, i: &Inputs, current: Resource, tiles: [u32; 3]) -> Resource {
    let [w, h] = g.extent;
    let result = accel::buffer(g, "GI-1.2 indirect diffuse", w as usize * h as usize * 16);
    dispatch(
        g,
        "GI-1.2 interpolate indirect diffuse",
        shader!("resolve"),
        vec![(i.config, R), (i.surface, R), (current, R), (result, W)],
        tiles,
    );
    result
}
