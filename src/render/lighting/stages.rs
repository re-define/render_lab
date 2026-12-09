//! Validate lighting dependencies before emitting geometry, allocation or dispatch work.
use super::{Backdrop, FrameGraph, MaterialPrograms, ResolveInputs, Resource};
use crate::render::LightingInput;
use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Shader},
    render::accel::RayScene,
};
use anyhow::{Context, Result, bail, ensure};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    Surfaces,
    ShadowMask,
    RawDirect,
    Direct,
    RawIndirectDiffuse,
    IndirectDiffuse,
    Environment,
}

impl LightingInput {
    fn producer(self) -> Option<Signal> {
        Some(match self {
            Self::Environment | Self::EnvironmentControls => Signal::Environment,
            Self::Direct | Self::DirectControls => Signal::Direct,
            Self::IndirectDiffuse => Signal::IndirectDiffuse,
            Self::ShadowMask => Signal::ShadowMask,
            Self::SceneLights => return None,
        })
    }
}

/// Generic visible-surface reconstruction handles shared across lighting stages,
/// decoupled from ReSTIR-specific temporal reservoir history and controls.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceView {
    pub current: Resource,
    pub surface_hits: Resource,
    pub motion: Resource,
    pub depth: Resource,
    pub raster: [Resource; 3],
}

/// Shared per-pixel receiver data and geometry for shadow and material-hit queries.
pub struct SurfaceLighting {
    pub current: Resource,
    pub surface_hits: Resource,
    pub materials: Resource,
    pub config: Resource,
    pub lights: Resource,
    pub alias_table: Resource,
    pub unbounded_alias_table: Resource,
    pub light_grid_cell_size: f32,
    pub light_count: u32,
    pub separate_sun_sigma: bool,
    pub clock: Resource,
    pub frame_clock: u32,
    pub view_id: crate::rdg::ViewId,
    pub history: Resource,
    pub indices: Resource,
    pub motion: Resource,
    pub depth: Resource,
    pub raster: [Resource; 3],
    pub occluders: RayScene,
    pub material_hits: Option<RayScene>,
    pub direct_history_key: u64,
    pub history_key: u64,
}
impl SurfaceLighting {
    pub fn view(&self) -> SurfaceView {
        SurfaceView {
            current: self.current,
            surface_hits: self.surface_hits,
            motion: self.motion,
            depth: self.depth,
            raster: self.raster,
        }
    }

    pub fn denoise_surface(&self) -> crate::render::denoise::DenoiseSurface {
        crate::render::denoise::DenoiseSurface {
            current: self.current,
            materials: self.materials,
            config: self.config,
            lights: self.lights,
            motion: self.motion,
            depth: self.depth,
            clock: self.clock,
            frame_clock: self.frame_clock,
            view_id: self.view_id,
            direct_history_key: self.direct_history_key,
            indirect_history_key: self.history_key,
        }
    }
}
/// Radiance and selected/initial candidate reservoirs produced by the direct estimator.
#[derive(Clone, Copy)]
pub struct Samples {
    pub raw: Resource,
    pub initial: Resource,
    pub sun_shadow: Option<Resource>,
}

pub enum Contribution {
    Surfaces(Box<SurfaceLighting>),
    ShadowMask(Resource),
    RawDirect(Samples),
    Direct(Resource, Resource),
    RawIndirectDiffuse(Resource),
    IndirectDiffuse(Resource),
    Environment((Resource, Resource), Option<Backdrop>),
}

type Build<'a> =
    Box<dyn FnOnce(&mut FrameGraph, ResolveInputs, Reads<'_>) -> Result<Contribution> + 'a>;
pub struct AddLight<'a> {
    name: &'static str,
    inputs: &'static [Signal],
    output: Signal,
    build: Build<'a>,
}
impl<'a> AddLight<'a> {
    pub fn new(
        name: &'static str,
        inputs: &'static [Signal],
        output: Signal,
        build: impl FnOnce(&mut FrameGraph, ResolveInputs, Reads<'_>) -> Result<Contribution> + 'a,
    ) -> Self {
        Self {
            name,
            inputs,
            output,
            build: Box::new(build),
        }
    }

    pub(in crate::render) fn inputs(&self) -> &'static [Signal] {
        self.inputs
    }

    pub(in crate::render) fn output(&self) -> Signal {
        self.output
    }
}

pub(in crate::render) fn order<'a>(
    mut stages: Vec<AddLight<'a>>,
    materials: &MaterialPrograms,
) -> Result<Vec<AddLight<'a>>> {
    for (i, stage) in stages.iter().enumerate() {
        if let Some(other) = stages[..i]
            .iter()
            .find(|other| other.output == stage.output)
        {
            bail!(
                "lighting stages '{}' and '{}' both produce {:?}",
                other.name,
                stage.name,
                stage.output
            );
        }
        for input in stage.inputs {
            ensure!(
                stages.iter().any(|s| s.output == *input),
                "{} requires a producer for {input:?}",
                stage.name
            );
        }
    }
    for (_, name, inputs) in materials.lighting() {
        for input in inputs {
            ensure!(
                input
                    .producer()
                    .is_none_or(|signal| stages.iter().any(|s| s.output == signal)),
                "{name} requires a producer for {input:?}"
            );
        }
    }
    let mut sorted: Vec<AddLight<'a>> = Vec::with_capacity(stages.len());
    while !stages.is_empty() {
        let ready = stages.iter().position(|s| {
            s.inputs
                .iter()
                .all(|input| sorted.iter().any(|done| done.output == *input))
        });
        let Some(ready) = ready else {
            bail!(
                "cyclic lighting stages: {}",
                stages.iter().map(|s| s.name).collect::<Vec<_>>().join(", ")
            );
        };
        sorted.push(stages.remove(ready));
    }
    Ok(sorted)
}

#[derive(Default)]
pub struct Products {
    pub(super) scene_lights: Option<Resource>,
    surfaces: Option<Box<SurfaceLighting>>,
    pub(super) shadow_mask: Option<Resource>,
    raw: Option<Samples>,
    pub(super) direct: Option<(Resource, Resource)>,
    raw_indirect: Option<Resource>,
    pub(super) indirect: Option<Resource>,
    pub(super) environment: Option<super::Environment>,
}
pub struct Reads<'a> {
    products: &'a Products,
    declared: &'static [Signal],
}
impl Reads<'_> {
    pub fn samples(&self) -> Result<&Samples> {
        ensure!(
            self.declared.contains(&Signal::RawDirect),
            "undeclared lighting input RawDirect"
        );
        self.products
            .raw
            .as_ref()
            .context("missing raw direct-light samples")
    }
    pub fn surfaces(&self) -> Result<&SurfaceLighting> {
        ensure!(
            self.declared.contains(&Signal::Surfaces),
            "undeclared lighting input Surfaces"
        );
        self.products
            .surfaces
            .as_deref()
            .context("missing reconstructed lighting surfaces")
    }
    pub fn shadow_mask(&self) -> Result<Resource> {
        ensure!(
            self.declared.contains(&Signal::ShadowMask),
            "undeclared lighting input ShadowMask"
        );
        self.products
            .shadow_mask
            .context("missing pre-shading shadow mask")
    }
    pub fn raw_indirect(&self) -> Result<Resource> {
        ensure!(
            self.declared.contains(&Signal::RawIndirectDiffuse),
            "undeclared lighting input RawIndirectDiffuse"
        );
        self.products
            .raw_indirect
            .context("missing raw indirect diffuse irradiance")
    }
}
impl Products {
    pub(super) fn seed_shadow_mask(&mut self, mask: Resource) {
        self.shadow_mask.get_or_insert(mask);
    }

    pub(super) fn material_input(&self, input: LightingInput) -> Option<Resource> {
        match input {
            LightingInput::Environment => self.environment.map(|((data, _), _)| data),
            LightingInput::EnvironmentControls => {
                self.environment.map(|((_, controls), _)| controls)
            }
            LightingInput::Direct => self.direct.map(|(data, _)| data),
            LightingInput::DirectControls => self.direct.map(|(_, controls)| controls),
            LightingInput::IndirectDiffuse => self.indirect,
            LightingInput::SceneLights => self.scene_lights,
            LightingInput::ShadowMask => self.shadow_mask,
        }
    }
    pub(super) fn run(
        &mut self,
        stage: AddLight<'_>,
        graph: &mut FrameGraph,
        inputs: ResolveInputs,
    ) -> Result<()> {
        let output = (stage.build)(
            graph,
            inputs,
            Reads {
                products: self,
                declared: stage.inputs,
            },
        )?;
        match (stage.output, output) {
            (Signal::Surfaces, Contribution::Surfaces(scene)) => {
                graph
                    .blackboard
                    .publish::<crate::render::pipeline::SurfaceViewSlot>(scene.view());
                self.surfaces = Some(scene);
            }
            (Signal::ShadowMask, Contribution::ShadowMask(mask)) => {
                if let Some(existing) = self.shadow_mask {
                    let extent = graph.extent;
                    super::shadows::interface::combine_shadow_masks(graph, existing, mask, extent);
                } else {
                    graph
                        .blackboard
                        .publish::<crate::render::pipeline::ShadowMaskSlot>(mask);
                    self.shadow_mask = Some(mask);
                }
            }
            (Signal::RawDirect, Contribution::RawDirect(samples)) => self.raw = Some(samples),
            (Signal::Direct, Contribution::Direct(r, c)) => self.direct = Some((r, c)),
            (Signal::RawIndirectDiffuse, Contribution::RawIndirectDiffuse(r)) => {
                self.raw_indirect = Some(r)
            }
            (Signal::IndirectDiffuse, Contribution::IndirectDiffuse(r)) => self.indirect = Some(r),
            (Signal::Environment, Contribution::Environment(r, b)) => {
                self.environment = Some((r, b))
            }
            _ => bail!(
                "{} did not publish its declared {:?} output",
                stage.name,
                stage.output
            ),
        }
        Ok(())
    }
}

pub fn pixel_buffer(g: &mut FrameGraph, name: &str, stride: usize) -> Resource {
    let [w, h] = g.extent;
    g.local_buffer(name, w as usize * h as usize * stride)
}

pub fn pass(
    g: &mut FrameGraph,
    phase: PassPhase,
    name: &str,
    shader: &'static [u8],
    bindings: Vec<(Resource, Access)>,
    push: Vec<u8>,
) {
    let [w, h] = g.extent;
    g.pass_in(
        phase,
        name,
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(shader),
                bindings,
                push,
            },
            groups: [w.div_ceil(8), h.div_ceil(8), 1],
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    fn stage(name: &'static str, inputs: &'static [Signal], out: Signal) -> AddLight<'static> {
        AddLight::new(name, inputs, out, |_, _, _| {
            unreachable!("validation executes no passes")
        })
    }
    #[test]
    fn resolves_registered_stages_and_rejects_invalid_graphs() {
        use Signal::*;
        let order = |s| super::order(s, &MaterialPrograms::default());
        let error = |s| order(s).err().expect("must fail").to_string();
        assert!(
            error(vec![stage("a", &[], Direct), stage("b", &[], Direct)])
                .contains("both produce Direct")
        );
        assert!(
            error(vec![stage("a", &[RawDirect], Direct)])
                .contains("requires a producer for RawDirect")
        );
        assert!(
            error(vec![
                stage("a", &[RawDirect], Direct),
                stage("b", &[Direct], RawDirect)
            ])
            .contains("cyclic")
        );
        let sorted = order(vec![
            stage("filter", &[RawDirect], Direct),
            stage("probes", &[], IndirectDiffuse),
            stage("sample", &[ShadowMask], RawDirect),
            stage("shadow_mask", &[], ShadowMask),
        ])
        .unwrap();
        assert_eq!(
            sorted.iter().map(|s| s.name).collect::<Vec<_>>(),
            ["probes", "shadow_mask", "sample", "filter"]
        );
    }
}
