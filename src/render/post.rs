//! The frame builder supplies typed inputs. A backend declares its own RDG passes.
use super::{Camera, RenderInstance, RenderScene, Snapshot, Technique};
use crate::render::FrameGraph;
use crate::render::pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind};
use crate::{rdg::Resource, scene::Id};
use anyhow::Result;
use std::sync::Arc;
mod ngx;
mod taa;
mod tone_map;
pub use ngx::DlssPostAlgorithm;
pub use taa::TaaPostAlgorithm;
pub use tone_map::AcesToneMapAlgorithm;

pub const POST_MODE: &str = "engine.post_mode";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Off,
    Taa,
    Dlss,
    Dlaa,
}

impl Mode {
    pub fn uses_ngx(self) -> bool {
        matches!(self, Self::Dlss | Self::Dlaa)
    }

    pub fn parse_setting(raw: &str) -> Result<Self> {
        match raw {
            "off" => Ok(Self::Off),
            "taa" => Ok(Self::Taa),
            "dlss" => Ok(Self::Dlss),
            "dlaa" => Ok(Self::Dlaa),
            other => {
                anyhow::bail!("unknown engine.post_mode {other:?} (expected off/taa/dlss/dlaa)")
            }
        }
    }
}

pub fn configured_mode(world: &crate::scene::World) -> Result<Option<Mode>> {
    let Some((_, val)) = world.first_raw_component(POST_MODE) else {
        return Ok(None);
    };
    let s = val
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("{POST_MODE} must be a string"))?;
    Mode::parse_setting(s).map(Some)
}

#[derive(Clone, Copy, Default)]
pub struct Settings {
    mode: Mode,
    view: DebugView,
    revision: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum DebugView {
    #[default]
    Off,
    Motion,
    Reprojection,
}

impl Settings {
    pub fn mode(self) -> Mode {
        self.mode
    }

    pub fn select(&mut self, mode: Mode) {
        if self.mode != mode {
            self.mode = mode;
            self.reset();
        }
    }

    pub fn reset(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn view(self) -> DebugView {
        self.view
    }

    pub fn select_view(&mut self, view: DebugView) {
        if self.view != view {
            self.view = view;
            self.reset();
        }
    }
}

pub enum Output {
    SceneRadiance(Resource),
    DisplayDebug(Resource),
}

pub struct Inputs {
    /// Linear RGBA32F at render resolution.
    pub color: Resource,
    pub depth: Resource,
    /// See motion.slang. Vectors are current to previous in unjittered render pixels.
    pub motion: Resource,
}

/// Pluggable temporal reconstruction / anti-aliasing / upscaling algorithm over RDG.
pub trait PostProcessAlgorithm: RenderAlgorithm {
    /// Returns true if this backend can resolve from render `extent` to a different `output_extent`.
    fn supports_upscaling(&self) -> bool {
        false
    }

    fn resolve(
        &self,
        graph: &mut FrameGraph,
        frame: &TemporalFrame,
        inputs: Inputs,
    ) -> Result<Output>;
}

/// Pluggable HDR-to-display tone-mapping algorithm over RDG.
pub trait ToneMapAlgorithm: RenderAlgorithm {
    fn apply(&self, graph: &mut FrameGraph, snapshot: &Snapshot, hdr_color: Resource) -> Resource;
}

/// Passthrough post-processing backend returning scene radiance unchanged.
#[derive(Default)]
pub struct PassthroughPostAlgorithm;

impl RenderAlgorithm for PassthroughPostAlgorithm {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "post.passthrough",
            label: "Passthrough Post-Process",
            module: RenderModuleKind::PostProcess,
        }
    }
}

impl PostProcessAlgorithm for PassthroughPostAlgorithm {
    fn resolve(
        &self,
        _graph: &mut FrameGraph,
        _frame: &TemporalFrame,
        inputs: Inputs,
    ) -> Result<Output> {
        Ok(Output::SceneRadiance(inputs.color))
    }
}

/// Construct the concrete [`PostProcessAlgorithm`] matching a configured [`Mode`].
pub fn algorithm(mode: Mode) -> Box<dyn PostProcessAlgorithm> {
    if mode.uses_ngx() {
        Box::new(DlssPostAlgorithm)
    } else if mode == Mode::Taa {
        Box::new(TaaPostAlgorithm)
    } else {
        Box::new(PassthroughPostAlgorithm)
    }
}

pub(crate) fn resolve(
    graph: &mut FrameGraph,
    frame: &TemporalFrame,
    inputs: Inputs,
) -> Result<Output> {
    if frame.mode.uses_ngx() {
        DlssPostAlgorithm.resolve(graph, frame, inputs)
    } else {
        TaaPostAlgorithm.resolve(graph, frame, inputs)
    }
}

pub struct TemporalFrame {
    view_id: crate::render::ViewId,
    regions: Arc<RegionHistory>,
    previous_regions: Option<Arc<RegionHistory>>,
    changed_region_assets: std::collections::BTreeSet<Id>,
    key: u64,
    color_generation: u64,
    history_slot: u64,
    pub jitter: [f32; 2],
    pub(crate) jitter_delta: [f32; 2],
    pub(super) output_extent: [u32; 2],
    mode: Mode,
    debug: DebugView,
    reset: bool,
    pub(crate) previous_camera: Camera,
    pub(crate) previous_scene: Option<Arc<RenderScene>>,
    stationary_camera: bool,
    moving: Vec<Id>,
}

impl TemporalFrame {
    #[cfg(test)]
    fn region_history(&self, id: Id, tag: Id) -> Result<super::motion::SurfaceHistory<'_>> {
        let location = self.regions.find(id, Some(tag)).unwrap();
        self.region_history_at(location)
    }

    /// Token of row zero in a shared immutable page. A replaced page
    /// resolves its prior model by placement identity using the regular handoff path.
    pub(super) fn region_page_tokens(&self, page: usize, tag: Id) -> Result<(u32, Option<u32>)> {
        let now = &self.regions;
        let token = super::motion::token(now.base + now.pages.offsets[page])?;
        super::motion::token(
            now.base + now.pages.offsets[page] + now.pages.owners[page].len() - 1,
        )?;
        let prior = match &self.previous_regions {
            None => Some(0),
            Some(_) if self.changed_region_assets.contains(&tag) => Some(0),
            Some(old) => {
                let owner = &now.pages.owners[page];
                let previous = if old
                    .pages
                    .owners
                    .get(page)
                    .is_some_and(|p| Arc::ptr_eq(p, owner))
                {
                    Some(page)
                } else {
                    old.pages
                        .positions
                        .get_or_init(|| {
                            old.pages
                                .owners
                                .iter()
                                .enumerate()
                                .map(|(i, p)| (Arc::as_ptr(p) as usize, i))
                                .collect()
                        })
                        .get(&(Arc::as_ptr(owner) as usize))
                        .copied()
                };
                previous
                    .map(|i| super::motion::token(old.base + old.pages.offsets[i]))
                    .transpose()?
            }
        };
        Ok((token, prior))
    }
    pub(super) fn region_history_at(
        &self,
        [page, row]: [usize; 2],
    ) -> Result<super::motion::SurfaceHistory<'_>> {
        let current = &self.regions.pages.owners[page][row];
        let (id, tag) = (current.id, current.mesh);
        let slot = self.regions.base + self.regions.pages.offsets[page] + row;
        let prior = self
            .previous_regions
            .as_ref()
            .filter(|_| !self.changed_region_assets.contains(&tag))
            .and_then(|r| {
                let location = if r
                    .pages
                    .owners
                    .get(page)
                    .and_then(|p| p.get(row))
                    .is_some_and(|p| p.id == id && p.mesh == tag)
                {
                    [page, row]
                } else {
                    r.find(id, Some(tag))?
                };
                Some(r.sample(location))
            })
            .or_else(|| {
                if self.changed_region_assets.contains(&tag) {
                    return None;
                }
                let scene = self.previous_scene.as_ref()?;
                let &(expected_mesh, _) = scene.routes.region_assets.get(&tag)?;
                let idx = scene
                    .instances
                    .binary_search_by_key(&id, |inst| inst.id)
                    .ok()?;
                let inst = &scene.instances[idx];
                (!inst.is_skinned() && inst.mesh == expected_mesh).then_some((idx, inst.model))
            });
        Ok(super::motion::SurfaceHistory {
            previous: None,
            previous_model: prior.map(|v| v.1),
            tokens: [
                super::motion::token(slot)?,
                prior
                    .map(|v| super::motion::token(v.0))
                    .transpose()?
                    .unwrap_or(0),
            ],
        })
    }

    pub(super) fn previous_proxy_for_instance(
        &self,
        current: &RenderScene,
        instance: &RenderInstance,
    ) -> Option<(usize, glam::Mat4)> {
        if instance.is_skinned() || instance.palette.is_some() {
            return None;
        }
        let regions = self.previous_regions.as_ref()?;
        let [page, row] = regions.find(instance.id, None)?;
        let tag = regions.pages.owners[page][row].mesh;
        let (slot, model) = regions.sample([page, row]);
        if self.changed_region_assets.contains(&tag) {
            return None;
        }
        let prior_scene = self.previous_scene.as_ref()?;
        let &(mesh, _) = prior_scene.routes.region_assets.get(&tag)?;
        let prior_asset = prior_scene.meshes.get(&mesh)?;
        current.meshes[&instance.mesh]
            .same_motion_geometry(prior_asset)
            .then_some((slot, model))
    }
    pub fn view_id(&self) -> crate::render::ViewId {
        self.view_id
    }
    pub fn generation_key(&self) -> u64 {
        self.key
    }
    pub fn color_generation(&self) -> u64 {
        self.color_generation
    }
    pub fn history_slot(&self) -> u64 {
        self.history_slot
    }
    pub fn mode(&self) -> Mode {
        self.mode
    }
    pub fn debug_view(&self) -> DebugView {
        self.debug
    }
    pub fn is_reset(&self) -> bool {
        self.reset
    }
    pub fn is_stationary_camera(&self) -> bool {
        self.stationary_camera
    }
    pub fn output_extent(&self) -> [u32; 2] {
        self.output_extent
    }
    pub fn has_post(&self) -> bool {
        self.mode != Mode::Off || self.debug != DebugView::Off
    }

    pub fn moved(&self, id: Id) -> bool {
        self.moving.binary_search(&id).is_ok()
    }

    pub(super) fn previous_instance<'a>(
        &'a self,
        current: &RenderScene,
        instance: &RenderInstance,
    ) -> Option<(usize, &'a RenderInstance)> {
        let scene = self.previous_scene.as_ref()?;
        let index = scene
            .instances
            .binary_search_by_key(&instance.id, |i| i.id)
            .ok()?;
        let prior = &scene.instances[index];
        if prior.incarnation != instance.incarnation
            || prior.skin != instance.skin
            || prior.mesh != instance.mesh
            || !current.meshes[&instance.mesh].same_motion_geometry(&scene.meshes[&prior.mesh])
            || prior.palette.is_some() != instance.palette.is_some()
        {
            return None;
        }
        Some((index, prior))
    }
}

struct Previous {
    regions: Arc<RegionHistory>,
    jitter: [f32; 2],
    technique: Arc<dyn Technique>,
    scene: Arc<RenderScene>,
    camera: Camera,
    extent: [u32; 2],
    revision: u64,
}

// Immutable sector pages already carry the transforms. Look up a moved placement by
// identity only when the previous page and row no longer identify the same object.
struct HistoryPages {
    owners: crate::scene::regions::ProxySet,
    offsets: Vec<usize>,
    positions: std::sync::OnceLock<std::collections::HashMap<usize, usize>>,
    index: std::sync::OnceLock<crate::scene::IdMap<Vec<usize>>>,
}
struct RegionHistory {
    origin: [i64; 2],
    pages: Arc<HistoryPages>,
    base: usize,
    shift: glam::Vec3,
}
impl RegionHistory {
    fn capture(view: &Snapshot, prior: Option<&Previous>) -> Arc<Self> {
        let base = view.scene.instances.len();
        let shared = prior
            .map(|p| &p.regions)
            .filter(|r| Arc::ptr_eq(&view.region_proxies, &r.pages.owners));
        if let Some(r) = shared
            && r.origin == view.region_origin
            && r.base == base
            && r.shift == glam::Vec3::ZERO
        {
            return r.clone();
        }
        let pages = shared.map(|r| r.pages.clone()).unwrap_or_else(|| {
            let mut next = 0;
            let offsets = view
                .region_proxies
                .iter()
                .map(|p| {
                    let offset = next;
                    next += p.len();
                    offset
                })
                .collect();
            Arc::new(HistoryPages {
                owners: view.region_proxies.clone(),
                offsets,
                positions: Default::default(),
                index: Default::default(),
            })
        });
        Arc::new(Self {
            pages,
            base,
            origin: view.region_origin,
            shift: glam::Vec3::ZERO,
        })
    }
    fn find(&self, id: Id, tag: Option<Id>) -> Option<[usize; 2]> {
        let index = self.pages.index.get_or_init(|| {
            let mut index = crate::scene::IdMap::<Vec<usize>>::default();
            for (i, page) in self.pages.owners.iter().enumerate() {
                for &bucket in page.identity_buckets() {
                    index.entry(bucket).or_default().push(i);
                }
            }
            index
        });
        let bucket = crate::scene::regions::ProxyBlock::identity_bucket(id);
        // Match the last published row, including during coarse/fine handoff.
        index
            .get(&bucket)?
            .iter()
            .rev()
            .find_map(|&page| Some([page, self.pages.owners[page].find_row(id, tag)?]))
    }
    fn sample(&self, [page, row]: [usize; 2]) -> (usize, glam::Mat4) {
        let mut model = self.pages.owners[page][row].model;
        model.w_axis +=
            (crate::scene::regions::cell_offset(self.pages.owners[page].cell, self.origin)
                - self.shift)
                .extend(0.);
        (self.base + self.pages.offsets[page] + row, model)
    }
    fn rebased(&self, shift: glam::Vec3) -> Arc<Self> {
        Arc::new(Self {
            pages: self.pages.clone(),
            base: self.base,
            origin: self.origin,
            shift: self.shift + shift,
        })
    }
}

struct PreviousDeformation {
    scene: Arc<RenderScene>,
    technique: Arc<dyn Technique>,
}

#[derive(Default)]
pub(crate) struct Sequence {
    previous: Option<Previous>,
    deformation: Option<PreviousDeformation>,
    generation: u64,
    color_generation: u64,
    history_slot: u64,
    sample: usize,
}

impl Sequence {
    pub fn assign(
        &mut self,
        settings: Settings,
        technique: &Arc<dyn Technique>,
        view: &mut Snapshot,
    ) {
        self.assign_post(settings, technique, view);
        let prior = self.deformation.take();
        view.previous_deformation = None;
        if !view.scene.components.deformers.is_empty() {
            view.previous_deformation = prior
                .filter(|f| {
                    Arc::ptr_eq(&f.technique, technique)
                        && f.scene.registry.same_as(&view.scene.registry)
                })
                .map(|f| f.scene);
            self.deformation = Some(PreviousDeformation {
                scene: view.scene.clone(),
                technique: technique.clone(),
            });
        }
    }

    fn assign_post(
        &mut self,
        settings: Settings,
        technique: &Arc<dyn Technique>,
        view: &mut Snapshot,
    ) {
        let output_extent = view.output_extent();
        view.temporal = None;
        view.extent = output_extent;
        if (settings.mode == Mode::Off
            && settings.view == DebugView::Off
            && !technique.needs_surface_motion(view))
            || super::accel::view(view).is_some()
            || !technique.accepts_temporal_inputs(view)
        {
            self.previous = None;
            return;
        }
        let mode = if settings.view != DebugView::Off {
            Mode::Off
        } else if settings.mode.uses_ngx() && (output_extent[0] < 96 || output_extent[1] < 64) {
            Mode::Taa
        } else {
            settings.mode
        };
        if mode == Mode::Dlss {
            view.extent = output_extent.map(|dimension| dimension.saturating_mul(2).div_ceil(3));
        }

        let camera = view.camera;
        let direction = |camera: Camera| (camera.target - camera.eye()).normalize_or_zero();
        let eye_delta = camera.eye().distance(
            self.previous
                .as_ref()
                .map_or(camera.eye(), |prior| prior.camera.eye()),
        );
        let previous = self.previous.as_ref().filter(|prior| {
            // Cut detection checks actual eye displacement and view-direction overlap rather than
            // orbit arm ratio so FreeFly pivot/speed adjustments never falsely reset TAA.
            let max_step = camera.distance.max(prior.camera.distance).max(4.0) * 0.75;
            prior.revision == settings.revision
                && prior.camera.near_floor == camera.near_floor
                && prior.extent == output_extent
                && Arc::ptr_eq(&prior.technique, technique)
                && eye_delta < max_step
                && direction(camera).dot(direction(prior.camera)) > 0.82
        });
        if previous.is_none() {
            self.generation = self.generation.wrapping_add(1);
            self.sample = 0;
        }
        let stationary_camera = previous.is_some_and(|prior| {
            camera.eye().abs_diff_eq(prior.camera.eye(), 0.00001)
                && camera.target.abs_diff_eq(prior.camera.target, 0.00001)
        });
        let mut moving = Vec::new();
        if let Some(prior) = previous {
            let current = &view.scene.instances;
            for index in current.changed(&prior.scene.instances) {
                let instance = &current[index];
                let previous = if current.same_layout(&prior.scene.instances) {
                    Some(index)
                } else {
                    prior
                        .scene
                        .instances
                        .binary_search_by_key(&instance.id, |i| i.id)
                        .ok()
                };
                if previous.is_none_or(|i| {
                    let last = &prior.scene.instances[i];
                    (last.transform_version != instance.transform_version
                        && !last.model.abs_diff_eq(instance.model, 1e-4))
                        || last.mesh != instance.mesh
                }) {
                    moving.push(instance.id);
                }
            }
        }

        let radical_inverse = |mut index: usize, base| {
            let mut value = 0.;
            let mut place = 1.;
            while index != 0 {
                place /= base as f32;
                value += (index % base) as f32 * place;
                index /= base;
            }
            value
        };
        let index = self.sample + 1;
        let jitter = if mode != Mode::Off && settings.view == DebugView::Off {
            [
                radical_inverse(index, 2) - 0.5,
                radical_inverse(index, 3) - 0.5,
            ]
        } else {
            [0.; 2]
        };
        let key = 0x5441410000000000 | (self.generation & 0x000000ffffffffff);
        let color_revision = technique.color_revision(&view.scene);
        let reset_color =
            previous.is_none_or(|prior| technique.color_revision(&prior.scene) != color_revision);
        if reset_color {
            self.color_generation = self.color_generation.wrapping_add(1);
        }
        let regions = RegionHistory::capture(view, previous);
        let mut changed_region_assets = std::collections::BTreeSet::new();
        if let Some(old) = previous
            && (!Arc::ptr_eq(&view.scene.routes, &old.scene.routes)
                || !Arc::ptr_eq(&view.scene.meshes, &old.scene.meshes))
        {
            for (&tag, &(mesh, material)) in &view.scene.routes.region_assets {
                if old.scene.routes.region_assets.get(&tag) != Some(&(mesh, material))
                    || old
                        .scene
                        .meshes
                        .get(&mesh)
                        .is_none_or(|prior| !view.scene.meshes[&mesh].same_motion_geometry(prior))
                {
                    changed_region_assets.insert(tag);
                }
            }
        }
        let history_slot = self.history_slot;
        self.history_slot = self.history_slot.wrapping_add(1);
        view.temporal = Some(TemporalFrame {
            view_id: view.view_id,
            changed_region_assets,
            regions: regions.clone(),
            previous_regions: previous.map(|p| p.regions.clone()),
            key,
            color_generation: self.color_generation,
            history_slot,
            jitter,
            jitter_delta: previous.map_or([0.; 2], |old| {
                [old.jitter[0] - jitter[0], old.jitter[1] - jitter[1]]
            }),
            output_extent,
            mode,
            debug: settings.view,
            reset: reset_color,
            previous_camera: previous.map_or(camera, |prior| prior.camera),
            previous_scene: previous.map(|prior| prior.scene.clone()),
            stationary_camera,
            moving,
        });
        self.sample = (self.sample + 1) % if mode == Mode::Dlss { 18 } else { 8 };
        self.previous = Some(Previous {
            regions,
            jitter,
            technique: technique.clone(),
            scene: view.scene.clone(),
            camera,
            extent: output_extent,
            revision: settings.revision,
        });
    }

    pub fn discard(&mut self) {
        self.previous = None;
        self.deformation = None;
    }

    /// Translate cached temporal history into a new regional origin frame so intra-map
    /// floating-origin rebasing preserves TAA/DLSS, ReSTIR, GI-1.2, and GPU Hair XPBD state.
    pub fn rebase(&mut self, shift: glam::Vec3) {
        if shift == glam::Vec3::ZERO {
            return;
        }
        if let Some(prev) = &mut self.previous {
            prev.camera.target -= shift;
            prev.scene = prev.scene.rebased(shift);
            prev.regions = prev.regions.rebased(shift);
        }
        if let Some(def) = &mut self.deformation {
            def.scene = def.scene.rebased(shift);
        }
    }
}

pub(in crate::render) fn prewarm(shaders: &mut Vec<crate::rdg::Shader>) {
    use crate::{rdg::Shader, render::spirv};
    shaders.extend([
        Shader::Compute(spirv!("tone_map.comp")),
        Shader::Compute(spirv!("tone_map_image.comp")),
        Shader::Compute(spirv!("taa.comp")),
        Shader::Compute(spirv!("taa_debug.comp")),
        Shader::Compute(spirv!("motion_view.comp")),
        Shader::Compute(spirv!("dlss_input.comp")),
    ]);
}

#[cfg(test)]
mod tests;
