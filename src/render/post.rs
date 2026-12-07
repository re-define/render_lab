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
                    last.transform_version != instance.transform_version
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
        Shader::Compute(spirv!("dlss_input.comp")),
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{rdg::Op, render::Forward, scene::World};

    #[test]
    fn regional_identity_directory_resolves_collisions_and_duplicate_tags() -> Result<()> {
        use crate::scene::regions::{Proxy, ProxyBlock};
        let row = |id, mesh| Proxy {
            appearance: Default::default(),
            id,
            mesh,
            model: glam::Mat4::IDENTITY,
            interest_cell: None,
        };
        let mut view = Snapshot::new(
            &World::default(),
            Camera::default(),
            [32, 32],
            Default::default(),
        )?;
        view.region_proxies = Arc::new(vec![
            ProxyBlock::new([0; 2], [row(257, 8), row(u64::MAX, 4)]),
            ProxyBlock::new([1, 0], [row(258, 8), row(257, 4), row(257, 4)]),
        ]);
        let history = RegionHistory::capture(&view, None);
        assert_eq!(history.find(257, None), Some([1, 2]));
        assert_eq!(history.find(257, Some(8)), Some([0, 0]));
        assert_eq!(history.find(257, Some(4)), Some([1, 2]));
        assert_eq!(history.find(258, Some(4)), None);
        assert_eq!(history.find(u64::MAX, None), Some([0, 1]));
        Ok(())
    }

    #[test]
    fn regional_history_follows_identity_across_reordering_and_drops_absent_surfaces() -> Result<()>
    {
        use crate::scene::regions::Proxy;
        use glam::{Mat4, Vec3};
        let world = World::demo();
        let technique: Arc<dyn Technique> = Arc::new(Forward::default());
        let mut sequence = Sequence::default();
        let mut settings = Settings::default();
        settings.select(Mode::Taa);
        let mut snapshot = Snapshot::new(&world, Camera::default(), [96, 96], Default::default())?;
        let proxy = |id, x| Proxy {
            appearance: Default::default(),
            interest_cell: None,
            id,
            mesh: 7,
            model: Mat4::from_translation(Vec3::X * x),
        };
        snapshot.region_proxies = Arc::new(vec![crate::scene::regions::ProxyBlock::new(
            [0; 2],
            [proxy(1, 1.), proxy(2, 2.)],
        )]);
        sequence.assign(settings, &technique, &mut snapshot);
        let first = snapshot.temporal.as_ref().unwrap().region_history(2, 7)?;
        let prev_token = first.tokens[0];
        snapshot.region_proxies = Arc::new(vec![crate::scene::regions::ProxyBlock::new(
            [0; 2],
            [proxy(2, 3.), proxy(3, 1.)],
        )]);
        sequence.assign(settings, &technique, &mut snapshot);
        let history = snapshot.temporal.as_ref().unwrap();
        let kept = history.region_history(2, 7)?;
        assert_eq!(kept.tokens[1], prev_token);
        assert_eq!(kept.previous_model, Some(proxy(2, 2.).model));
        assert_eq!(history.region_history(3, 7)?.tokens[1], 0);
        Ok(())
    }

    #[test]
    fn frontend_resets_jitter_on_a_cut_and_exposes_resolved_output() -> Result<()> {
        let world = World::demo();
        let technique: Arc<dyn Technique> = Arc::new(Forward::default());
        let mut context = Sequence::default();
        let mut settings = Settings::default();
        settings.select(Mode::Taa);
        let mut build = |camera, extent| -> Result<_> {
            let mut view = Snapshot::new(&world, camera, extent, Default::default())?;
            context.assign(settings, &technique, &mut view);
            let frame = view.temporal.as_ref().unwrap();
            let mut graph = technique.build(&view)?;
            let output = graph.present()?;
            let plan = graph.compile()?;
            let resolve = plan
                .graph()
                .passes
                .iter()
                .position(|pass| pass.name == "Temporal AA resolve")
                .unwrap();
            let present = plan
                .steps()
                .iter()
                .find(|step| matches!(plan.graph().passes[step.index].op, Op::Present(_)))
                .unwrap();
            let tone_map = plan
                .steps()
                .iter()
                .find(|s| plan.graph().passes[s.index].name == "Tone map linear scene color")
                .unwrap();
            assert!(tone_map.parents.contains(&resolve));
            assert!(present.parents.contains(&tone_map.index));
            assert_eq!(
                plan.graph().resources[output.0].0,
                "Tone-mapped BGRA pixels"
            );
            let bindings = &plan.graph().passes[resolve].op.program().unwrap().bindings;
            let prev_history = bindings[4].0;
            let next_history = bindings[7].0;
            Ok((
                frame.key,
                frame.jitter,
                plan.graph().history_key(prev_history).unwrap(),
                plan.graph().history_key(next_history).unwrap(),
            ))
        };
        let camera = Camera::default();
        let first = build(camera, [128, 80])?;
        let second = build(camera, [128, 80])?;
        assert_eq!(first.0, second.0);
        assert_ne!(first.1, second.1);
        assert_eq!(second.2, first.3);
        assert_eq!(second.3, first.2);
        let mut moved = camera;
        moved.look(2., 0.);
        let cut = build(moved, [128, 80])?;
        assert_ne!(cut.0, second.0);
        assert_eq!(cut.2, first.2);
        assert_eq!(cut.3, first.3);
        assert_eq!(cut.1, first.1);
        let resized = build(moved, [130, 81])?;
        assert_ne!(resized.0, cut.0);
        assert_eq!(resized.1, first.1);
        moved.near_floor = 0.4;
        let lens_cut = build(moved, [130, 81])?;
        assert_ne!(lens_cut.0, resized.0);
        assert_eq!(lens_cut.1, first.1);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
    fn temporal_history_reduces_static_subpixel_flicker() -> Result<()> {
        use crate::rhi::Backend;
        let world = World::demo();
        let technique: Arc<dyn Technique> = Arc::new(Forward::default());
        let mut extractor = crate::render::SceneExtractor::default();
        let mut sequence = Sequence::default();
        let mut settings = Settings::default();
        settings.select(Mode::Taa);
        let mut gpu = Backend::open()?;
        let mut raw_gpu = Backend::open()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let mut samples: [Vec<Vec<u8>>; 2] = Default::default();
        for i in 0..20 {
            let mut s =
                extractor.snapshot(&world, Camera::default(), [173, 101], Default::default())?;
            sequence.assign(settings, &technique, &mut s);
            let graph = technique.build(&s)?;
            let mut raw = technique.build(&s)?;
            let resolve = raw
                .passes
                .iter()
                .position(|pass| pass.name == "Temporal AA resolve")
                .unwrap();
            let before = raw.passes[resolve].op.program().unwrap().bindings[3].0;
            raw.passes.truncate(resolve);
            let display = AcesToneMapAlgorithm.apply(&mut raw, &s, before);
            raw.set_output(display);
            let filtered = gpu.execute(graph.compile()?, &pool)?.pixels;
            let baseline = raw_gpu.execute(raw.compile()?, &pool)?.pixels;
            if i >= 8 {
                samples[0].push(baseline);
                samples[1].push(filtered);
            }
        }
        let change = |frames: &[Vec<u8>]| -> u64 {
            frames
                .windows(2)
                .map(|pair| {
                    pair[0]
                        .iter()
                        .zip(&pair[1])
                        .map(|(&a, &b)| u64::from(a.abs_diff(b)))
                        .sum::<u64>()
                })
                .sum()
        };
        let raw = change(&samples[0]);
        let filtered = change(&samples[1]);
        println!("Accumulated RGB change: {raw} without history, {filtered} with TAA");
        assert!(filtered < raw * 4 / 5, "filtered={filtered}, raw={raw}");
        // Skip rendering the first frame after a cut. The following frame has
        // valid surface motion but must still reject the old GPU color generation.
        settings.reset();
        let mut cut =
            extractor.snapshot(&world, Camera::default(), [173, 101], Default::default())?;
        sequence.assign(settings, &technique, &mut cut);
        sequence.assign(settings, &technique, &mut cut);
        assert!(!cut.temporal.as_ref().unwrap().reset);
        let filtered = gpu
            .execute(technique.build(&cut)?.compile()?, &pool)?
            .pixels;
        let cold = raw_gpu
            .execute(technique.build(&cut)?.compile()?, &pool)?
            .pixels;
        assert_eq!(
            filtered, cold,
            "a skipped reset must reject stale TAA samples"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
    fn visibility_motion_tracks_rigid_and_skinned_surfaces_and_rejects_disocclusion() -> Result<()>
    {
        use crate::{
            render::SceneExtractor,
            rhi::Backend,
            scene::{Entity, Instance, Mesh, Skin},
        };
        use glam::{Mat4, Vec3};

        let extent = [160, 100];
        let camera = Camera {
            near_floor: 0.,
            yaw: 0.,
            pitch: 0.,
            distance: 5.,
            target: Vec3::ZERO,
        };
        let pixels_per_unit = extent[1] as f32 * 0.5 / (25f32.to_radians().tan() * camera.distance);
        let offset = -0.5 * pixels_per_unit;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let technique: Arc<dyn Technique> = Arc::new(Forward::default());
        let mut gpu = Backend::open()?;
        let at = |bytes: &[u8], x: usize, y: usize| -> [u8; 4] {
            let start = 4 * (y * extent[0] as usize + x);
            bytes[start..start + 4].try_into().unwrap()
        };
        for skinned in [false, true] {
            let mut world = World::default();
            let mesh = world.spawn(Entity {
                mesh: Some(Arc::new(Mesh {
                    positions: vec![
                        [-0.65, -0.8, 0.],
                        [0.65, -0.8, 0.],
                        [0.65, 0.8, 0.],
                        [-0.65, 0.8, 0.],
                    ],
                    indices: vec![0, 1, 2, 0, 2, 3],
                    normals: vec![[0., 0., 1.]; 4],
                    uv: vec![],
                    joints: if skinned {
                        vec![[0; 4], [1, 0, 0, 0], [1, 0, 0, 0], [0; 4]]
                    } else {
                        vec![]
                    },
                    weights: if skinned {
                        vec![[1., 0., 0., 0.]; 4]
                    } else {
                        vec![]
                    },
                })),
                ..Default::default()
            });
            let joint = world.spawn(Entity::default());
            let right_joint = world.spawn(Entity {
                parent: Some(joint),
                ..Default::default()
            });
            let skin = world.spawn(Entity {
                skin: Some(Box::new(Skin {
                    joints: vec![joint, right_joint],
                    inverse_bind: vec![Mat4::IDENTITY; 2],
                })),
                ..Default::default()
            });
            let object = world.spawn(Entity {
                instance: Some(Instance::new(mesh, None)),
                skin_binding: skinned.then_some(skin),
                ..Default::default()
            });
            let node = if skinned { joint } else { object };
            let mut extractor = SceneExtractor::default();
            let mut sequence = Sequence::default();
            let mut settings = Settings::default();
            let mut build = |world: &World, camera, settings| -> Result<FrameGraph> {
                let mut s = extractor.snapshot(world, camera, extent, Default::default())?;
                sequence.assign(settings, &technique, &mut s);
                technique.build(&s)
            };
            settings.select_view(DebugView::Motion);
            gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
            world.entities.get_mut(&node).unwrap().local = Mat4::from_translation(Vec3::X * 0.5);
            let result = gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
            let [_, green, red, _] = at(&result.pixels, 85, 50);
            let measured = (f32::from(red) / 255. - 0.5) * 32.;
            assert!(
                (measured - offset).abs() < 0.14 && green.abs_diff(128) <= 1,
                "wrong vector with skinned={skinned}: {measured}, {green}"
            );
            if skinned {
                assert!(
                    result
                        .passes
                        .iter()
                        .any(|p| p.name == "GPU skin previous positions")
                );
            }

            settings.select_view(DebugView::Reprojection);
            world.entities.get_mut(&node).unwrap().local = Mat4::IDENTITY;
            gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
            world.entities.get_mut(&node).unwrap().local = Mat4::from_translation(Vec3::X * 0.5);
            let result = gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
            let magenta = [166, 13, 255, 255];
            assert_eq!(at(&result.pixels, 68, 50), magenta);
            assert_ne!(at(&result.pixels, 85, 50), magenta);

            // Execute through the NGX input adapter without invoking the proprietary runtime.
            settings.select_view(DebugView::Off);
            settings.select(Mode::Dlaa);
            let pack = |mut graph: FrameGraph| -> Result<_> {
                let (index, motion, output) = graph
                    .passes
                    .iter()
                    .enumerate()
                    .find_map(|(i, p)| {
                        if let Op::Dlss(eval) = &p.op {
                            Some((i, eval.motion, eval.output))
                        } else {
                            None
                        }
                    })
                    .unwrap();
                graph.passes.truncate(index);
                graph.truncate_resources(output.0);
                let readback = graph.resource(
                    "NGX motion image readback",
                    crate::rdg::Storage::Buffer {
                        bytes: (extent[0] * extent[1] * 4) as usize,
                        initial: None,
                    },
                );
                graph.pass(
                    "Copy NGX motion image for inspection",
                    Op::ReadPixels {
                        image: motion,
                        buffer: readback,
                    },
                );
                graph.set_output(readback);
                graph.compile()
            };
            world.entities.get_mut(&node).unwrap().local = Mat4::IDENTITY;
            gpu.execute(pack(build(&world, camera, settings)?)?, &pool)?;
            world.entities.get_mut(&node).unwrap().local = Mat4::from_translation(Vec3::X * 0.5);
            let packed_vector = |pixels: &[u8], x: usize, y: usize| {
                let [xl, xh, yl, yh] = at(pixels, x, y);
                [u16::from_le_bytes([xl, xh]), u16::from_le_bytes([yl, yh])]
                    .map(|v| half::f16::from_bits(v).to_f32())
            };
            let result = gpu.execute(pack(build(&world, camera, settings)?)?, &pool)?;
            let [x, y] = packed_vector(&result.pixels, 85, 50);
            assert!(
                (x - offset).abs() < 0.02 && y.abs() < 0.02,
                "NGX input {x}, {y}"
            );
            if !skinned {
                let still = gpu.execute(pack(build(&world, camera, settings)?)?, &pool)?;
                assert_eq!(
                    packed_vector(&still.pixels, 85, 50),
                    [0.; 2],
                    "jitter leaked into motion"
                );
                let translated = Camera {
                    target: camera.target + Vec3::X * 0.5,
                    ..camera
                };
                let result = gpu.execute(pack(build(&world, translated, settings)?)?, &pool)?;
                let [x, y] = packed_vector(&result.pixels, 80, 50);
                assert!(
                    (x + offset).abs() < 0.03 && y.abs() < 0.02,
                    "camera motion {x}, {y}"
                );
                let sky = packed_vector(&result.pixels, 20, 20);
                assert!(sky.iter().all(|v| v.abs() < 0.02), "sky parallax {sky:?}");
            } else {
                // Move only the right edge. Interior pixels must interpolate the
                // deformation across the quad, even though the instance is static.
                settings.select_view(DebugView::Motion);
                world.entities.get_mut(&joint).unwrap().local = Mat4::IDENTITY;
                gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
                world.entities.get_mut(&right_joint).unwrap().local =
                    Mat4::from_translation(Vec3::X * 0.5);
                let result = gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
                for x in [74, 86, 95] {
                    let screen_x = x as f32 + 0.5 - extent[0] as f32 * 0.5;
                    let original_x = (screen_x / pixels_per_unit - 0.25) * (1.3 / 1.8);
                    let expected = original_x * pixels_per_unit - screen_x;
                    let red = at(&result.pixels, x, 50)[2];
                    let measured = (f32::from(red) / 255. - 0.5) * 32.;
                    assert!(
                        (measured - expected).abs() < 0.14,
                        "two-bone deformation at {x}: {measured} vs {expected}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn dlss_graph_separates_render_and_output_extents() -> Result<()> {
        let technique: Arc<dyn Technique> = Arc::new(Forward::default());
        let mut view = Snapshot::new(
            &World::demo(),
            Camera::default(),
            [800, 500],
            Default::default(),
        )?;
        let mut settings = Settings::default();
        settings.select(Mode::Dlss);
        Sequence::default().assign(settings, &technique, &mut view);
        let mut graph = technique.build(&view)?;
        assert_eq!(graph.extent, [534, 334]);
        assert_eq!(graph.output_extent(), [800, 500]);
        let output = graph.present()?;
        let plan = graph.compile()?;
        let steps = plan.steps();
        let pass = |name| {
            steps
                .iter()
                .find(|step| plan.graph().passes[step.index].name == name)
                .unwrap()
        };
        let eval = pass("NVIDIA DLSS Quality");
        let prepare = pass("Prepare DLSS color and motion");
        assert!(
            prepare
                .parents
                .contains(&pass("Resolve visibility motion").index)
        );
        // DLSS input images are written directly via STORAGE_IMAGE (no WritePixels staging copies).
        assert!(eval.parents.contains(&prepare.index));
        assert!(
            !plan
                .graph()
                .passes
                .iter()
                .any(|p| matches!(p.op, crate::rdg::Op::WritePixels { .. }))
        );
        // DLSS output image is read directly by tone_map_image.comp (no ReadPixels staging copy).
        assert!(
            !plan
                .graph()
                .passes
                .iter()
                .any(|p| matches!(p.op, crate::rdg::Op::ReadPixels { .. }))
        );
        assert!(
            pass("Tone map linear scene color")
                .parents
                .contains(&eval.index)
        );
        assert_eq!(
            plan.graph().resources[output.0].0,
            "Tone-mapped BGRA pixels"
        );
        Ok(())
    }

    #[test]
    fn floating_origin_rebase_preserves_temporal_generation_key_and_correspondence() -> Result<()> {
        use crate::scene::{Entity, Instance, Material, World, regions::Proxy};
        use glam::{Mat4, Vec3};

        let mut world = World::default();
        let mesh = world.spawn(Entity {
            mesh: Some(Arc::new(crate::assets::primitives::cube())),
            ..Default::default()
        });
        let mat = world.spawn(Entity {
            material: Some(Box::new(Material::default())),
            ..Default::default()
        });
        let landmark = world.spawn(Entity {
            local: Mat4::from_translation(Vec3::new(1030., 1., -510.)),
            instance: Some(Instance::new(mesh, Some(mat))),
            ..Default::default()
        });
        let technique: Arc<dyn Technique> = Arc::new(Forward::default());
        let mut settings = Settings::default();
        settings.select(Mode::Taa);
        let mut sequence = Sequence::default();

        let cam_before = Camera {
            target: Vec3::new(1030., 1., -510.),
            distance: 8.,
            pitch: 0.2,
            yaw: 0.4,
            near_floor: 0.1,
        };
        let mut snap1 = Snapshot::new(&world, cam_before, [128, 72], Default::default())?;
        snap1.region_origin = [0, 0];
        snap1.region_proxies = Arc::new(vec![crate::scene::regions::ProxyBlock::new(
            [0; 2],
            [Proxy {
                appearance: Default::default(),
                interest_cell: Some([1024., -512.]),
                id: (1u64 << 48) + 42,
                mesh: 1,
                model: Mat4::from_translation(Vec3::new(1028., 0., -508.)),
            }],
        )]);
        sequence.assign(settings, &technique, &mut snap1);
        let key_frame1 = snap1.temporal.as_ref().unwrap().generation_key();

        // Advance one stationary frame before rebasing so history is populated.
        let mut snap2 = Snapshot::new(&world, cam_before, [128, 72], Default::default())?;
        snap2.region_origin = [0, 0];
        snap2.region_proxies = snap1.region_proxies.clone();
        sequence.assign(settings, &technique, &mut snap2);
        assert_eq!(
            snap2.temporal.as_ref().unwrap().generation_key(),
            key_frame1
        );
        assert!(snap2.temporal.as_ref().unwrap().previous_scene.is_some());

        // Rebase floating origin by [32, -16] cells => shift = (1024, 0, -512).
        let shift = Vec3::new(1024., 0., -512.);
        sequence.rebase(shift);
        world.set_local(landmark, Mat4::from_translation(Vec3::new(6., 1., 2.)))?;
        let mut cam_after = cam_before;
        cam_after.target -= shift;
        let mut snap3 = Snapshot::new(&world, cam_after, [128, 72], Default::default())?;
        snap3.region_origin = [32, -16];
        snap3.region_proxies = snap1.region_proxies.clone();
        sequence.assign(settings, &technique, &mut snap3);
        let temporal = snap3.temporal.as_ref().unwrap();
        assert_eq!(
            temporal.generation_key(),
            key_frame1,
            "floating-origin rebase must preserve temporal generation_key so TAA/DLSS/ReSTIR/GI-1.2/Hair never flush"
        );
        let prior_scene = temporal.previous_scene.as_ref().unwrap();
        let idx = prior_scene
            .instances
            .binary_search_by_key(&landmark, |i| i.id)
            .expect("rebased landmark history");
        assert!(
            prior_scene.instances[idx]
                .model
                .w_axis
                .truncate()
                .abs_diff_eq(Vec3::new(6., 1., 2.), 1e-5),
            "previous instance transform must sit in the rebased frame"
        );
        let prev_proxy = temporal
            .region_history((1u64 << 48) + 42, 1)?
            .previous_model;
        assert!(
            prev_proxy
                .expect("rebased proxy history")
                .w_axis
                .truncate()
                .abs_diff_eq(Vec3::new(4., 0., 4.), 1e-5),
            "previous regional proxy transform must sit in the rebased frame"
        );
        Ok(())
    }

    #[cfg(render_lab_ngx)]
    #[test]
    #[ignore = "requires the NVIDIA NGX runtime and an RTX Vulkan adapter"]
    fn ngx_resolves_nonempty_color_at_native_and_scaled_extents() -> Result<()> {
        use crate::rhi::Backend;
        let mut device = Backend::open()?;
        if let Some(reason) = device.dlss_unavailable() {
            anyhow::bail!("DLSS unavailable: {reason}");
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let technique: Arc<dyn Technique> = Arc::new(Forward::default());
        let world = World::demo();
        let mut context = Sequence::default();
        let mut settings = Settings::default();
        for (mode, extent) in [
            (Mode::Dlss, [800, 500]),
            (Mode::Dlaa, [640, 400]),
            (Mode::Dlss, [641, 401]),
        ] {
            settings.select(mode);
            let reference = Snapshot::new(&world, Camera::default(), extent, Default::default())?;
            let reference = device.execute(technique.build(&reference)?.compile()?, &pool)?;
            let mut frame = None;
            for _ in 0..4 {
                let mut view =
                    Snapshot::new(&world, Camera::default(), extent, Default::default())?;
                context.assign(settings, &technique, &mut view);
                let graph = technique.build(&view)?;
                frame = Some(device.execute(graph.compile()?, &pool)?);
            }
            let frame = frame.unwrap();
            let error: u64 = frame
                .pixels
                .chunks_exact(4)
                .zip(reference.pixels.chunks_exact(4))
                .map(|(a, b)| {
                    (0..3)
                        .map(|channel| u64::from(a[channel].abs_diff(b[channel])))
                        .sum::<u64>()
                })
                .sum();
            let mae = error as f64 / (frame.pixels.len() / 4 * 3) as f64;
            assert!(
                mae < 12.,
                "{mode:?} at {extent:?} disagrees with native scene, RGB MAE {mae:.2}"
            );
            let colors = frame
                .pixels
                .chunks_exact(4)
                .filter(|pixel| pixel[0..3] != frame.pixels[..3])
                .count();
            assert_eq!(frame.extent, extent);
            assert!(
                colors > 1000,
                "{mode:?} at {extent:?}: {colors} visible pixels"
            );
        }
        Ok(())
    }

    #[test]
    fn freefly_pivot_distance_change_preserves_taa_history() -> Result<()> {
        let world = World::demo();
        let technique: Arc<dyn Technique> = Arc::new(Forward::default());
        let mut seq = Sequence::default();
        let mut settings = Settings::default();
        settings.select(Mode::Taa);

        let mut cam_a = Camera::fit(&world)?;
        let eye = cam_a.eye();
        let dir = (cam_a.target - eye).normalize();
        // Change pivot distance by 4x while keeping the FreeFly camera eye & direction continuous.
        let mut cam_b = cam_a;
        cam_b.distance *= 4.0;
        cam_b.target = eye + dir * cam_b.distance;

        let mut s1 = Snapshot::new(&world, cam_a, [64, 64], Default::default())?;
        seq.assign(settings, &technique, &mut s1);
        assert!(s1.temporal.as_ref().unwrap().is_reset());
        let gen1 = s1.temporal.as_ref().unwrap().color_generation();

        cam_a.target += glam::Vec3::new(0.01, 0., 0.);
        let mut s2 = Snapshot::new(&world, cam_b, [64, 64], Default::default())?;
        seq.assign(settings, &technique, &mut s2);
        assert!(
            !s2.temporal.as_ref().unwrap().is_reset(),
            "FreeFly pivot distance change with identical eye must not reset TAA history"
        );
        assert_eq!(s2.temporal.as_ref().unwrap().color_generation(), gen1);
        Ok(())
    }
}
