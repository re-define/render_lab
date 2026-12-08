//! Shared compact skinned meshes and conservative camera bounds for linear blend skinning.
use super::*;
use anyhow::Context;
use glam::Vec2;
use meshoptimizer_rs::{
    Attributes, Positions, SimplifyOptions, SimplifySettings, Workspace, simplify_with_attributes,
};
use std::sync::OnceLock;

/// Pixel spans of a projected skinned part. Below each threshold its compact mesh is used.
#[derive(Clone, Copy, serde::Deserialize, serde::Serialize, Debug, PartialEq)]
#[serde(default)]
pub struct SkinnedLodSettings {
    pub enabled: bool,
    pub medium_pixels: f32,
    pub coarse_pixels: f32,
    /// Maximum distance in world units from the camera to the nearest posed bound for ray geometry.
    pub ray_distance: f32,
}

impl Default for SkinnedLodSettings {
    fn default() -> Self {
        Self::configured().unwrap_or_else(|_| *BUILTIN)
    }
}

// Scene components allow partial overrides. The module file has a complete, strict schema.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ModuleSettings {
    enabled: bool,
    medium_pixels: f32,
    coarse_pixels: f32,
    ray_distance: f32,
}
impl From<ModuleSettings> for SkinnedLodSettings {
    fn from(cfg: ModuleSettings) -> Self {
        Self {
            enabled: cfg.enabled,
            medium_pixels: cfg.medium_pixels,
            coarse_pixels: cfg.coarse_pixels,
            ray_distance: cfg.ray_distance,
        }
    }
}
const MODULE: &str = include_str!("../../../config/skinned_lod.json");
static BUILTIN: std::sync::LazyLock<SkinnedLodSettings> = std::sync::LazyLock::new(|| {
    serde_json::from_str::<ModuleSettings>(MODULE)
        .expect("built-in skinned_lod.json")
        .into()
});

impl SkinnedLodSettings {
    pub(crate) fn configured() -> Result<Self> {
        static CONFIG: OnceLock<SkinnedLodSettings> = OnceLock::new();
        if let Some(&cfg) = CONFIG.get() {
            return Ok(cfg);
        }
        let cfg = Self::from(crate::config::module::<ModuleSettings>(
            "skinned_lod.json",
            MODULE,
        )?);
        cfg.validate().context("skinned_lod.json")?;
        Ok(*CONFIG.get_or_init(|| cfg))
    }
    pub const KEY: &'static str = "render.skinned_lod";
    pub const COMPONENT: SnapshotComponent = SnapshotComponent {
        key: Self::KEY,
        copy_setting: false,
        prepare_deformation: None,
        related_settings: &[],
        extract: Some(Self::extract),
    };
    fn extract(ctx: &mut SnapshotContext<'_>) -> Result<Option<SnapshotValue>> {
        let settings = *ctx.typed::<Self>()?;
        settings.validate()?;
        Ok(Some(Arc::new(settings)))
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            self.coarse_pixels.is_finite()
                && self.medium_pixels.is_finite()
                && self.coarse_pixels >= 0.
                && self.medium_pixels >= self.coarse_pixels,
            "skinned LOD requires finite 0 <= coarse_pixels <= medium_pixels"
        );
        ensure!(
            self.ray_distance.is_finite() && self.ray_distance >= 0.,
            "skinned ray distance must be finite and nonnegative"
        );
        Ok(())
    }
    pub(super) fn get(scene: &RenderScene) -> Self {
        scene
            .derived::<Self>(Self::KEY)
            .copied()
            .unwrap_or_default()
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}
impl Bounds {
    fn empty() -> Self {
        Self {
            lo: Vec3::splat(f32::INFINITY),
            hi: Vec3::splat(f32::NEG_INFINITY),
        }
    }
    fn add(&mut self, p: Vec3) {
        self.lo = self.lo.min(p);
        self.hi = self.hi.max(p);
    }
    fn include(&mut self, b: Self, m: Mat4) {
        let c = m.transform_point3((b.hi + b.lo) * 0.5);
        let r = (b.hi - b.lo) * 0.5;
        let r = m.x_axis.truncate().abs() * r.x
            + m.y_axis.truncate().abs() * r.y
            + m.z_axis.truncate().abs() * r.z;
        self.add(c - r);
        self.add(c + r);
    }
}

pub(in crate::render) struct SkinnedLods {
    joints: Vec<(u16, Bounds)>,
    rigid: Option<Bounds>,
    levels: [OnceLock<Option<Arc<Mesh>>>; 2],
}

#[derive(Clone, Copy, Debug)]
pub(super) struct View {
    pub level: u8,
    pub visible: bool,
    pub world_bounds: Option<(Vec3, Vec3)>,
}
impl View {
    pub const FULL: Self = Self {
        level: 0,
        visible: true,
        world_bounds: None,
    };
}

impl SkinnedLods {
    pub(in crate::render) fn new(mesh: &Mesh) -> Option<Self> {
        if mesh.positions.len() != mesh.joints.len() || mesh.positions.len() != mesh.weights.len() {
            return None;
        }
        let mut joints = BTreeMap::new();
        let mut rigid = Bounds::empty();
        for (i, &xyz) in mesh.positions.iter().enumerate() {
            let p = Vec3::from(xyz);
            if !p.is_finite() || mesh.weights[i].iter().any(|w| !w.is_finite() || *w < 0.) {
                return None;
            }
            if mesh.weights[i] == [0.; 4] {
                rigid.add(p);
            }
            for (&j, &w) in mesh.joints[i].iter().zip(&mesh.weights[i]) {
                if w > 0. {
                    joints.entry(j).or_insert_with(Bounds::empty).add(p);
                }
            }
        }
        Some(Self {
            joints: joints.into_iter().collect(),
            rigid: rigid.lo.is_finite().then_some(rigid),
            levels: Default::default(),
        })
    }

    pub(in crate::render) fn joint_count(&self) -> usize {
        self.joints.last().map_or(0, |(j, _)| usize::from(*j) + 1)
    }
    pub(in crate::render) fn sphere(&self, rigid: Mat4, bones: &[Mat4]) -> Option<[f32; 4]> {
        let b = self.posed_bounds(rigid, |joint| bones.get(joint).copied())?;
        Some(
            ((b.lo + b.hi) * 0.5)
                .extend((b.hi - b.lo).length() * 0.5)
                .to_array(),
        )
    }

    /// Maximum object-space vertex displacement across all joints under `local_bones`.
    /// By convexity of nonnegative normalized skinning weights, every skinned vertex stays
    /// within this radius of its rest position, enabling tight per-cluster culling bounds.
    pub(in crate::render) fn max_local_displacement(&self, local_bones: &[Mat4]) -> f32 {
        let mut max_disp = 0f32;
        for &(joint, local) in &self.joints {
            let Some(&m) = local_bones.get(usize::from(joint)) else {
                continue;
            };
            if !m.is_finite() {
                return f32::INFINITY;
            }
            for ix in 0..2 {
                let x = if ix == 0 { local.lo.x } else { local.hi.x };
                for iy in 0..2 {
                    let y = if iy == 0 { local.lo.y } else { local.hi.y };
                    for iz in 0..2 {
                        let z = if iz == 0 { local.lo.z } else { local.hi.z };
                        let p = Vec3::new(x, y, z);
                        max_disp = max_disp.max(m.transform_point3(p).distance(p));
                    }
                }
            }
        }
        max_disp
    }
    fn posed_bounds(
        &self,
        model: Mat4,
        joint_matrix: impl Fn(usize) -> Option<Mat4>,
    ) -> Option<Bounds> {
        let mut b = Bounds::empty();
        if let Some(rigid) = self.rigid {
            b.include(rigid, model);
        }
        // A normalized, nonnegative blend lies inside the union's AABB. This also covers
        // joints animated beyond the bind-pose mesh and skins with independently moving roots.
        for &(joint, local) in &self.joints {
            let world = joint_matrix(usize::from(joint))?;
            if !world.is_finite() {
                return None;
            }
            b.include(local, world);
        }
        if !b.lo.is_finite() || !b.hi.is_finite() {
            return None;
        }
        Some(b)
    }
    pub(super) fn view(
        &self,
        instance: &RenderInstance,
        vp: Mat4,
        extent: [u32; 2],
        settings: SkinnedLodSettings,
    ) -> View {
        if !settings.enabled {
            return View::FULL;
        }
        let Some(palette) = &instance.palette else {
            return View::FULL;
        };
        let Some(b) = self.posed_bounds(instance.model, |j| {
            Some(instance.palette_root * *palette.get(j)?)
        }) else {
            return View::FULL;
        };
        let mut lo = Vec2::splat(f32::INFINITY);
        let mut hi = -lo;
        let mut near = false;
        let mut all_behind = true;
        for x in [b.lo.x, b.hi.x] {
            for y in [b.lo.y, b.hi.y] {
                for z in [b.lo.z, b.hi.z] {
                    let p = vp * Vec3::new(x, y, z).extend(1.);
                    if !p.is_finite() {
                        return View::FULL;
                    }
                    if p.w <= 1e-5 {
                        near = true;
                    } else {
                        all_behind = false;
                    }
                    if p.w.abs() > 1e-5 {
                        let ndc = Vec2::new(p.x, p.y) / p.w.abs();
                        lo = lo.min(ndc);
                        hi = hi.max(ndc);
                    }
                }
            }
        }
        if near && !all_behind {
            return View::FULL;
        }
        let size = Vec2::new(extent[0] as f32, extent[1] as f32);
        // Cover the widest outline and subpixel jitter before omitting camera work.
        let clip = Vec2::ONE + 20. / size;
        let visible = !(all_behind || hi.cmplt(-clip).any() || lo.cmpgt(clip).any());
        let pixels = ((hi - lo) * size * 0.5).max_element();
        let level = if pixels < settings.coarse_pixels {
            2
        } else if pixels < settings.medium_pixels {
            1
        } else {
            0
        };
        View {
            visible,
            level,
            world_bounds: Some((b.lo, b.hi)),
        }
    }

    pub(super) fn mesh<'a>(&'a self, source: &'a Arc<Mesh>, requested: u8) -> (u8, &'a Arc<Mesh>) {
        if requested == 0 || source.indices.len() < 384 {
            return (0, source);
        }
        match self.levels[usize::from(requested - 1)].get_or_init(|| simplify(source, requested)) {
            Some(mesh) => (requested, mesh),
            None => (0, source),
        }
    }
}

fn simplify(mesh: &Mesh, level: u8) -> Option<Arc<Mesh>> {
    // Protect the strongest joint gradients along with normals and UVs. Input vertices
    // are retained verbatim after simplification, including all four influences.
    let mut totals = BTreeMap::<u16, f32>::new();
    for (joints, weights) in mesh.joints.iter().zip(&mesh.weights) {
        for (&j, &w) in joints.iter().zip(weights) {
            if w > 0. {
                *totals.entry(j).or_default() += w;
            }
        }
    }
    let mut important: Vec<_> = totals.into_iter().collect();
    important.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    important.truncate(8);
    let channels = 5 + important.len();
    let mut attrs = Vec::with_capacity(channels * mesh.positions.len());
    for i in 0..mesh.positions.len() {
        attrs.extend(mesh.normals.get(i).copied().unwrap_or_default());
        attrs.extend(mesh.uv.get(i).copied().unwrap_or_default());
        for &(joint, _) in &important {
            attrs.push(
                mesh.joints[i]
                    .iter()
                    .zip(mesh.weights[i])
                    .filter(|(j, _)| **j == joint)
                    .map(|(_, w)| w)
                    .sum(),
            );
        }
    }
    let mut weights = vec![0.035, 0.035, 0.035, 0.1, 0.1];
    weights.resize(channels, 0.1);
    let result = simplify_with_attributes(
        &mesh.indices,
        Positions::from_packed(&mesh.positions),
        Attributes::from_interleaved(&attrs, mesh.positions.len(), channels, channels, 0).ok()?,
        &weights,
        None,
        SimplifySettings {
            target_index_count: (mesh.indices.len() / (if level == 1 { 6 } else { 18 })).max(1) * 3,
            target_error: if level == 1 { 0.025 } else { 0.08 },
            options: SimplifyOptions::default(),
        },
        &mut Workspace::default(),
    )
    .ok()?;
    if result.indices.is_empty() || result.indices.len() >= mesh.indices.len() {
        return None;
    }
    let mut compact = Mesh {
        positions: vec![],
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
        indices: Vec::with_capacity(result.indices.len()),
    };
    let mut remap = vec![u32::MAX; mesh.positions.len()];
    for id in result.indices {
        let i = id as usize;
        if remap[i] == u32::MAX {
            remap[i] = compact.positions.len() as u32;
            compact.positions.push(mesh.positions[i]);
            compact
                .normals
                .push(mesh.normals.get(i).copied().unwrap_or_default());
            compact.uv.push(mesh.uv.get(i).copied().unwrap_or_default());
            compact.joints.push(mesh.joints[i]);
            compact.weights.push(mesh.weights[i]);
        }
        compact.indices.push(remap[i]);
    }
    (compact.positions.len() < mesh.positions.len()).then(|| Arc::new(compact))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switching_compact_topology_invalidates_motion_for_one_frame() -> Result<()> {
        let mut world = World::default();
        let mut mesh = Mesh {
            positions: vec![],
            normals: vec![],
            uv: vec![],
            indices: vec![],
            joints: vec![],
            weights: vec![],
        };
        for y in 0..17 {
            for x in 0..17 {
                mesh.positions
                    .push([x as f32 / 8. - 1., y as f32 / 8. - 1., 0.]);
                mesh.normals.push([0., 0., 1.]);
                mesh.joints.push([0; 4]);
                mesh.weights.push([1., 0., 0., 0.]);
                let i = y * 17 + x;
                if x < 16 && y < 16 {
                    mesh.indices.extend([i, i + 1, i + 18, i, i + 18, i + 17]);
                }
            }
        }
        let asset = world.spawn(Entity {
            mesh: Some(Arc::new(mesh)),
            ..Default::default()
        });
        let joint = world.spawn(Entity::default());
        let skin = world.spawn(Entity {
            skin: Some(Box::new(Skin {
                joints: vec![joint],
                inverse_bind: vec![Mat4::IDENTITY],
            })),
            ..Default::default()
        });
        let object = world.spawn(Entity {
            instance: Some(Instance::new(asset, None)),
            skin_binding: Some(skin),
            ..Default::default()
        });
        let mut extractor = SceneExtractor::default();
        let technique: Arc<dyn Technique> = Arc::new(Forward::default());
        let mut sequence = post::Sequence::default();
        let mut post = post::Settings::default();
        post.select_view(post::DebugView::Motion);
        for (enabled, previous) in [(false, false), (true, false), (true, true), (false, false)] {
            world.set_setting(
                object,
                SkinnedLodSettings::KEY,
                serde_json::json!({
                    "enabled": enabled, "medium_pixels": 1000, "coarse_pixels": 1000
                }),
            );
            let mut s =
                extractor.snapshot(&world, Camera::default(), [128, 128], Default::default())?;
            sequence.assign(post, &technique, &mut s);
            let graph = technique.build(&s)?;
            assert_eq!(
                graph.geometry.skinned_surfaces[&object].vertex_count < 289,
                enabled
            );
            assert_eq!(
                graph
                    .passes
                    .iter()
                    .any(|p| p.name == "GPU skin previous positions"),
                previous
            );
        }
        Ok(())
    }

    #[test]
    fn joint_bounds_follow_animation_and_keep_offscreen_shadow_casters() -> Result<()> {
        let mut world = World::default();
        let mesh = world.spawn(Entity {
            mesh: Some(Arc::new(Mesh {
                positions: vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]],
                normals: vec![],
                uv: vec![],
                indices: vec![0, 1, 2],
                joints: vec![[0; 4]; 3],
                weights: vec![[1., 0., 0., 0.]; 3],
            })),
            ..Default::default()
        });
        let joint = world.spawn(Entity::default());
        let skeleton = world.spawn(Entity {
            skin: Some(Box::new(Skin {
                joints: vec![joint],
                inverse_bind: vec![Mat4::IDENTITY],
            })),
            ..Default::default()
        });
        world.spawn(Entity {
            instance: Some(Instance::new(mesh, None)),
            skin_binding: Some(skeleton),
            ..Default::default()
        });
        let camera = Camera {
            target: Vec3::ZERO,
            distance: 5.,
            yaw: 0.,
            pitch: 0.,
            near_floor: 0.,
        };
        let extent = [256, 256];
        let shadow = crate::render::lighting::shadows::VsmConfig::default();
        let mut extractor = SceneExtractor::default();
        for (distance, visible, casts) in
            [(0., true, true), (12., false, true), (300., false, false)]
        {
            world.set_local(joint, Mat4::from_translation(Vec3::X * distance))?;
            let s = extractor.snapshot(&world, camera, extent, Default::default())?;
            let i = &s.scene.instances()[0];
            let mesh = &s.scene.meshes()[&i.mesh].mesh;
            let lods = SkinnedLods::new(mesh).unwrap();
            let view = lods.view(
                i,
                camera.view_projection(extent),
                extent,
                Default::default(),
            );
            let (lo, hi) = view.world_bounds.unwrap();
            assert_eq!(view.visible, visible);
            assert!((lo.x - (distance - 1.)).abs() < 1e-4 && (hi.x - (distance + 1.)).abs() < 1e-4);
            assert_eq!(
                shadow
                    .caster_coverage()
                    .intersects_caster(camera.eye(), lo, hi),
                casts
            );
            let graph = build_frame_with_post(
                &s,
                Atlas::cached(&s.scene)?,
                |g, targets| {
                    g.geometry.skinned_shadow_views = Some(vec![shadow.caster_coverage()]);
                    Forward::default().draw_subset(g, targets, &s, |_| true)
                },
                |_, _| Ok(()),
                |_, _| Ok(()),
            )?;
            assert_eq!(graph.geometry.skinned_surfaces.contains_key(&i.id), casts);
            assert_eq!(graph.geometry.culled_skinned.contains(&i.id), !casts);
            let full = lods.view(
                i,
                camera.view_projection(extent),
                extent,
                SkinnedLodSettings {
                    enabled: false,
                    ..Default::default()
                },
            );
            assert!(full.visible && full.level == 0);
        }
        let owner = world.spawn(Entity::default());
        world.set_setting(
            owner,
            SkinnedLodSettings::KEY,
            serde_json::json!({"coarse_pixels": 120, "medium_pixels": 50}),
        );
        assert!(
            extractor
                .snapshot(&world, camera, extent, Default::default())
                .is_err()
        );
        Ok(())
    }
}
