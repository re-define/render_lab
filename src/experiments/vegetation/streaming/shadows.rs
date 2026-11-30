//! Receiver-driven directional shadow pages for the streamed forest.
use super::*;
use crate::scene::regions::ProxySet;
use Access::{
    ComputeRead as R, ComputeReadWrite as RW, ComputeSample as SAMPLE, ComputeWrite as W,
};
use glam::{IVec2, Vec2};
use std::collections::BTreeMap;

const LEVELS: usize = 5;
const GRID: usize = 8;
const TILE: usize = 64;
const SLOTS: usize = 128;
const UPDATES: usize = 80;
const PAGES: usize = LEVELS * GRID * GRID;
const BASE_METRES: f32 = 2.;
type Key = (usize, i32, i32);

fn light_space() -> Mat4 {
    let sun = Vec3::new(-0.35, 0.82, 0.51).normalize();
    Mat4::look_to_rh(Vec3::ZERO, -sun, Vec3::Y)
}
fn page_width(level: usize) -> f32 {
    BASE_METRES * (1 << level) as f32
}
fn page_xy(p: Vec2, level: usize) -> IVec2 {
    (p / page_width(level)).floor().as_ivec2()
}

#[derive(Default)]
struct Bin {
    members: Vec<u32>,
    revision: u32,
}

#[derive(Default)]
pub(super) struct ShadowCasters {
    proxies: Option<ProxySet>,
    trees: Vec<(u64, Mat4)>,
    vertices: Arc<[u8]>,
    bins: BTreeMap<Key, Bin>,
    revision: u32,
}
impl ShadowCasters {
    /// Page revisions depend on every intersecting caster, including trees outside the main frustum.
    fn refresh(&mut self, proxies: &ProxySet, mesh: u64) -> Result<()> {
        if self
            .proxies
            .as_ref()
            .is_some_and(|old| Arc::ptr_eq(old, proxies))
        {
            return Ok(());
        }
        let mut trees: Vec<_> = proxies
            .iter()
            .flat_map(|batch| batch.iter())
            .filter(|p| p.mesh == mesh)
            .map(|p| (p.id, p.model))
            .collect();
        trees.sort_unstable_by_key(|t| t.0);
        if self.proxies.is_some() && trees == self.trees {
            self.proxies = Some(proxies.clone());
            return Ok(());
        }
        let revision = self
            .revision
            .checked_add(1)
            .context("shadow caster revision overflow")?;
        let mut vertices = Vec::new();
        let mut bins = BTreeMap::<Key, Bin>::new();
        // Use the same octahedron as the original forest shadow pass.
        let corners = [
            Vec3::Y,
            Vec3::X,
            Vec3::Z,
            Vec3::NEG_X,
            Vec3::NEG_Z,
            Vec3::NEG_Y,
        ];
        for (i, (_, m)) in trees.iter().enumerate() {
            let to_light = light_space() * *m;
            let mut min = Vec2::splat(f32::INFINITY);
            let mut max = Vec2::splat(f32::NEG_INFINITY);
            for c in corners {
                let p = to_light.transform_point3(Vec3::Y * 4. + c * Vec3::new(2.1, 3.7, 2.1));
                min = min.min(p.truncate());
                max = max.max(p.truncate());
                vertices.push(p.extend(1.).to_array());
            }
            for level in 0..LEVELS {
                let lo = page_xy(min, level);
                let hi = page_xy(max, level);
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        bins.entry((level, x, y))
                            .or_default()
                            .members
                            .push(i as u32);
                    }
                }
            }
        }
        for (key, bin) in &mut bins {
            bin.revision = self
                .bins
                .get(key)
                .filter(|old| {
                    old.members
                        .iter()
                        .map(|&i| &self.trees[i as usize])
                        .eq(bin.members.iter().map(|&i| &trees[i as usize]))
                })
                .map_or(revision, |old| old.revision);
        }
        if vertices.is_empty() {
            vertices.push([0.; 4]);
        }
        self.vertices = bytemuck::cast_slice(&vertices).into();
        self.trees = trees;
        self.bins = bins;
        self.revision = revision;
        self.proxies = Some(proxies.clone());
        Ok(())
    }
    pub fn install(
        &mut self,
        g: &mut FrameGraph,
        s: &Snapshot,
        mesh: u64,
        generation: u64,
        (depth, actor): (Resource, Option<Resource>),
        stats: Resource,
    ) -> Result<ShadowMap> {
        self.refresh(&s.region_proxies, mesh)?;
        let basis = light_space();
        let center = basis.transform_point3(s.camera.eye()).truncate();
        let mut frame = bytemuck::bytes_of(&basis.to_cols_array()).to_vec();
        frame.extend(bytemuck::bytes_of(
            &s.view_projection().inverse().to_cols_array(),
        ));
        let mut bins = Vec::with_capacity(PAGES);
        let mut indices = Vec::<u32>::new();
        for level in 0..LEVELS {
            let origin = page_xy(center, level) - IVec2::splat(GRID as i32 / 2);
            frame.extend(bytemuck::bytes_of(&[
                origin.x,
                origin.y,
                page_width(level).to_bits() as i32,
                0,
            ]));
            for y in 0..GRID {
                for x in 0..GRID {
                    let mut row = [indices.len() as u32, 0, 0, 0];
                    if let Some(bin) =
                        self.bins
                            .get(&(level, origin.x + x as i32, origin.y + y as i32))
                    {
                        row[1] = bin.members.len() as u32;
                        row[2] = bin.revision;
                        indices.extend(&bin.members);
                    }
                    bins.push(row);
                }
            }
        }
        if indices.is_empty() {
            indices.push(0);
        }
        frame.extend(bytemuck::bytes_of(&[
            GRID as u32,
            TILE as u32,
            SLOTS as u32,
            UPDATES as u32,
        ]));
        let frame = g.input("Directional shadow clipmaps", frame);
        let bins = g.input(
            "Virtual shadow caster ranges",
            bytemuck::cast_slice(&bins).to_vec(),
        );
        let members = g.input(
            "Virtual shadow caster indices",
            bytemuck::cast_slice(&indices).to_vec(),
        );
        let vertices = root(g, "Directional shadow caster vertices", &self.vertices);
        let requests = g.input(
            "Visible virtual shadow pages",
            vec![0; PAGES.div_ceil(32) * 4],
        );
        let table = g.local_buffer("Virtual shadow page table", PAGES * 4);
        let dirty = g.local_buffer("Dirty virtual shadow pages", SLOTS * 8);
        let args = g.input("Shadow page indirect commands", vec![0; 24]);
        // RHI keeps distinct histories and timeline waits for the main and secondary views.
        let key = 0x5653_4d00_0000_0000u64 ^ generation.rotate_left(1);
        let tags = g.geometry_history("Physical shadow page identities", key, SLOTS * 16);
        let pool = g.geometry_history("Physical shadow depths", key ^ 1, SLOTS * TILE * TILE * 4);
        g.prefer_local_buffer(pool);
        let mut inputs = vec![(frame, R), (requests, RW), (depth, SAMPLE)];
        let shader: &'static [u8] = if let Some(actor) = actor {
            inputs.push((actor, SAMPLE));
            spv!("vsm_actor_mark.comp")
        } else {
            spv!("vsm_mark.comp")
        };
        compute(
            g,
            "VSM mark receivers",
            shader,
            &inputs,
            &[],
            [s.extent[0].div_ceil(8), s.extent[1].div_ceil(8), 1],
        );
        compute(
            g,
            "VSM allocate physical pages",
            spv!("vsm_allocate.comp"),
            &[
                (frame, R),
                (requests, R),
                (bins, R),
                (tags, RW),
                (table, W),
                (dirty, W),
                (args, W),
                (stats, RW),
            ],
            &[],
            [1, 1, 1],
        );
        for (name, shader, offset, bindings) in [
            (
                "VSM clear dirty pages",
                spv!("vsm_clear.comp").as_slice(),
                0,
                vec![(frame, R), (dirty, R), (pool, RW)],
            ),
            (
                "VSM rasterize dirty pages",
                spv!("vsm_raster.comp").as_slice(),
                12,
                vec![
                    (frame, R),
                    (dirty, R),
                    (bins, R),
                    (members, R),
                    (vertices, R),
                    (pool, RW),
                ],
            ),
        ] {
            g.pass(
                name,
                Op::ComputeIndirect {
                    program: Dispatch {
                        shader: Shader::Compute(shader),
                        bindings,
                        push: vec![],
                    },
                    args,
                    offset,
                },
            );
        }
        Ok(ShadowMap { frame, table, pool })
    }
}
pub(super) struct ShadowMap {
    pub frame: Resource,
    pub table: Resource,
    pub pool: Resource,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::regions::Proxy;
    fn trees(list: &[(u64, Vec3)]) -> ProxySet {
        Arc::new(vec![
            list.iter()
                .map(|&(id, pos)| Proxy {
                    id,
                    mesh: 1,
                    model: Mat4::from_translation(pos),
                })
                .collect(),
        ])
    }
    #[test]
    fn absolute_page_versions_follow_caster_footprints() -> Result<()> {
        let mut c = ShadowCasters::default();
        let far = Vec3::X * 40.;
        c.refresh(&trees(&[(1, Vec3::ZERO), (2, far)]), 1)?;
        let initial = c.revision;
        c.refresh(&trees(&[(2, far), (1, Vec3::ZERO)]), 1)?;
        assert_eq!(c.revision, initial);
        let key = |w| {
            let xy = page_xy(
                light_space().transform_point3(w + 4. * Vec3::Y).truncate(),
                0,
            );
            (0, xy.x, xy.y)
        };
        c.refresh(&trees(&[(1, Vec3::X * 0.1), (2, far)]), 1)?;
        assert_ne!(c.bins[&key(Vec3::ZERO)].revision, initial);
        assert_eq!(c.bins[&key(far)].revision, initial);
        c.refresh(&trees(&[(2, far)]), 1)?;
        assert!(!c.bins.contains_key(&key(Vec3::ZERO)));
        assert_eq!(c.bins[&key(far)].revision, initial);
        Ok(())
    }
    #[test]
    #[ignore = "requires Vulkan descriptor heaps"]
    fn shadow_allocator_preserves_coarse_coverage_under_pressure() -> Result<()> {
        let mut gpu = crate::rhi::Backend::open()?;
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        for (hits, updates) in [(0, 80), (80, 48), (128, 0)] {
            let mut g = FrameGraph::new([PAGES as u32, 1]);
            let mut config = vec![0u32; 32 + LEVELS * 4];
            config.extend([GRID as u32, TILE as u32, SLOTS as u32, UPDATES as u32]);
            let frame = g.input("clipmaps", bytemuck::cast_slice(&config).to_vec());
            let requests = g.input("requested", vec![255; PAGES / 8]);
            let bins = g.input(
                "casters",
                bytemuck::cast_slice(&vec![[0u32, 1, 1, 0]; PAGES]).to_vec(),
            );
            let tags = g.geometry_history("cached keys", 0x71, SLOTS * 16);
            let table = g.input("page table", vec![0; PAGES * 4]);
            let dirty = g.local_buffer("dirty", SLOTS * 8);
            let args = g.input("dispatch", vec![0; 24]);
            let stats = g.input("stats", vec![0; 116]);
            compute(
                &mut g,
                "allocate",
                spv!("vsm_allocate.comp"),
                &[
                    (frame, R),
                    (requests, R),
                    (bins, R),
                    (tags, RW),
                    (table, W),
                    (dirty, W),
                    (args, W),
                    (stats, RW),
                ],
                &[],
                [1, 1, 1],
            );
            g.pass(
                "counters",
                Op::Counters {
                    buffer: stats,
                    first: 21,
                    labels: vec!["requests", "hits", "updates", "empty", "deferred"],
                },
            );
            g.set_output(table);
            let f = gpu.execute(g.compile()?, &workers)?;
            assert_eq!(f.counters["hits"], hits);
            assert_eq!(f.counters["updates"], updates);
            assert_eq!(f.counters["deferred"], PAGES as u64 - hits - updates);
            let slots: Vec<_> = f
                .pixels
                .chunks_exact(4)
                .map(|v| u32::from_ne_bytes(v.try_into().unwrap()))
                .collect();
            assert!(
                slots[(LEVELS - 1) * GRID * GRID..]
                    .iter()
                    .all(|&s| s > 0 && s <= SLOTS as u32)
            );
            let assigned: std::collections::BTreeSet<_> =
                slots.into_iter().filter(|&s| s != 0).collect();
            assert_eq!(assigned.len() as u64, hits + updates);
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires Vulkan descriptor heaps"]
    fn virtual_shadow_pages_survive_camera_motion_and_invalidate_changed_casters() -> Result<()> {
        let mut cache = ShadowCasters::default();
        let gpu = &mut crate::rhi::Backend::open()?;
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let sun = Vec3::new(-0.35, 0.82, 0.51);
        let point = Vec3::Y * 4. - sun * (4. / sun.y);
        let mut camera = Camera {
            near_floor: 0.,
            target: point,
            distance: 7.,
            pitch: 0.8,
            yaw: 0.,
        };
        let mut render = |camera: Camera, trees: ProxySet| -> Result<(u32, u64, u64)> {
            let extent = [33u32, 33];
            let mut snap = Snapshot::new(
                &World::default(),
                camera,
                extent,
                Arc::new(crate::render::MaterialPrograms::default()),
            )?;
            snap.region_proxies = trees;
            let mut g = FrameGraph::new(extent);
            g.display_extent = Some([1, 1]);
            let far = g.input(
                "Sky depth",
                bytemuck::cast_slice(&vec![1f32; 33 * 33]).to_vec(),
            );
            let depth = g.resource("Test scene depth", Storage::Depth);
            g.pass(
                "Clear depth",
                Op::WritePixels {
                    buffer: far,
                    image: depth,
                },
            );
            let stats = g.input("Shadow counters", vec![0; 116]);
            let map = cache.install(&mut g, &snap, 1, 7, (depth, None), stats)?;
            let pts = g.input(
                "Receiver",
                bytemuck::bytes_of(&point.extend(1.).to_array()).to_vec(),
            );
            let result = g.input("Visibility at receiver", vec![0; 4]);
            compute(
                &mut g,
                "Read virtual shadow at receiver",
                spv!("vsm_probe.comp"),
                &[
                    (map.frame, R),
                    (map.table, R),
                    (map.pool, R),
                    (pts, R),
                    (result, W),
                ],
                &[],
                [1, 1, 1],
            );
            g.pass(
                "Inspect page updates",
                Op::Counters {
                    buffer: stats,
                    first: 22,
                    labels: vec!["hits", "updates"],
                },
            );
            g.set_output(result);
            let frame = gpu.execute(g.compile()?, &workers)?;
            Ok((
                u32::from_ne_bytes(frame.pixels.try_into().unwrap()),
                frame.counters["hits"],
                frame.counters["updates"],
            ))
        };
        let occluder = trees(&[(1, Vec3::ZERO)]);
        let (shade, _, dirty) = render(camera, occluder.clone())?;
        assert_eq!(shade & 511, 256 + 57);
        assert!(dirty > 0);
        let (_, hits, dirty) = render(camera, occluder.clone())?;
        assert!(hits > 0);
        assert_eq!(dirty, 0);
        camera.target.x += 1.;
        let (shade, hits, _) = render(camera, occluder)?;
        assert_eq!(shade & 511, 256 + 57);
        assert!(hits > 0);
        let (lit, _, _) = render(camera, trees(&[(1, Vec3::X * 15.)]))?;
        assert_eq!(lit & 511, 256 + 100);
        let (shade, _, dirty) = render(camera, trees(&[(1, Vec3::ZERO)]))?;
        assert_eq!(shade & 511, 256 + 57);
        assert!(dirty > 0);
        Ok(())
    }
}
