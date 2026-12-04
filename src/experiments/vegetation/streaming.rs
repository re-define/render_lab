//! World proxies feed a shared residency cache for the oak cut and bark material.
use crate::{
    experiments::assembly::{Primary, Registration},
    rdg::{Access, Dispatch, DrawCount, Op, Resource, Shader, Storage},
    render::{Camera, FrameGraph, Snapshot, Technique},
    scene::{
        Entity, World,
        regions::{Placement, Prototype, WorldIndex},
    },
    streaming::{Budget, Package, Streamer},
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use std::sync::{Arc, Mutex};
mod atlas;
mod cook;
mod spatial;
mod texture;
const KEY: &str = "lab.forest_stream";
const GRASS: u64 = 2;
const DRAW_PAGE_CHUNKS: u32 = 4096;
pub(in crate::experiments) const MODULE: Registration = Registration {
    key: KEY,
    root_writers: &[],
    primary: Primary::Visibility,
    restore: None,
    install: |world, a| {
        let (_, settings) = world
            .first_raw_component(KEY)
            .context("missing forest stream settings")?;
        let mesh = settings["prototype"]
            .as_u64()
            .context("forest stream proxy id")?;
        let cache_frames = settings["cache_frames"]
            .as_u64()
            .context("forest stream retention")?;
        let policy = crate::streaming::settings::Settings::load()?;
        let pixel_error = settings
            .get("pixel_error")
            .map(|v| v.as_f64().context("forest pixel_error must be numeric"))
            .transpose()?
            .unwrap_or(f64::from(policy.woodland.pixel_error)) as f32;
        ensure!(
            pixel_error.is_finite() && pixel_error > 0.,
            "forest pixel_error must be positive"
        );
        let upload_pages = std::env::var("RENDER_LAB_UPLOAD_PAGES")
            .ok()
            .map(|v| v.parse::<usize>())
            .transpose()?
            .unwrap_or(policy.pages.upload_pages);
        ensure!(
            upload_pages > 0 && upload_pages <= policy.woodland.pool_pages,
            "forest upload budget must fit in the configured pool"
        );
        let (data, package) = cook::open()?;
        a.camera = Some(woodland_camera(0.));
        a.camera_route = Some(crate::render::CameraRoute {
            seconds: 14.,
            sample: woodland_camera,
        });
        a.visibility.wrapper = Some(Box::new(move |inner| {
            Arc::new(Forest {
                inner,
                upload_pages,
                policy,
                mesh,
                cache_frames,
                pixel_error,
                data,
                package,
                active: Mutex::default(),
            })
        }));
        Ok(())
    },
};
mod world;
pub use world::{MAX_NPCS, woodland, woodland_camera, woodland_defaults, woodland_population};
#[derive(Clone, Copy)]
struct OakView {
    frame: Resource,
    models: Resource,
    count: u32,
    stats: Resource,
}
struct Active {
    atlas: atlas::TilePool,
    shadows: crate::render::lighting::shadows::ProxyCasters,
    stream: Streamer,
    brick_units: Vec<usize>,
    groups: Arc<[u8]>,
    chunks: Arc<[u8]>,
    parents: Arc<[u8]>,
    dependencies: Arc<[u8]>,
    nodes: Arc<[u8]>,
    seeds: Arc<[u8]>,
    order: Arc<[u8]>,
    roots: Arc<[u8]>,
}
struct Forest {
    upload_pages: usize,
    policy: crate::streaming::settings::Settings,
    inner: Arc<dyn Technique>,
    mesh: u64,
    cache_frames: u64,
    pixel_error: f32,
    data: cook::Cooked,
    package: Package,
    active: Mutex<Option<Active>>,
}
impl Forest {
    fn activate(&self) -> Result<Active> {
        let package = self.package.fresh_root_owners();
        let mut stream = Streamer::with_policy(
            vec![package],
            Budget {
                pool_pages: self.policy.woodland.pool_pages,
                upload_pages: self.upload_pages,
                ..self.policy.pages
            },
            self.policy,
        )?;
        stream.set_cache_frames(self.cache_frames);
        let d = &self.data;
        let (groups, dependencies) = d.feedback_dependencies();
        let (nodes, seeds) = spatial::Hierarchy::build(&groups).upload();
        let brick_units = d
            .chunks
            .iter()
            .filter(|c| c[3] & cook::BRICK != 0)
            .map(|c| d.groups[c[0] as usize][5])
            .filter(|&unit| unit != u32::MAX)
            .map(|unit| unit as usize)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        Ok(Active {
            brick_units,
            nodes,
            seeds,
            dependencies: bytemuck::cast_slice(&dependencies).into(),
            atlas: atlas::TilePool::default(),
            shadows: crate::render::lighting::shadows::ProxyCasters::new(
                crate::render::lighting::shadows::VsmConfig {
                    max_updates: self.policy.vsm_updates,
                    ..Default::default()
                },
            ),
            stream,
            groups: bytemuck::cast_slice(&groups).into(),
            chunks: bytemuck::cast_slice(&d.chunks).into(),
            parents: bytemuck::cast_slice(&d.parents).into(),
            order: bytemuck::cast_slice(&d.order).into(),
            roots: bytemuck::cast_slice(&d.roots).into(),
        })
    }
}
use crate::render::spirv as spv;
mod raster;
mod visibility;
fn compute(
    g: &mut FrameGraph,
    name: &str,
    shader: &'static [u8],
    bindings: &[(Resource, Access)],
    params: &[u32],
    groups: [u32; 3],
) {
    g.pass(
        name,
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(shader),
                bindings: bindings.to_vec(),
                push: bytemuck::cast_slice(params).to_vec(),
            },
            groups,
        },
    );
}
fn root(g: &mut FrameGraph, name: &str, data: &Arc<[u8]>) -> Resource {
    g.pinned_input(name, data.clone())
}
impl Technique for Forest {
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        self.inner.prewarm_shaders(shaders);
        shaders.extend([
            Shader::Compute(spv!("forest_stream_sky.comp")),
            Shader::Compute(spv!("forest_stream_bvh.comp")),
            Shader::Compute(spv!("forest_stream_cut.comp")),
            Shader::Compute(spv!("forest_stream_depth.comp")),
            Shader::Compute(spv!("forest_actor_depth.comp")),
            Shader::Compute(spv!("forest_stream_feedback.comp")),
            Shader::Compute(spv!("forest_stream_requests.comp")),
            Shader::Compute(spv!("forest_stream_ranges.comp")),
            Shader::Compute(spv!("forest_stream_draws.comp")),
            Shader::Compute(spv!("forest_stream_resolve.comp")),
            Shader::Compute(spv!("forest_actor_resolve.comp")),
            Shader::Compute(spv!("vsm_mark.comp")),
            Shader::Compute(spv!("vsm_actor_mark.comp")),
            Shader::Compute(spv!("vsm_allocate.comp")),
            Shader::Compute(spv!("vsm_clear.comp")),
            Shader::Compute(spv!("vsm_raster.comp")),
            Shader::Mesh(spv!("forest_brick.mesh"), spv!("forest_brick.frag")),
            Shader::Mesh(spv!("forest_stream.mesh"), spv!("forest_stream.frag")),
            Shader::Mesh(spv!("region_grass.mesh"), spv!("forest_stream.frag")),
        ]);
    }
    fn residency_views(&self, camera: Camera, out: &mut Vec<Vec3>) {
        out.push(camera.eye());
    }
    fn accepts_temporal_inputs(&self, _: &Snapshot) -> bool {
        false
    }
    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        use Access::{ComputeRead as R, ComputeReadWrite as RW, ComputeWrite as W, Mesh as M};
        let with_actors = !s.scene.instances().is_empty();
        let mut g = if with_actors {
            self.inner.build(s)?
        } else {
            FrameGraph::new(s.extent)
        };
        let actor_color = g.products().final_color;
        let actor_depth = g.products().depth;
        let [width, height] = s.extent;
        let mut state = self.active.lock().unwrap();
        let needed = !s.region_proxies.is_empty();
        if !needed {
            state.take();
        } else if state.is_none() {
            *state = Some(self.activate()?);
        }
        let vp = s.view_projection();
        let visible = |p: &crate::scene::regions::Proxy| {
            let local = p.model.w_axis.truncate() + Vec3::Y * 3.;
            if local.distance_squared(s.camera.eye()) > self.policy.woodland.tree_distance.powi(2) {
                return false;
            }
            let q = vp * local.extend(1.);
            let margin = 18. * p.model.x_axis.truncate().length();
            q.w + margin > 0. && q.x.abs() <= q.w + margin && q.y.abs() <= q.w + margin
        };
        let trees = s
            .region_proxies
            .iter()
            .flat_map(|b| b.in_frame(s.region_origin))
            .filter(|p| p.mesh == self.mesh);
        let models: Vec<_> = trees
            .filter(visible)
            .map(|p| p.model.to_cols_array())
            .collect();
        let grass: Vec<_> = s
            .region_proxies
            .iter()
            .flat_map(|b| b.in_frame(s.region_origin))
            .filter(|p| p.mesh == GRASS)
            .filter(visible)
            .map(|p| p.model.to_cols_array())
            .collect();
        let n = models.len() as u32;
        let out = g.local_buffer(
            "Forest displayed color",
            width as usize * height as usize * 4,
        );
        let mut drew_forest = false;
        let stats = g.input("Forest drawn primitives", vec![0; 30 * 4]);
        let mut metrics = [0u32; 11];
        if let Some(a) = state.as_mut() {
            let view = g.bind_stream(&mut a.stream, s);
            let mut units: Vec<_> = view
                .parts
                .iter()
                .map(|binding| {
                    let p = binding.as_ref().expect("forest parts are removed together");
                    [p.level as u32, p.first_page, p.word_offset, 0u32]
                })
                .collect();
            let tile_atlas = a.atlas.install(
                &mut g,
                view.table,
                view.generation,
                &mut units[..texture::TILES],
                |id| a.stream.priority(id),
            )?;
            let bits = g.stream_request_buffer(&a.stream);
            let u = g.input(
                "Resident forest units",
                bytemuck::cast_slice(&units).to_vec(),
            );
            metrics = [
                n,
                units[..texture::GROUND.first]
                    .iter()
                    .filter(|r| r[0] > 0)
                    .count() as u32,
                units[texture::TILES..].iter().filter(|r| r[0] > 0).count() as u32,
                view.uploads as u32,
                view.stats.reads as u32,
                view.stats.rereads as u32,
                view.stats.requested_bytes.min(u32::MAX as u64) as u32,
                (view.stats.first_use_p95_ms * 1000.) as u32,
                1,
                view.stats.reread_bytes.min(u32::MAX as u64) as u32,
                a.brick_units.iter().filter(|&&i| units[i][0] > 0).count() as u32,
            ];
            if n > 0 || !grass.is_empty() {
                let chunks = root(&mut g, "Forest draw chunks", &a.chunks);
                let roots = root(&mut g, "Pinned trunk and canopy roots", &a.roots);
                let models = g.input(
                    "Active oak transforms",
                    if n == 0 {
                        vec![0; 64]
                    } else {
                        bytemuck::cast_slice(&models).to_vec()
                    },
                );
                let n_groups = self.data.groups.len() as u32;
                let fade = self.policy.woodland.tree_distance.to_bits();
                let mut params =
                    bytemuck::cast_slice(&s.view_projection().to_cols_array()).to_vec();
                params.extend(bytemuck::bytes_of(
                    &s.camera
                        .eye()
                        .extend(height as f32 / (2. * 25f32.to_radians().tan() * self.pixel_error))
                        .to_array(),
                ));
                params.extend(bytemuck::bytes_of(&[width, height, n_groups, fade]));
                params.extend(bytemuck::cast_slice(&vp.inverse().to_cols_array()));
                let f = g.input("Forest camera", params);
                let oak = OakView {
                    frame: f,
                    models,
                    count: n,
                    stats,
                };
                let cut = visibility::Cut::select(&mut g, a, &self.data, oak, u)?;
                let (batches, jobs, args) = raster::Batches::install(
                    &mut g, &self.data, &view, roots, oak, chunks, cut.active,
                )?;
                let vis = g.resource("Forest hit material and UV", Storage::Color);
                let depth = g.resource("Forest depth", Storage::Depth);
                drew_forest = true;
                batches.rasterize(&mut g, false, oak, jobs, args, (vis, depth));
                if !grass.is_empty() {
                    let plants = g.input("Grass transforms", bytemuck::cast_slice(&grass).to_vec());
                    g.pass(
                        "Draw grass clumps",
                        Op::Draw {
                            program: Dispatch {
                                shader: Shader::Mesh(
                                    spv!("region_grass.mesh"),
                                    spv!("forest_stream.frag"),
                                ),
                                bindings: vec![(f, M), (plants, M)],
                                push: vec![],
                            },
                            color: vis,
                            depth,
                            clear: false,
                            count: DrawCount::Mesh([grass.len() as u32, 1, 1]),
                        },
                    );
                }
                batches.rasterize(&mut g, true, oak, jobs, args, (vis, depth));
                let shadow = a.shadows.install(
                    &mut g,
                    s,
                    self.mesh,
                    view.generation,
                    (depth, actor_depth),
                    Some(stats),
                )?;
                cut.feedback(&mut g, &a.dependencies, depth, actor_depth, bits);
                let textures = g.input(
                    "Virtual material descriptors",
                    bytemuck::cast_slice(&texture::TEXTURES.map(|t| t.descriptors())).to_vec(),
                );
                let mut inputs = vec![
                    (vis, Access::ComputeSample),
                    (tile_atlas, Access::ComputeSample),
                    (u, R),
                    (out, W),
                    (bits, RW),
                    (stats, RW),
                    (shadow.pool, R),
                    (shadow.frame, R),
                    (depth, Access::ComputeSample),
                    (textures, R),
                    (shadow.table, R),
                ];
                let shader: &'static [u8] =
                    if let (Some(actor), Some(actor_z)) = (actor_color, actor_depth) {
                        ensure!(
                            s.extent == s.output_extent(),
                            "forest composition needs native resolution"
                        );
                        inputs.extend([(actor_z, Access::ComputeSample), (actor, R)]);
                        spv!("forest_actor_resolve.comp")
                    } else {
                        spv!("forest_stream_resolve.comp")
                    };
                compute(
                    &mut g,
                    "Shade virtual forest materials",
                    shader,
                    &inputs,
                    &[],
                    [width.div_ceil(8), height.div_ceil(8), 1],
                );
            }
            g.observe_stream_requests(&a.stream, bits, s.secondary_view);
        }
        if !drew_forest {
            compute(
                &mut g,
                "Forest sky",
                spv!("forest_stream_sky.comp"),
                &[(out, W)],
                &[width, height],
                [width.div_ceil(8), height.div_ceil(8), 1],
            );
        }
        let counts = g.input(
            "Forest stream residency",
            bytemuck::bytes_of(&metrics).to_vec(),
        );
        g.pass(
            "Read forest residency",
            Op::Counters {
                buffer: counts,
                first: 0,
                labels: vec![
                    "forest oak instances",
                    "resident bark tiles",
                    "resident canopy groups",
                    "forest page uploads",
                    "forest reads",
                    "forest rereads",
                    "forest requested bytes",
                    "forest first use p95 us",
                    "oak cache active",
                    "forest reread bytes",
                    "resident voxel groups",
                ],
            },
        );
        g.pass(
            "Read selected oak cut",
            Op::Counters {
                buffer: stats,
                first: 0,
                labels: vec![
                    "trunk triangles",
                    "canopy triangles",
                    "coarse bark pixels",
                    "fine bark pixels",
                    "forest drawn chunks",
                    "forest nonempty draws",
                    "voxel chunk jobs",
                    "selected voxel bricks",
                    "visible voxel pixels",
                    "desired bark mask",
                    "sampled bark mask",
                    "coarse ground pixels",
                    "fine ground pixels",
                    "eligible group requests",
                    "occluded group requests",
                    "issued group requests",
                    "selected packet ranges",
                    "selected packet lanes",
                    "visited spatial nodes",
                    "pruned spatial nodes",
                    "unique canopy demands",
                    "VSM requested pages",
                    "VSM cache hits",
                    "VSM updated pages",
                    "VSM empty pages",
                    "VSM deferred pages",
                    "VSM parent pixels",
                    "VSM uncovered pixels",
                    "VSM shadowed pixels",
                    "streamed voxel pixels",
                ],
            },
        );
        g.set_output(if !drew_forest {
            actor_color.unwrap_or(out)
        } else {
            out
        });
        Ok(g)
    }
}
