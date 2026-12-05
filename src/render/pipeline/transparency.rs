//! Alpha-tested visibility and depth-ordered, linear-light glTF transparency.
use crate::render::*;

pub(in crate::render) struct BlendSurface {
    pub item: u32,
    pub triangles: u32,
    pub facing: u32,
}

pub(in crate::render) fn mask(
    g: &mut FrameGraph,
    t: &mut DrawContext,
    s: &Snapshot,
    surface: SurfaceBuffers,
    draw: BlendSurface,
    material: SurfaceInstance,
    cutoff: f32,
) {
    let [offset, width, height, _] = material.tex;
    let settings = [
        offset,
        width,
        height,
        draw.facing,
        material.color[3].to_bits(),
        cutoff.to_bits(),
    ];
    let settings = g.input(
        "Alpha mask material",
        bytemuck::bytes_of(&settings).to_vec(),
    );
    let mut push =
        bytemuck::bytes_of(&(s.view_projection() * surface.model).to_cols_array()).to_vec();
    push.extend(bytemuck::bytes_of(&[
        draw.item,
        surface.count,
        surface.vertex_offset,
    ]));
    let groups = surface.count.div_ceil(32);
    g.pass(
        "Alpha-tested mesh visibility",
        Op::Draw {
            program: Dispatch {
                shader: Shader::Mesh(spirv!("alpha_mask.mesh"), spirv!("alpha_mask.frag")),
                bindings: vec![
                    (surface.vertices, Access::Mesh),
                    (surface.faces, Access::Mesh),
                    (t.materials.texture, Access::Fragment),
                    (settings, Access::Fragment),
                ],
                push,
            },
            color: t.targets.ids,
            depth: t.targets.depth,
            clear: t.targets.clear,
            count: DrawCount::Mesh([groups.min(32768), groups.div_ceil(32768), 1]),
        },
    );
    t.targets.clear = false;
}

pub(super) fn composite(
    g: &mut FrameGraph,
    s: &Snapshot,
    inputs: ResolveInputs,
    color: Resource,
    atlas: Resource,
    blended: &[BlendSurface],
) -> Result<()> {
    use Access::{ComputeRead as R, ComputeReadWrite as RW, ComputeWrite as W};
    if blended.is_empty() {
        return Ok(());
    }
    let mut count = 0u32;
    let mut draws = Vec::with_capacity(blended.len());
    for draw in blended {
        count = count
            .checked_add(draw.triangles)
            .ok_or_else(|| anyhow::anyhow!("transparent triangle count overflow"))?;
        draws.push([count, draw.item, draw.facing, 0]);
    }
    let [w, h] = s.extent;
    let tiles = w.div_ceil(16) as usize * h.div_ceil(16) as usize;
    let draws = g.input(
        "Transparent surfaces",
        bytemuck::cast_slice(&draws).to_vec(),
    );
    let triangles = g.local_buffer("Transparent projected triangles", count as usize * 64);
    let counts = g.input("Transparent tile counts", vec![0; tiles * 4]);
    g.prefer_local_buffer(counts);
    // Overflow tiles scan the full triangle list. Keep a fixed per-tile cap to avoid buffer resize churn.
    let capacity = 64u32;
    let entries = g.local_buffer("Transparent tile references", tiles * capacity as usize * 4);
    let groups = count.div_ceil(64);
    g.pass_in(
        PassPhase::Shade,
        "Bin transparent triangles",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(spirv!("blend_bins.comp")),
                bindings: vec![
                    (triangles, W),
                    (inputs.objects, R),
                    (counts, RW),
                    (inputs.addresses, R),
                    (inputs.camera, R),
                    (entries, W),
                    (draws, R),
                ],
                push: bytemuck::bytes_of(&[blended.len() as u32, capacity]).to_vec(),
            },
            groups: [groups.min(32768), groups.div_ceil(32768), 1],
        },
    );
    let lights = s.scene.lights.bind(g);
    let mut bindings = vec![
        (inputs.depth, Access::ComputeSample),
        (inputs.objects, R),
        (counts, R),
        (inputs.addresses, R),
        (inputs.camera, R),
        (entries, R),
        (triangles, R),
        (atlas, R),
        (lights, R),
        (color, RW),
    ];
    if let Some(motion) = inputs.motion {
        bindings.push((motion, RW));
    }
    let shader: &[u8] = if inputs.motion.is_some() {
        spirv!("blend_resolve_motion.comp")
    } else {
        spirv!("blend_resolve.comp")
    };
    g.pass_in(
        PassPhase::Shade,
        "Composite transparent surfaces",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(shader),
                bindings,
                push: bytemuck::bytes_of(&[count, capacity, u32::from(s.scene.lights.present)])
                    .to_vec(),
            },
            groups: [w.div_ceil(8), h.div_ceil(8), 1],
        },
    );
    Ok(())
}

pub(in crate::render) fn prewarm(shaders: &mut Vec<crate::rdg::Shader>) {
    use crate::{rdg::Shader, render::spirv};
    shaders.extend([
        Shader::Mesh(spirv!("alpha_mask.mesh"), spirv!("alpha_mask.frag")),
        Shader::Compute(spirv!("blend_bins.comp")),
        Shader::Compute(spirv!("blend_resolve.comp")),
        Shader::Compute(spirv!("blend_resolve_motion.comp")),
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn editing_coverage_reroutes_baked_meshes_and_old_materials_stay_opaque() -> Result<()> {
        let mut data = serde_json::to_value(Material::default())?;
        data.as_object_mut().unwrap().remove("alpha_mode");
        let legacy: Material = serde_json::from_value(data)?;
        assert_eq!(legacy.alpha_mode, AlphaMode::Opaque);
        let mut world = World::default();
        let mesh = world.spawn(Entity {
            mesh: Some(Arc::new(crate::assets::primitives::sphere(16, 16))),
            ..Default::default()
        });
        let material = world.spawn(Entity {
            material: Some(Box::new(legacy.clone())),
            ..Default::default()
        });
        world.spawn(Entity {
            instance: Some(Instance::new(mesh, Some(material))),
            ..Default::default()
        });
        clusters::prepare(&mut world)?;
        let mut extractor = SceneExtractor::default();
        for mode in [
            AlphaMode::Opaque,
            AlphaMode::Blend,
            AlphaMode::Mask { cutoff: 0.5 },
            AlphaMode::Opaque,
        ] {
            world.set_material(
                material,
                Material {
                    alpha_mode: mode,
                    ..legacy.clone()
                },
            )?;
            let view =
                extractor.snapshot(&world, Camera::default(), [32, 32], Default::default())?;
            let clustered = mode == AlphaMode::Opaque;
            assert_eq!(
                view.scene.routes.groups.contains_key(&MeshId(mesh)),
                clustered
            );
            assert_eq!(view.scene.routes.ordinary.len(), usize::from(!clustered));
            let plan = Forward::default().build(&view)?.compile()?;
            let has = |name: &str| plan.graph().passes.iter().any(|p| p.name == name);
            assert_eq!(
                has("Composite transparent surfaces"),
                mode == AlphaMode::Blend
            );
            assert_eq!(
                has("Alpha-tested mesh visibility"),
                matches!(mode, AlphaMode::Mask { .. })
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 with mesh shaders and descriptor heaps"]
    fn crossing_surfaces_and_more_fragments_than_tile_capacity() -> Result<()> {
        let mut gpu = crate::rhi::Backend::open()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let shade = |color: [f32; 4]| Material {
            alpha_mode: AlphaMode::Blend,
            base_color: color,
            ..Default::default()
        };
        let build = |layers: &[(f32, f32, Material)], temporal: bool| -> Result<FrameGraph> {
            let mut world = World::default();
            world.spawn(Entity {
                light: Some(Box::new(Light::directional([1.; 3], 0.))),
                ..Default::default()
            });
            for (z, slope, material) in layers {
                let quad = world.spawn(Entity {
                    mesh: Some(Arc::new(Mesh {
                        positions: vec![
                            [-2., -2., z - slope],
                            [2., -2., z + slope],
                            [2., 2., z + slope],
                            [-2., 2., z - slope],
                        ],
                        normals: vec![[0., 0., 1.]; 4],
                        uv: vec![],
                        indices: vec![0, 1, 2, 0, 2, 3],
                        joints: vec![],
                        weights: vec![],
                    })),
                    ..Default::default()
                });
                let mat = world.spawn(Entity {
                    material: Some(Box::new(material.clone())),
                    ..Default::default()
                });
                world.spawn(Entity {
                    instance: Some(Instance::new(quad, Some(mat))),
                    ..Default::default()
                });
            }
            let camera = Camera {
                yaw: 0.,
                pitch: 0.,
                distance: 4.,
                ..Default::default()
            };
            let mut s = Snapshot::new(&world, camera, [32, 32], Default::default())?;
            let forward = Forward::default();
            if temporal {
                let technique: Arc<dyn Technique> = Arc::new(Forward::default());
                let mut settings = post::Settings::default();
                settings.select(post::Mode::Taa);
                post::Sequence::default().assign(settings, &technique, &mut s);
            }
            crate::render::pipeline::build_frame_with_lighting(
                &s,
                Atlas::cached(&s.scene)?,
                |g, t| forward.draw_subset(g, t, &s, |_| true),
                |_, _| Ok(Default::default()),
                |_, _| Ok(()),
                |_, _| Ok(()),
            )
        };
        let mut render = |layers: &[(f32, f32, Material)]| -> Result<Vec<u8>> {
            Ok(gpu.execute(build(layers, false)?.compile()?, &pool)?.pixels)
        };
        let red = shade([1., 0., 0., 0.5]);
        let blue = shade([0., 0., 1., 0.5]);
        let layers = [(0., 1., red.clone()), (0., -1., blue.clone())];
        let pixels = render(&layers)?;
        assert_eq!(pixels, render(&[layers[1].clone(), layers[0].clone()])?);
        let rgb = |pixels: &[u8], x: usize, y: usize| {
            let offset = (32 * y + x) * 4;
            [pixels[offset + 2], pixels[offset + 1], pixels[offset]]
        };
        let left = rgb(&pixels, 8, 16);
        let right = rgb(&pixels, 24, 16);
        assert!(
            left[2] > left[0] && right[0] > right[2],
            "intersecting layers: {left:?}, {right:?}"
        );

        // 70 candidate triangles per tile, 35 distinct fragments per pixel. Compare
        // against analytic linear source-over, also at the quads' shared diagonal.
        let layers: Vec<_> = (0..35)
            .map(|i| (-0.5 + 0.02 * i as f32, 0., shade([1., 0., 0., 0.04])))
            .collect();
        let deep = render(&layers)?;
        let opaque = render(&[(
            0.,
            0.,
            Material {
                alpha_mode: AlphaMode::Opaque,
                ..shade([1., 0., 0., 1.])
            },
        )])?;
        let background = render(&[(0., 0., shade([1., 0., 0., 0.]))])?;
        let cutout = |alpha| Material {
            alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
            ..shade([1., 0., 0., alpha])
        };
        assert_eq!(render(&[(0., 0., cutout(0.49))])?, background);
        assert_eq!(render(&[(0., 0., cutout(0.5))])?, opaque);
        let blend_source = render(&[(0., 0., shade([1., 0., 0., 1.]))])?;
        let through = 0.96_f32.powi(35);
        // Recover scene radiance from the displayed opaque/background samples.
        let linear = |b: u8| {
            let s = f32::from(b) / 255.;
            let y = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
            let a = 2.51 - 2.43 * y;
            let b = 0.03 - 0.59 * y;
            ((b * b + 4. * a * 0.14 * y).sqrt() - b) / (2. * a)
        };
        let display = |x: f32| {
            let y = (x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0., 1.);
            255. * if y <= 0.0031308 {
                12.92 * y
            } else {
                1.055 * y.powf(1. / 2.4) - 0.055
            }
        };
        for (x, y) in [(8, 16), (15, 16), (24, 16)] {
            let actual = rgb(&deep, x, y);
            let dst = rgb(&background, x, y);
            let src = rgb(&blend_source, x, y);
            assert!(src[0] > dst[0], "blend surface has a crack at ({x},{y})");
            for i in 0..3 {
                let expected = display((1. - through) * linear(src[i]) + through * linear(dst[i]));
                assert!(
                    (f32::from(actual[i]) - expected).abs() <= 2.,
                    "pixel ({x},{y}) channel {i}: actual {actual:?}, expected {expected}, source {src:?}, background {dst:?}, opaque {:?}",
                    rgb(&opaque, x, y)
                );
            }
        }
        {
            let mut graph = build(&[(0., 0., red.clone())], true)?;
            let motion = graph.products.motion.unwrap();
            graph.set_output(motion);
            let pixels = gpu.execute(graph.compile()?, &pool)?.pixels;
            assert_eq!(f32::from_ne_bytes(pixels[8..12].try_into()?), -1.);
            assert_eq!(u32::from_ne_bytes(pixels[16..20].try_into()?), 1);
            assert_eq!(u32::from_ne_bytes(pixels[20..24].try_into()?), 4);
        }
        Ok(())
    }
}
