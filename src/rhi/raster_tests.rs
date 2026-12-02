use super::*;
use crate::render::FrameGraph;
use glam::{Mat4, Vec3};

const MESH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/plain.mesh.spv"));
const FRAGMENT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/raster_color.frag.spv"));

fn raster_frame(format: RasterColor, read_depth: bool) -> FrameGraph {
    let mut graph = FrameGraph::new([1, 1]);
    let color = graph.resource(
        "RGBA",
        Storage::Image(ImageDesc::new([1, 1], format.into())),
    );
    let depth = graph.resource("Depth", Storage::Depth);
    let empty = [0_f32; 4];
    let vertices = [
        [-1., -1., 0., 0.],
        empty,
        [3., -1., 0., 0.],
        empty,
        [-1., 3., 0., 0.],
        empty,
    ];
    let positions = graph.input("Positions", bytemuck::cast_slice(&vertices).to_vec());
    let faces = graph.input("Face", bytemuck::bytes_of(&[0_u32, 1, 2, 0]).to_vec());
    let palette = [
        [0., 1., 0., 1.],
        [1., 0., 0., 0.5],
        [0., 0., 1., 0.5],
        [0.0625_f32, 0., 0.125, 0.125],
    ];
    let colors = graph.input("Palette", bytemuck::cast_slice(&palette).to_vec());
    for (i, (color_index, z, blend, depth_write)) in [
        (0_u32, 0.4, RasterBlend::Replace, true),
        (0, 0.5, RasterBlend::Replace, false), // Same pipeline stages and blend, different depth policy.
        (1, 0.2, RasterBlend::Replace, true),  // Occluded by the first triangle.
        (1, 0.9, RasterBlend::SourceOver, false),
        (2, 0.6, RasterBlend::SourceOver, false), // Still passes behind the red transparent layer.
        (3, 0.8, RasterBlend::Additive, false),
    ]
    .into_iter()
    .enumerate()
    {
        let mut push = vec![0; 4]; // Three descriptor indices precede the matrix at byte 16.
        push.extend(bytemuck::bytes_of(
            &Mat4::from_translation(Vec3::Z * z).to_cols_array(),
        ));
        push.extend(bytemuck::bytes_of(&[color_index, 1, 0]));
        graph.pass(
            "Raster",
            Op::Draw {
                program: Dispatch {
                    shader: Shader::MeshRaster(
                        MESH,
                        FRAGMENT,
                        RasterState {
                            color: format,
                            blend,
                            depth_write,
                        },
                    ),
                    bindings: vec![
                        (positions, Access::Mesh),
                        (faces, Access::Mesh),
                        (colors, Access::Fragment),
                    ],
                    push,
                },
                color,
                depth,
                clear: i == 0,
                count: DrawCount::Mesh([1, 1, 1]),
            },
        );
    }
    let color_bytes = if format == RasterColor::Rgba8 { 4 } else { 16 };
    let rgba = graph.resource(
        "Color readback",
        Storage::Buffer {
            bytes: color_bytes,
            initial: None,
        },
    );
    graph.pass(
        "Copy color",
        Op::ReadPixels {
            image: color,
            buffer: rgba,
        },
    );
    if read_depth {
        // Retain every blended draw while capturing its depth attachment.
        graph.pass("Observe color", Op::HostRead(rgba));
        let z = graph.resource(
            "Depth readback",
            Storage::Buffer {
                bytes: 4,
                initial: None,
            },
        );
        graph.pass(
            "Copy depth",
            Op::ReadPixels {
                image: depth,
                buffer: z,
            },
        );
        graph.set_output(z);
    } else {
        graph.display_extent = Some([color_bytes as u32 / 4, 1]);
        graph.set_output(rgba);
    }
    graph
}

#[test]
fn rgba_raster_rejects_incompatible_formats_and_uninitialized_loads() {
    let mut graph = raster_frame(RasterColor::Rgba8, false);
    if let Op::Draw {
        ref mut program, ..
    } = graph.passes[0].op
    {
        program.shader = Shader::MeshRaster(
            MESH,
            FRAGMENT,
            RasterState {
                color: RasterColor::Rgba32Float,
                ..Default::default()
            },
        );
    }
    assert!(
        format!("{:#}", graph.compile().err().unwrap()).contains("incompatible draw attachments")
    );
    let mut graph = raster_frame(RasterColor::Rgba8, false);
    if let Op::Draw {
        ref mut program, ..
    } = graph.passes[0].op
    {
        let integer = include_bytes!(concat!(env!("OUT_DIR"), "/visibility.frag.spv"));
        program.shader = Shader::MeshRaster(MESH, integer, RasterState::default());
    }
    assert!(format!("{:#}", graph.compile().err().unwrap()).contains("floating-point output"));
    let mut graph = raster_frame(RasterColor::Rgba8, false);
    if let Op::Draw { ref mut clear, .. } = graph.passes[0].op {
        *clear = false;
    }
    assert!(
        graph.compile().is_err(),
        "loading undefined attachments must fail"
    );
}

#[test]
#[ignore = "requires Vulkan descriptor heaps and mesh shaders"]
fn rgba_raster_state_blends_and_preserves_read_only_depth() -> Result<()> {
    let mut gpu = Backend::open()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut render = |format, depth| -> Result<Vec<u8>> {
        Ok(gpu
            .execute(raster_frame(format, depth).compile()?, &workers)?
            .pixels)
    };
    let color = render(RasterColor::Rgba8, false)?;
    for (actual, expected) in color.iter().zip([80_u8, 64, 159, 255]) {
        assert!(actual.abs_diff(expected) <= 1, "{color:?}");
    }
    let hdr = render(RasterColor::Rgba32Float, false)?;
    assert_eq!(
        bytemuck::pod_read_unaligned::<[f32; 4]>(&hdr),
        [0.3125, 0.25, 0.625, 1.125]
    );
    let z = render(RasterColor::Rgba8, true)?;
    assert_eq!(f32::from_ne_bytes(z.try_into().unwrap()), 0.4);
    Ok(())
}
