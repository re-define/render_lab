//! Continuous river channel shared by terrain carving, plant placement, GPU advection, and reflections.
use super::{Kind, SETTING, Settings};
use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader},
    render::{FrameGraph, SceneLayers, Snapshot, SurfaceBuffers, spirv as spv},
    scene::{Entity, Instance, Material, Mesh, Shading, World},
};
use glam::Mat4;
use std::sync::Arc;

pub const LANES: u32 = 33;
pub const ROWS: u32 = 1201;
pub const VERTICES: usize = (LANES * ROWS) as usize;
pub const START: f32 = -530.;
pub const END: f32 = 70.;
pub const WATER: &str = "Forest river water";

pub fn center(z: f32) -> f32 {
    19. * (z * 0.024).sin() + 8.2 * (z * 0.057 + 0.83).sin()
}

pub fn width(z: f32) -> f32 {
    6.6 + 1.75 * (z * 0.039 + 0.24).sin() + 0.79 * (z * 0.105).sin()
}

pub fn level(z: f32) -> f32 {
    0.8 - z * 0.014
}

pub fn shore(x: f32, z: f32) -> f32 {
    (x - center(z)).abs() - width(z)
}

pub fn ground(x: f32, z: f32) -> f32 {
    let d = shore(x, z);
    if d < 0. {
        return level(z) - 0.10 - 1.45 * (-d * 0.34).tanh();
    }
    let slope = 1. - (-d * 0.12).exp();
    let hills = 2.6
        + 1.14 * (x * 0.046 + z * 0.031).sin()
        + 0.57 * (z * 0.105).cos()
        + 4.3 * (1. - (-d * 0.025).exp()) * (0.55 + 0.45 * (x * 0.025 - z * 0.018).sin());
    level(z) - 0.10 + 0.24 * d.min(3.) + slope * hills
}

pub fn install(world: &mut World) {
    world.spawn(Entity {
        name: "River clock".into(),
        components: [(
            SETTING.into(),
            serde_json::json!(Settings {
                kind: Kind::River,
                time: 0.
            }),
        )]
        .into(),
        ..Default::default()
    });
    let mut data = Mesh {
        positions: Vec::with_capacity(VERTICES),
        uv: Vec::with_capacity(VERTICES),
        normals: vec![],
        indices: vec![],
        joints: vec![],
        weights: vec![],
    };
    for row in 0..ROWS {
        let z = START + (END - START) * row as f32 / (ROWS - 1) as f32;
        for lane in 0..LANES {
            let u = 2. * lane as f32 / (LANES - 1) as f32 - 1.;
            data.positions
                .push([center(z) + u * (width(z) + 0.95), level(z), z]);
            data.uv.push([u, z]);
            if lane + 1 < LANES && row + 1 < ROWS {
                let a = row * LANES + lane;
                data.indices
                    .extend([a, a + LANES, a + 1, a + 1, a + LANES, a + LANES + 1]);
            }
        }
    }
    let grid = world.spawn(Entity {
        name: "River channel grid".into(),
        mesh: Some(Arc::new(data)),
        ..Default::default()
    });
    world.set_setting(grid, crate::scene::ORDINARY, true.into());
    let mat = world.spawn(Entity {
        name: "Flowing river".into(),
        material: Some(Box::new(Material {
            shading: Shading::Custom(WATER.into()),
            base_color: [0.036, 0.145, 0.118, 1.],
            ..Default::default()
        })),
        ..Default::default()
    });
    world.spawn(Entity {
        name: "Forest river".into(),
        instance: Some(Instance::new(grid, Some(mat))),
        local: Mat4::IDENTITY,
        ..Default::default()
    });
}

pub fn surface(
    g: &mut FrameGraph,
    rest: Resource,
    time: f64,
    previous: Option<(f64, Mat4)>,
) -> Resource {
    let (phase, name, shader, stride) = if previous.is_some() {
        (
            PassPhase::Motion,
            "Advect river previous positions",
            spv!("river_previous.comp").as_slice(),
            16,
        )
    } else {
        (
            PassPhase::Animation,
            "Advect forest river surface",
            spv!("river_surface.comp").as_slice(),
            32,
        )
    };
    let output = g.local_buffer(name, stride * VERTICES);
    let (old, model) = previous.unwrap_or((time, Mat4::IDENTITY));
    let dz = (END - START) / (ROWS - 1) as f32;
    let mut params = bytemuck::bytes_of(&[LANES, ROWS]).to_vec();
    params.extend(bytemuck::bytes_of(&[old as f32, (time - old) as f32, dz]));
    if previous.is_some() {
        // Two descriptor indices precede the push data. Align the matrix to absolute offset 32.
        params.resize(24, 0);
        params.extend(bytemuck::bytes_of(&model.to_cols_array()));
    }
    g.pass_in(
        phase,
        name,
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(shader),
                bindings: vec![(rest, Access::ComputeRead), (output, Access::ComputeWrite)],
                push: params,
            },
            groups: [LANES.div_ceil(8), ROWS.div_ceil(8), 1],
        },
    );
    output
}

pub fn deform(
    g: &mut FrameGraph,
    rest: Resource,
    time: f64,
    previous: Option<(f64, Mat4)>,
) -> (Resource, Option<Resource>) {
    let vertices = surface(g, rest, time, None);
    let history = previous.map(|p| surface(g, rest, time, Some(p)));
    (vertices, history)
}

#[derive(Clone)]
pub struct Reflector {
    pub id: u32,
    pub surface: SurfaceBuffers,
}

/// Sample only non-river pixels. Reflecting pixels can update their own color in-place.
pub fn reflections(g: &mut FrameGraph, s: &Snapshot, inputs: SceneLayers, rivers: &[Reflector]) {
    if rivers.is_empty() {
        return;
    }
    let motion_slot = g
        .blackboard
        .get::<crate::render::pipeline::modules::MotionSlot>()
        .copied();
    let has_motion = motion_slot.is_some();
    let motion_buf = motion_slot.unwrap_or_else(|| g.input("Dummy river motion", vec![0u8; 24]));
    let vp = s.view_projection();
    let mut data = bytemuck::bytes_of(&vp.to_cols_array()).to_vec();
    data.extend(bytemuck::bytes_of(&vp.inverse().to_cols_array()));
    data.extend(bytemuck::bytes_of(&s.camera.eye().extend(1.).to_array()));
    data.extend(bytemuck::bytes_of(&[
        rivers.len() as u32,
        u32::from(has_motion),
        0,
        0,
    ]));
    let mut buffers = Vec::new();
    for water in rivers {
        data.extend(bytemuck::bytes_of(
            &water.surface.model.inverse().to_cols_array(),
        ));
        data.extend(bytemuck::bytes_of(&[water.id, 0, 0, 0]));
        buffers.extend([water.surface.vertex_address(), water.surface.faces.into()]);
    }
    let streams = g.address_slice_table(buffers);
    let params = g.input("River reflection view and surfaces", data);
    let [w, h] = s.extent;
    g.pass_in(
        PassPhase::Lighting,
        "Reflect visible banks in river",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(spv!("river_reflections.comp")),
                bindings: vec![
                    (inputs.ids, Access::ComputeSample),
                    (inputs.depth, Access::ComputeSample),
                    (inputs.color, Access::ComputeReadWrite),
                    (params, Access::ComputeRead),
                    (streams, Access::ComputeRead),
                    (motion_buf, Access::ComputeReadWrite),
                ],
                push: vec![],
            },
            groups: [w.div_ceil(8), h.div_ceil(8), 1],
        },
    );
}
