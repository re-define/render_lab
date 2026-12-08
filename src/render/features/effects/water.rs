//! Procedural GPU cascade-water particle solver and surface reconstruction.
use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader},
    render::{FrameGraph, spirv as spv},
    scene::Mesh,
};
use glam::Mat4;

// One vertex per lateral streamline and parcel age. Bed and raster share these units.
pub const LANES: u32 = 49;
pub const ROWS: u32 = 241;
pub const VERTICES: usize = (LANES * ROWS) as usize;
pub const STEPS: u32 = 5;
pub const START: f32 = -4.;
pub const TREAD: f32 = 1.38;
pub const RISE: f32 = 0.50;
pub const FLOOR: f32 = 0.14;
const AGE: f32 = 5.23;
const OUTLET: f32 = 6.25;

pub fn cascade_grid() -> Mesh {
    let mut grid = Mesh {
        positions: Vec::with_capacity(VERTICES),
        indices: Vec::with_capacity(((LANES - 1) * (ROWS - 1) * 6) as usize),
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    for row in 0..ROWS {
        for lane in 0..LANES {
            // Persist the rest grid as a normal ECS mesh for inspection and scene bounds.
            let z = START + row as f32 / (ROWS - 1) as f32 * 9.0;
            let level = (STEPS as f32 - ((z - START) / TREAD).floor()).clamp(0., STEPS as f32);
            grid.positions.push([
                (lane as f32 / (LANES - 1) as f32 - 0.5) * 2.18,
                FLOOR + RISE * level + 0.08,
                z,
            ]);
            if lane + 1 < LANES && row + 1 < ROWS {
                let i = row * LANES + lane;
                grid.indices
                    .extend([i, i + LANES, i + 1, i + 1, i + LANES, i + LANES + 1]);
            }
        }
    }
    grid
}

fn storage(g: &mut FrameGraph, label: &str, stride: usize) -> Resource {
    g.local_buffer(label, stride * VERTICES)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Channel {
    dimensions: [u32; 4],
    bed: [f32; 4],
    timing: [f32; 4],
}

pub fn parcels(g: &mut FrameGraph, time: f64, rewind: f32, previous: Option<Mat4>) -> Resource {
    let r = storage(
        g,
        if previous.is_some() {
            "Previous water positions"
        } else {
            "Water parcels and aeration"
        },
        16,
    );
    let channel = Channel {
        dimensions: [LANES, ROWS, STEPS, u32::from(previous.is_some())],
        bed: [START, TREAD, RISE, FLOOR],
        timing: [(time % 256.) as f32, rewind, AGE, OUTLET],
    };
    let mut settings = bytemuck::bytes_of(&channel).to_vec();
    settings.extend_from_slice(bytemuck::bytes_of(
        &previous.unwrap_or(Mat4::IDENTITY).to_cols_array(),
    ));
    let uniform = g.input("Cascade solver parameters", settings);
    g.pass_in(
        if previous.is_some() {
            PassPhase::Motion
        } else {
            PassPhase::Animation
        },
        if previous.is_some() {
            "Track previous water parcels"
        } else {
            "Integrate water over stair colliders"
        },
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(spv!("water_integrate.comp")),
                bindings: vec![(uniform, Access::ComputeRead), (r, Access::ComputeWrite)],
                push: vec![],
            },
            groups: [LANES.div_ceil(8), ROWS.div_ceil(8), 1],
        },
    );
    r
}

pub fn simulate(
    g: &mut FrameGraph,
    time: f64,
    previous: Option<(f64, Mat4)>,
) -> (Resource, Option<Resource>) {
    let points = parcels(g, time, 0., None);
    let vertices = storage(g, "Cascade surface vertices", 32);
    g.pass_in(
        PassPhase::Animation,
        "Reconstruct cascade surface",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(spv!("water_surface.comp")),
                bindings: vec![
                    (points, Access::ComputeRead),
                    (vertices, Access::ComputeWrite),
                ],
                push: bytemuck::bytes_of(&[LANES, ROWS]).to_vec(),
            },
            groups: [LANES.div_ceil(8), ROWS.div_ceil(8), 1],
        },
    );
    let old = previous.map(|(old, model)| {
        parcels(
            g,
            time,
            (time - old).min(f64::from(AGE)) as f32,
            Some(model),
        )
    });
    (vertices, old)
}
