//! Cascade water demo scene builder. Core GPU solver lives in `render::features::effects::water`.
use super::*;
pub use crate::render::features::effects::water::{FLOOR, RISE, START, STEPS, TREAD, cascade_grid};
#[cfg(test)]
pub(super) use crate::render::features::effects::water::{LANES, ROWS, parcels};
const OUTLET: f32 = 6.25;

pub(super) fn scene() -> Result<World> {
    let mut world = setup(Kind::Water);
    let cube = mesh(&mut world, "Unit block", crate::assets::primitives::cube());
    let basalt = material(&mut world, "Blue basalt", STONE, [0.17, 0.23, 0.24]);
    let trim = material(&mut world, "Bronze lip", STONE, [0.52, 0.29, 0.095]);
    let ground = material(&mut world, "Quarry paving", STONE, [0.095, 0.127, 0.14]);
    slab(
        &mut world,
        "Quarry floor",
        cube,
        ground,
        [0., -0.32, 0.],
        [42., 0.6, 42.],
    );
    slab(
        &mut world,
        "Tailrace",
        cube,
        basalt,
        [0., FLOOR * 0.5, 1.0],
        [3.72, FLOOR, 11.6],
    );
    for i in 0..STEPS {
        let top = FLOOR + (STEPS - i) as f32 * RISE;
        let z = START + (i as f32 + 0.5) * TREAD;
        slab(
            &mut world,
            "Stone tread",
            cube,
            basalt,
            [0., top * 0.5, z],
            [3.54, top, TREAD],
        );
        for side in [-1., 1.] {
            slab(
                &mut world,
                "Channel curb",
                cube,
                basalt,
                [side * 1.69, top + 0.08, z],
                [0.17, 0.16, TREAD - 0.025],
            );
        }
    }
    let tail = START + STEPS as f32 * TREAD;
    for side in [-1., 1.] {
        slab(
            &mut world,
            "Tailrace wall",
            cube,
            basalt,
            [side * 1.72, FLOOR + 0.075, (tail + OUTLET) * 0.5],
            [0.22, 0.15, OUTLET - tail],
        );
    }
    // The last parcel row meets the outlet beneath the slotted drain cover.
    for bar in 0..6 {
        slab(
            &mut world,
            "Outlet grille",
            cube,
            trim,
            [0., FLOOR + 0.10, OUTLET - 0.05 + bar as f32 * 0.095],
            [3.48, 0.048, 0.047],
        );
    }
    let head = FLOOR + STEPS as f32 * RISE;
    slab(
        &mut world,
        "Headworks",
        cube,
        basalt,
        [0., head * 0.5, START - 0.38],
        [3.6, head, 0.76],
    );
    slab(
        &mut world,
        "Bronze inlet",
        cube,
        trim,
        [0., head + 0.09, START - 0.26],
        [2.48, 0.18, 0.32],
    );
    let surface = mesh(&mut world, "Cascade grid", cascade_grid());
    world.set_setting(surface, crate::scene::ORDINARY, true.into());
    let water = material(&mut world, "Aerated water", WATER, [0.025, 0.24, 0.26]);
    instance(&mut world, "Cascade", surface, water, Mat4::IDENTITY);
    world.validate()?;
    Ok(world)
}
