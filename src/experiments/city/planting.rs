use super::shadow::SunDepth;
use crate::{
    experiments::vegetation::library::StreetPlants,
    scene::{Entity, Id, Instance, World},
};
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::TAU;
#[derive(Default)]
pub(super) struct Planting {
    pub trees: Vec<(usize, Mat4)>,
    grasses: Vec<(usize, Mat4)>,
}
impl Planting {
    pub fn tree(&mut self, at: Vec3, height: f32, seed: f32) {
        let species = usize::from(seed < 0.35);
        let scale = height / [5.90, 7.10][species];
        self.trees.push((
            species,
            Mat4::from_scale_rotation_translation(
                Vec3::splat(scale),
                Quat::from_rotation_y(seed * TAU),
                at + 0.08 * Vec3::Y,
            ),
        ));
    }
    fn grass(&mut self, at: Vec3, seed: f32) {
        let variant = usize::from(seed > 0.72);
        let size = 0.76 + seed * 0.45;
        self.grasses.push((
            variant,
            Mat4::from_scale_rotation_translation(
                Vec3::new(size, size * 0.82, size),
                Quat::from_rotation_y(seed * TAU),
                at,
            ),
        ));
    }
    pub fn verge(&mut self, at: Vec3, long: bool, seed: f32) {
        for i in 0..18 {
            let r = (seed + i as f32 * 0.618034).fract();
            let along = (i as f32 - 8.5) * 1.31;
            let side = (r - 0.5) * 0.94;
            self.grass(
                at + if long {
                    Vec3::new(side, 0.064, along)
                } else {
                    Vec3::new(along, 0.064, side)
                },
                r,
            );
        }
    }
    pub fn lawn(&mut self, at: Vec3, seed: f32) {
        for i in 0..25 {
            let s = (seed + i as f32 * 0.75488).fract();
            self.grass(
                at + Vec3::new(
                    (i % 5) as f32 * 2. - 4. + (s - 0.5) * 0.78,
                    0.085,
                    (i / 5) as f32 * 2. - 4. + 0.34 * (s * TAU).sin(),
                ),
                s,
            );
        }
    }
    pub fn install(&self, w: &mut World, assets: &StreetPlants, sun: &mut SunDepth) {
        let mut positions = Vec::new();
        let mut place = |model: Mat4, part: (Id, Id), name: &str, cast: bool| {
            let (mesh, mat) = part;
            if cast {
                let source = w.entities[&mesh].mesh.as_ref().unwrap();
                positions.clear();
                positions.extend(
                    source
                        .positions
                        .iter()
                        .map(|&p| model.transform_point3(p.into()).to_array()),
                );
                sun.raster_positions(&positions, &source.indices);
            }
            w.spawn(Entity {
                name: name.into(),
                local: model,
                instance: Some(Instance::new(mesh, Some(mat))),
                ..Default::default()
            });
        };
        for &(k, m) in &self.trees {
            for &part in &assets.trees[k] {
                place(m, part, "Street tree", true);
            }
        }
        for &(k, m) in &self.grasses {
            place(m, assets.grasses[k], "Planted grass", false);
        }
    }
}
