//! An articulated worker wearing a hard hat, reflective vest and tool belt. The skin has
//! eleven joint transforms in parent order; stride is sampled from achieved travel.
use crate::{
    assets::primitives,
    engine::SystemContext,
    scene::{Entity, Id, Material, Mesh, Skin, Texture, World},
};
use anyhow::{Result, ensure};
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;

pub(crate) const RIG: &str = "lab.windward.worker_rig";
pub(crate) struct Rig {
    pub mesh: Id,
    pub rest_mesh: Id,
    pub material: Id,
    pub skin: Id,
}

// Parent index and rest-space joint origin, in metres. Rest faces +X.
const BONES: [(&str, Option<usize>, [f32; 3]); 11] = [
    ("Pelvis", None, [0., 0.87, 0.]),
    ("Chest", Some(0), [0., 1.16, 0.]),
    ("Neck", Some(1), [0.01, 1.48, 0.]),
    ("Left hip", Some(0), [0., 0.84, -0.12]),
    ("Left knee", Some(3), [0., 0.44, -0.12]),
    ("Right hip", Some(0), [0., 0.84, 0.12]),
    ("Right knee", Some(5), [0., 0.44, 0.12]),
    ("Left shoulder", Some(1), [0., 1.39, -0.245]),
    ("Left elbow", Some(7), [0., 1.11, -0.26]),
    ("Right shoulder", Some(1), [0., 1.39, 0.245]),
    ("Right elbow", Some(9), [0., 1.11, 0.26]),
];
fn rest(i: usize) -> Vec3 {
    Vec3::from(BONES[i].2)
}
fn local(i: usize) -> Vec3 {
    rest(i) - BONES[i].1.map_or(Vec3::ZERO, rest)
}

pub(crate) fn skeleton(world: &mut World) -> Id {
    let skin = world.spawn(Entity {
        name: "Inspector skin palette".into(),
        ..Default::default()
    });
    let mut joints: Vec<Id> = vec![];
    for (i, &(name, parent, _)) in BONES.iter().enumerate() {
        let id = world.spawn(Entity {
            name: format!("Inspector {name}"),
            parent: Some(parent.map_or(skin, |p| joints[p])),
            local: Mat4::from_translation(local(i)),
            ..Default::default()
        });
        joints.push(id);
    }
    world.entities.get_mut(&skin).unwrap().skin = Some(Box::new(Skin {
        joints: joints.clone(),
        inverse_bind: (0..BONES.len())
            .map(|i| Mat4::from_translation(-rest(i)))
            .collect(),
    }));
    world.set_typed_component(skin, RIG, joints);
    skin
}

pub(crate) fn workwear_material(world: &mut World) -> Id {
    // Workwear palette indexed by each part's UV. The regular material pipeline samples it.
    let swatches = [
        [26, 42, 53],
        [204, 87, 33],
        [236, 211, 100],
        [173, 125, 95],
        [57, 45, 37],
        [198, 209, 200],
        [37, 69, 75],
        [161, 158, 148],
    ];
    uniform(world, "Harbour pilot wool and oilskin", swatches)
}

pub(crate) fn build(world: &mut World) -> Result<Rig> {
    let skin = skeleton(world);
    let material = workwear_material(world);
    let mesh = workwear_mesh(&primitives::sphere(18, 12), false);
    let mut fallback = mesh.clone();
    fallback.joints.clear();
    fallback.weights.clear();
    let rest_mesh = world.spawn(Entity {
        name: "Inspector distant silhouette".into(),
        mesh: Some(Arc::new(fallback)),
        ..Default::default()
    });
    let mesh = world.spawn(Entity {
        name: "Skinned harbour inspector".into(),
        mesh: Some(Arc::new(mesh)),
        ..Default::default()
    });
    Ok(Rig {
        mesh,
        rest_mesh,
        material,
        skin,
    })
}

pub(crate) fn uniform(world: &mut World, name: &str, swatches: [[u8; 3]; 8]) -> Id {
    let tex = world.spawn(Entity {
        name: format!("{name} swatches"),
        texture: Some(Arc::new(Texture {
            width: 8,
            height: 1,
            rgba: swatches
                .into_iter()
                .flat_map(|[r, g, b]| [r, g, b, 255])
                .collect(),
        })),
        ..Default::default()
    });
    world.spawn(Entity {
        name: name.into(),
        material: Some(Box::new(Material {
            base_color: [1.; 4],
            texture: Some(tex),
            metallic: 0.04,
            roughness: 0.76,
            ..Default::default()
        })),
        ..Default::default()
    })
}

pub(crate) fn workwear_mesh(sphere: &Mesh, coat: bool) -> Mesh {
    let block = primitives::cube();
    let mut mesh = Mesh {
        positions: vec![],
        indices: vec![],
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    let mut part = |g: &Mesh, bone: usize, center: [f32; 3], size: [f32; 3], swatch: u8| {
        let start = mesh.positions.len() as u32;
        let c = Vec3::from(center);
        let s = Vec3::from(size);
        for (p, n) in g.positions.iter().zip(&g.normals) {
            mesh.positions.push((c + Vec3::from(*p) * s).into());
            mesh.normals.push((Vec3::from(*n) / s).normalize().into());
            mesh.uv.push([(f32::from(swatch) + 0.5) / 8., 0.5]);
            mesh.joints.push([bone as u16, 0, 0, 0]);
            mesh.weights.push([1., 0., 0., 0.]);
        }
        mesh.indices.extend(g.indices.iter().map(|i| start + i));
    };
    part(sphere, 0, [0., 0.91, 0.], [0.35, 0.29, 0.39], 0);
    if coat {
        part(sphere, 1, [0., 1.13, 0.], [0.43, 0.76, 0.51], 1);
        part(&block, 1, [-0.22, 1.2, 0.], [0.13, 0.35, 0.29], 4);
    } else {
        part(sphere, 1, [0., 1.23, 0.], [0.36, 0.51, 0.48], 1);
    }
    part(sphere, 1, [0., 1.16, 0.], [0.366, 0.065, 0.473], 5);
    part(sphere, 0, [0., 0.97, 0.], [0.367, 0.11, 0.405], 4);
    part(&block, 0, [-0.01, 0.92, 0.197], [0.13, 0.14, 0.053], 4);
    part(sphere, 2, [0.035, 1.59, 0.], [0.235, 0.30, 0.225], 3);
    part(sphere, 2, [0.026, 1.715, 0.], [0.29, 0.18, 0.268], 2);
    if !coat {
        part(sphere, 2, [0.04, 1.667, 0.], [0.35, 0.055, 0.31], 2);
    }
    part(sphere, 2, [0.128, 1.60, 0.], [0.075, 0.075, 0.067], 3);
    for (hip, knee, shoulder, elbow, z) in [(3, 4, 7, 8, -1.), (5, 6, 9, 10, 1.)] {
        part(sphere, hip, [0., 0.65, 0.12 * z], [0.205, 0.47, 0.19], 0);
        part(sphere, knee, [0., 0.28, 0.12 * z], [0.156, 0.40, 0.15], 6);
        part(
            sphere,
            knee,
            [0.062, 0.087, 0.12 * z],
            [0.31, 0.156, 0.163],
            4,
        );
        part(
            sphere,
            shoulder,
            [0., 1.25, 0.256 * z],
            [0.153, 0.348, 0.145],
            1,
        );
        part(
            sphere,
            elbow,
            [0.031, 1.00, 0.264 * z],
            [0.124, 0.29, 0.123],
            6,
        );
        part(
            sphere,
            elbow,
            [0.05, 0.864, 0.264 * z],
            [0.117, 0.153, 0.104],
            4,
        );
    }
    mesh
}

pub(crate) fn pose(
    cx: &mut SystemContext<'_>,
    anchor: Id,
    joints: &[Id],
    root: Mat4,
    phase: f32,
    weight: f32,
) -> Result<()> {
    ensure!(joints.len() == BONES.len(), "invalid inspector palette");
    let locals = stride_locals(phase, weight);
    cx.set_pose(std::iter::once((anchor, root)).chain(joints.iter().copied().zip(locals)))
}

fn stride_locals(phase: f32, weight: f32) -> [Mat4; BONES.len()] {
    let t = std::f32::consts::TAU * phase;
    let step = t.sin() * weight;
    std::array::from_fn(|i| {
        let angle = match i {
            3 => 0.54 * step,
            5 => -0.54 * step,
            4 => -0.64 * (-step).max(0.),
            6 => -0.64 * step.max(0.),
            7 => -0.43 * step,
            9 => 0.43 * step,
            8 => 0.19 + 0.10 * step,
            10 => 0.19 - 0.10 * step,
            _ => 0.,
        };
        let rotation = if i == 1 {
            Quat::from_rotation_y(0.10 * step)
        } else {
            Quat::from_rotation_z(angle)
        };
        let bob = if i == 0 {
            -0.018 * (2. * t).cos() * weight
        } else {
            0.
        };
        Mat4::from_rotation_translation(rotation, local(i) + Vec3::Y * bob)
    })
}

/// Crowds share the inspector's skeletal gait, sampled once in rig space for instanced draws.
pub(crate) fn bake_stride(bind: &Mesh, phase: f32) -> Mesh {
    let mut bones = stride_locals(phase, 1.);
    for (i, &(_, parent, _)) in BONES.iter().enumerate() {
        if let Some(parent) = parent {
            bones[i] = bones[parent] * bones[i];
        }
    }
    let mut out = bind.clone();
    for (i, m) in bones.iter_mut().enumerate() {
        *m *= Mat4::from_translation(-rest(i));
    }
    for ((position, normal), joints) in out
        .positions
        .iter_mut()
        .zip(&mut out.normals)
        .zip(&bind.joints)
    {
        let m = bones[usize::from(joints[0])];
        *position = m.transform_point3((*position).into()).to_array();
        *normal = m.transform_vector3((*normal).into()).to_array();
    }
    out.joints.clear();
    out.weights.clear();
    out
}
