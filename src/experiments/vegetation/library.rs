//! Shared rest meshes, skinning rigs and material recipes. Seeds are part of each asset identity.
use super::*;
use generate::Species;

#[derive(Clone, Copy)]
pub(super) struct Tree {
    name: &'static str,
    species: Species,
    seed: u32,
    foliage: [f32; 3],
    bark: [f32; 3],
}

impl Tree {
    pub(super) fn geometry(self) -> (Mesh, Mesh, Vec<PlantBone>) {
        generate::tree(self.seed, self.species)
    }

    pub(super) fn cell(self) -> f32 {
        if self.species.broadleaf() { 0.62 } else { 0.56 }
    }

    pub(super) fn parts(self, w: &mut World) -> [Part; 2] {
        let (wood, leaves, joints) = self.geometry();
        let bark_rig = generate::rig(&wood, &joints, None);
        let leaf_rig = generate::rig(&leaves, &joints, Some(self.cell()));
        let bark = material(w, "Bark", self.bark, BARK, None);
        let foliage = material(w, self.name, self.foliage, PROGRAM, None);
        [
            (
                mesh(w, &format!("{} branches", self.name), wood, Some(bark_rig)),
                bark,
            ),
            (
                mesh(w, &format!("{} canopy", self.name), leaves, Some(leaf_rig)),
                foliage,
            ),
        ]
    }
}

pub(super) const OAK: Tree = Tree {
    name: "Oak",
    species: Species::Oak,
    seed: 0x71b9 + 3 * 157,
    foliage: [0.151, 0.256, 0.101],
    bark: [0.183, 0.139, 0.097],
};

pub(super) const TREES: [Tree; 4] = [
    Tree {
        name: "Spruce",
        species: Species::Spruce,
        seed: 0x71b9,
        foliage: [0.096, 0.184, 0.118],
        bark: [0.17, 0.113, 0.077],
    },
    Tree {
        name: "Pine",
        species: Species::Pine,
        seed: 0x71b9 + 157,
        foliage: [0.124, 0.223, 0.124],
        bark: [0.265, 0.148, 0.088],
    },
    Tree {
        name: "Birch",
        species: Species::Birch,
        seed: 0x71b9 + 314,
        foliage: [0.204, 0.306, 0.128],
        bark: [0.71, 0.68, 0.59],
    },
    OAK,
];

#[derive(Clone, Copy)]
pub(super) struct Grass {
    name: &'static str,
    river: bool,
    variant: usize,
    color: [f32; 3],
}

impl Grass {
    pub(super) fn part(self, w: &mut World) -> Part {
        let seed = 0xc78a + self.variant as u32 * 79;
        let (blades, bones) = if self.river {
            generate::river_grass(seed, self.variant)
        } else {
            generate::grass(seed)
        };
        let rig = generate::rig(&blades, &bones, Some(0.29));
        let mat = material(w, "Grass blades", self.color, PROGRAM, None);
        (mesh(w, self.name, blades, Some(rig)), mat)
    }
}

const GRASSES: [Grass; 6] = [
    Grass {
        name: "Grass prototype",
        river: false,
        variant: 0,
        color: [0.14, 0.27, 0.052],
    },
    Grass {
        name: "Grass prototype",
        river: false,
        variant: 1,
        color: [0.240, 0.325, 0.064],
    },
    Grass {
        name: "Grass prototype",
        river: false,
        variant: 2,
        color: [0.093, 0.233, 0.072],
    },
    Grass {
        name: "Woodland short grass",
        river: true,
        variant: 0,
        color: [0.097, 0.197, 0.069],
    },
    Grass {
        name: "Meadow panicle grass",
        river: true,
        variant: 1,
        color: [0.174, 0.258, 0.083],
    },
    Grass {
        name: "Riverbank sedge",
        river: true,
        variant: 2,
        color: [0.098, 0.212, 0.107],
    },
];

pub(super) fn grasses(river: bool) -> impl Iterator<Item = Grass> {
    GRASSES
        .into_iter()
        .filter(move |grass| grass.river == river)
}

/// Shared prototypes used by the urban planting layout. Each mesh keeps its authored wind rig and voxel recipe.
pub(in crate::experiments) struct StreetPlants {
    pub trees: [[Part; 2]; 2],
    pub grasses: [Part; 2],
}

impl StreetPlants {
    pub fn install(w: &mut World) -> Result<Self> {
        environment(w, Preset::City)?;
        Ok(Self {
            trees: [OAK.parts(w), TREES[2].parts(w)],
            grasses: [GRASSES[3].part(w), GRASSES[4].part(w)],
        })
    }
}
