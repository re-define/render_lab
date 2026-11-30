//! Virtual address spaces for the two material textures cooked with the forest.
pub(super) const INTERIOR: usize = 128;
pub(super) const PIN_SIZE: usize = 16;

#[derive(Clone, Copy)]
pub(super) struct Texture {
    pub first: usize,
    pub size: usize,
}
impl Texture {
    pub const fn levels(self) -> usize {
        self.size.ilog2() as usize + 1
    }
    pub const fn offset(self, mip: usize) -> usize {
        let mut level = 0;
        let mut id = self.first;
        while level < mip {
            let tiles = (self.size >> level).div_ceil(INTERIOR);
            id += tiles * tiles;
            level += 1;
        }
        id
    }
    pub fn descriptors(self) -> [u32; 4] {
        [
            self.first as u32,
            self.size as u32,
            INTERIOR as u32,
            PIN_SIZE as u32,
        ]
    }
}
pub(super) const BARK: Texture = Texture {
    first: 0,
    size: 512,
};
pub(super) const GROUND: Texture = Texture {
    first: BARK.offset(BARK.levels()),
    size: 256,
};
pub(super) const TEXTURES: [Texture; 2] = [BARK, GROUND];
pub(super) const TILES: usize = GROUND.offset(GROUND.levels());
