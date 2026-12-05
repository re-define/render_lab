//! Sparse sector/cell/page directory. Each sector names its shared range pack once.
use super::*;

#[derive(Serialize, Deserialize)]
pub(super) struct Sector {
    tile: [i64; 2],
    pack: String,
    cells: Vec<Cell>,
}
#[derive(Serialize, Deserialize)]
struct Cell {
    offset: [u8; 2],
    pages: Vec<Page>,
}
#[derive(Serialize, Deserialize)]
struct Page {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[serde(alias = "terrain_ids")]
    contact_ids: Vec<u32>,
    count: usize,
    #[serde(default)]
    stored_bytes: usize,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    contact_only: bool,
    contact: bool,
    #[serde(default)]
    actors: bool,
    bounds: [f32; 4],
    offset: u64,
    digest: String,
}
pub(super) struct Packed<'a>(pub &'a [Region], pub u16);
impl Serialize for Packed<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let width = i64::from(self.1);
        let sector_of = |r: &Region| r.tile.map(|v| v.div_euclid(width));
        let sectors: Vec<_> = self
            .0
            .chunk_by(|a, b| sector_of(a) == sector_of(b) && a.pack == b.pack)
            .map(|sector| Sector {
                tile: sector_of(&sector[0]),
                pack: sector[0].pack.clone(),
                cells: sector
                    .chunk_by(|a, b| a.tile == b.tile)
                    .map(|cell| Cell {
                        offset: cell[0].tile.map(|a| a.rem_euclid(width) as u8),
                        pages: cell
                            .iter()
                            .map(|r| Page {
                                contact_ids: r.contact_ids.clone(),
                                count: r.count,
                                stored_bytes: r.stored_bytes,
                                contact_only: r.contact_only,
                                contact: r.contact,
                                actors: r.actors,
                                bounds: r.bounds,
                                offset: r.offset,
                                digest: r.digest.clone(),
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect();
        sectors.serialize(s)
    }
}
#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Directory {
    Sectors(Vec<Sector>),
    Inline(Vec<Region>),
}
impl Directory {
    pub(super) fn unpack(self, width: u16) -> Result<Vec<Region>> {
        let sectors = match self {
            Directory::Inline(pages) => return Ok(pages),
            Directory::Sectors(sectors) => sectors,
        };
        let mut pages = Vec::new();
        for sector in sectors {
            for cell in sector.cells {
                let mut tile = [0; 2];
                for (i, axis) in tile.iter_mut().enumerate() {
                    ensure!(u16::from(cell.offset[i]) < width, "invalid subcell");
                    *axis = i64::try_from(
                        i128::from(sector.tile[i]) * i128::from(width) + i128::from(cell.offset[i]),
                    )
                    .context("world cell coordinate overflow")?;
                }
                pages.extend(cell.pages.into_iter().map(|page| Region {
                    tile,
                    contact_ids: page.contact_ids,
                    local_templates: Default::default(),
                    count: page.count,
                    stored_bytes: page.stored_bytes,
                    contact_only: page.contact_only,
                    contact: page.contact,
                    actors: page.actors,
                    bounds: page.bounds,
                    offset: page.offset,
                    digest: page.digest,
                    pack: sector.pack.clone(),
                }));
            }
        }
        Ok(pages)
    }
}
