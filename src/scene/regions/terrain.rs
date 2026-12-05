//! Range pages carry placement rows. Terrain samples referenced by those rows are loaded
//! and verified on the same worker before the contact page becomes visible to simulation.
use super::archive::digest;
use super::*;
use crate::physics::HeightField;
use glam::Vec2;
pub(super) const SOURCE: &str = "engine.regions.heightfield_source";

#[derive(Serialize, Deserialize)]
pub(super) struct FieldSource {
    pub(super) digest: String,
    size: [u32; 2],
    spacing: Vec2,
    layers: u32,
    pub(super) height_range: [f32; 2],
}
impl FieldSource {
    pub(super) fn bytes(&self) -> usize {
        self.size[0] as usize * self.size[1] as usize * 4
    }
    pub(super) fn extent(&self) -> Result<Vec2> {
        ensure!(
            super::archive::valid_key(&self.digest)
                && self.size.iter().all(|&n| n >= 2)
                && u64::from(self.size[0]) * u64::from(self.size[1]) <= 1 << 20
                && self.spacing.is_finite()
                && self.spacing.min_element() > 0.
                && self.height_range.iter().all(|v| v.is_finite())
                && self.height_range[0] <= self.height_range[1],
            "invalid archived heightfield"
        );
        let extent = Vec2::new((self.size[0] - 1) as f32, (self.size[1] - 1) as f32) * self.spacing;
        ensure!(
            extent.is_finite(),
            "heightfield footprint exceeds the coordinate range"
        );
        Ok(extent)
    }
}
pub(super) fn source(p: &Prototype) -> Result<Option<FieldSource>> {
    p.entity
        .components
        .get(SOURCE)
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(Into::into)
}

impl Prototype {
    /// Cook the immutable sample array into the same content-addressed directory as placement pages.
    pub fn heightfield(directory: &Path, name: String, field: &HeightField) -> Result<Self> {
        field.validate()?;
        let bytes: Vec<_> = field.heights.iter().flat_map(|h| h.to_le_bytes()).collect();
        let bounds = field.local_bounds();
        let source = FieldSource {
            digest: digest(&bytes),
            height_range: [bounds.lo.y, bounds.hi.y],
            size: field.size,
            spacing: field.spacing,
            layers: field.layers,
        };
        source.extent()?;
        archive::publish(directory, &source.digest, &bytes)?;
        Ok(Self {
            mesh: 0,
            interactive: true,
            entity: Entity {
                name,
                components: [
                    (SOURCE.into(), serde_json::to_value(source)?),
                    (
                        crate::scene::MOTION_POLICY.into(),
                        serde_json::to_value(crate::scene::MotionPolicy::FIXED_COLLIDER)?,
                    ),
                ]
                .into(),
                ..Default::default()
            },
        })
    }
}

pub(super) struct DecodedPage {
    rows: Arc<[Placement]>,
    pub(super) dependencies: Vec<super::pack::PackDependency>,
    pub(super) fields: BTreeMap<u32, HeightField>,
}
impl std::ops::Deref for DecodedPage {
    type Target = [Placement];
    fn deref(&self) -> &Self::Target {
        &self.rows
    }
}
impl DecodedPage {
    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.rows[..])
            + std::mem::size_of_val(&self.dependencies[..])
            + self
                .fields
                .values()
                .map(|f| std::mem::size_of_val(&f.heights[..]))
                .sum::<usize>()
    }
    pub(super) fn load(
        index: &WorldIndex,
        rows: Arc<[Placement]>,
        dependencies: Vec<super::pack::PackDependency>,
        region: &archive::Region,
    ) -> Result<Self> {
        let mut fields = BTreeMap::new();
        for row in rows.iter() {
            if fields.contains_key(&row.prototype) {
                continue;
            }
            let proto = index
                .shared(row.prototype)
                .or_else(|| {
                    region
                        .local_templates
                        .get(&row.prototype)
                        .map(|p| &p.template)
                })
                .context("missing contact template")?;
            if let Some(s) = source(proto)? {
                s.extent()?;
                let count = s.size[0] as usize * s.size[1] as usize;
                let mut data = Vec::new();
                fs::File::open(index.directory.join(&s.digest))?
                    .take((count * 4 + 1) as u64)
                    .read_to_end(&mut data)?;
                ensure!(
                    data.len() == count * 4 && digest(&data) == s.digest,
                    "invalid heightfield samples {}",
                    s.digest
                );
                let field = HeightField {
                    size: s.size,
                    spacing: s.spacing,
                    layers: s.layers,
                    heights: data
                        .chunks_exact(4)
                        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                        .collect(),
                };
                field.validate()?;
                let bounds = field.local_bounds();
                ensure!(
                    [bounds.lo.y, bounds.hi.y] == s.height_range,
                    "heightfield range differs from archived bounds"
                );
                fields.insert(row.prototype, field);
            }
        }
        Ok(Self {
            rows,
            dependencies,
            fields,
        })
    }
}
