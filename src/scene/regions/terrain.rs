//! Range pages carry placement rows. Terrain samples and RLRP v3 content dependencies
//! referenced by those rows are loaded and verified on the same worker before the page
//! becomes visible to simulation.
use super::archive::digest;
use super::*;
use crate::assets::registry::{AssetDigest, AssetKind, TypedAssetPayload};
use glam::Vec2;
pub(super) const SOURCE: &str = "engine.regions.heightfield_source";

/// Pure schema-compatible heightfield representation for region cooking, bounds, and page decoding
/// without importing `crate::physics`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct RegionHeightField {
    pub size: [u32; 2],
    pub spacing: Vec2,
    pub heights: Arc<[f32]>,
    pub layers: u32,
}

impl RegionHeightField {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            self.size.iter().all(|v| *v >= 2)
                && (self.size[0] as usize).checked_mul(self.size[1] as usize)
                    == Some(self.heights.len())
                && self.spacing.is_finite()
                && self.spacing.min_element() > 0.
                && self.heights.iter().all(|v| v.is_finite()),
            "invalid heightfield"
        );
        Ok(())
    }

    pub(super) fn local_bounds(&self) -> (Vec3, Vec3) {
        let mut lo_y = f32::INFINITY;
        let mut hi_y = f32::NEG_INFINITY;
        for &h in self.heights.iter() {
            lo_y = lo_y.min(h);
            hi_y = hi_y.max(h);
        }
        (
            Vec3::new(0., lo_y, 0.),
            Vec3::new(
                (self.size[0] - 1) as f32 * self.spacing.x,
                hi_y,
                (self.size[1] - 1) as f32 * self.spacing.y,
            ),
        )
    }
}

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
    /// Cook an immutable heightfield sample array into the content-addressed region directory.
    pub fn from_heightfield_samples(
        directory: &Path,
        name: String,
        size: [u32; 2],
        spacing: Vec2,
        layers: u32,
        heights: &[f32],
    ) -> Result<Self> {
        let field = RegionHeightField {
            size,
            spacing,
            heights: Arc::from(heights),
            layers,
        };
        field.validate()?;
        let bytes: Vec<_> = heights.iter().flat_map(|h| h.to_le_bytes()).collect();
        let (lo, hi) = field.local_bounds();
        let source = FieldSource {
            digest: digest(&bytes),
            height_range: [lo.y, hi.y],
            size,
            spacing,
            layers,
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

fn digest_hex(digest: &AssetDigest) -> String {
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn decode_dependency(directory: &Path, dep: pack::PackDependency) -> Result<TypedAssetPayload> {
    let key = digest_hex(&dep.digest);
    if dep.kind == AssetKind::ClusterMesh {
        let clod_path = directory.join(&key).with_extension("clod");
        let raw = fs::read(&clod_path).with_context(|| {
            format!("missing region cluster dependency {}", clod_path.display())
        })?;
        ensure!(
            digest(&raw) == key,
            "corrupt region cluster dependency {} (digest mismatch)",
            clod_path.display()
        );
        let loaded = visual::load_cluster_file(&clod_path)?;
        return Ok(TypedAssetPayload::ClusterMesh(Arc::new(loaded)));
    }
    let path = directory.join(&key);
    let bytes = fs::read(&path)
        .with_context(|| format!("missing region package dependency {}", path.display()))?;
    ensure!(
        digest(&bytes) == key,
        "corrupt region package dependency {} (digest mismatch)",
        path.display()
    );
    match dep.kind {
        AssetKind::Mesh => Ok(TypedAssetPayload::Mesh(Arc::new(serde_json::from_slice(
            &bytes,
        )?))),
        AssetKind::Texture => Ok(TypedAssetPayload::Texture(Arc::new(
            serde_json::from_slice(&bytes)?,
        ))),
        AssetKind::Material => Ok(TypedAssetPayload::Material(Arc::new(
            serde_json::from_slice(&bytes)?,
        ))),
        AssetKind::Skin => Ok(TypedAssetPayload::Skin(Arc::new(serde_json::from_slice(
            &bytes,
        )?))),
        AssetKind::Animation => Ok(TypedAssetPayload::Animation(Arc::new(
            serde_json::from_slice(&bytes)?,
        ))),
        AssetKind::ClusterMesh => unreachable!(),
    }
}

fn payload_bytes(payload: &TypedAssetPayload) -> usize {
    match payload {
        TypedAssetPayload::Mesh(m) => {
            m.positions.len() * 12
                + m.normals.len() * 12
                + m.uv.len() * 8
                + m.indices.len() * 4
                + m.joints.len() * 8
                + m.weights.len() * 16
        }
        TypedAssetPayload::Texture(t) => t.rgba.len(),
        TypedAssetPayload::Material(_) => std::mem::size_of::<crate::scene::MaterialDefinition>(),
        TypedAssetPayload::Skin(s) => s.joints.len() * 8 + s.inverse_bind.len() * 64,
        TypedAssetPayload::Animation(tracks) => tracks.len() * 64,
        TypedAssetPayload::ClusterMesh(c) => c.mesh.positions.len() * 32 + c.mesh.indices.len() * 4,
    }
}

pub(super) struct DecodedPage {
    rows: Arc<[Placement]>,
    pub(super) dependencies: Vec<super::pack::PackDependency>,
    pub(super) payloads: BTreeMap<AssetDigest, TypedAssetPayload>,
    pub(super) fields: BTreeMap<u32, RegionHeightField>,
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
            + self.payloads.values().map(payload_bytes).sum::<usize>()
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
                let field = RegionHeightField {
                    size: s.size,
                    spacing: s.spacing,
                    layers: s.layers,
                    heights: data
                        .chunks_exact(4)
                        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                        .collect(),
                };
                field.validate()?;
                let (lo, hi) = field.local_bounds();
                ensure!(
                    [lo.y, hi.y] == s.height_range,
                    "heightfield range differs from archived bounds"
                );
                fields.insert(row.prototype, field);
            }
        }
        let mut payloads = BTreeMap::new();
        for &dep in &dependencies {
            if let std::collections::btree_map::Entry::Vacant(e) = payloads.entry(dep.digest) {
                e.insert(decode_dependency(&index.directory, dep)?);
            }
        }
        Ok(Self {
            rows,
            dependencies,
            payloads,
            fields,
        })
    }
}
