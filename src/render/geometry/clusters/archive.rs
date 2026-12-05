//! Binary `.clod` persistence for pre-cooked Cluster LOD and hybrid 4x4x4 voxelized plant assets.
use super::{
    bvh::{self, Packed, Streams},
    paging::{PagingMeta, VirtualPaging, virtualize_streams},
};
use crate::{
    render::MeshAsset,
    scene::{ClusterNode, Entity, Id, Mesh, Meshlet, PlantBone, PlantGeometry, World},
};
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex, Weak},
};

type CachedArchiveEntry = (
    Weak<Mesh>,
    Weak<Vec<Meshlet>>,
    Weak<Vec<ClusterNode>>,
    Option<Weak<PlantGeometry>>,
    CookedSummary,
);

type ArchiveCacheKey = ([u8; 32], PathBuf);
type ArchiveCacheMap = HashMap<ArchiveCacheKey, CachedArchiveEntry>;

static ARCHIVE_CACHE: LazyLock<Mutex<ArchiveCacheMap>> = LazyLock::new(Default::default);
use tempfile::NamedTempFile;

const MAGIC: &[u8; 4] = b"CLOD";
const VERSION: u32 = 2;
const FLAG_PLANT: u8 = 1 << 0;
const FLAG_STREAMS: u8 = 1 << 1;
const FLAG_PAGED: u8 = 1 << 2;
const FLAG_MIXED: u8 = 1 << 3;
const FLAG_SKIN: u8 = 1 << 4;

/// Engine-wide component key storing a pre-cooked `.clod` path or logical URI so serialized
/// `World` files omit raw mesh/DAG payloads and rehydrate automatically on load.
pub(crate) const WEIGHTED: &str = "engine.clusters.weighted";
pub const ARCHIVE: &str = "engine.clusters.archive";
const LEGACY_ARCHIVES: &[&str] = &["lab.windward_reach.clod", "lab.highlands.clod"];
const LEGACY_BASALT: &str = "lab.windward_reach.basalt";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CookedSummary {
    pub vertices: usize,
    pub triangles: usize,
    pub meshlets: usize,
    pub dag_groups: usize,
    pub gpu_clusters: u32,
    pub voxel_clusters: u32,
    pub voxel_replacements: u32,
    pub brick_draws: u32,
    pub plant_bones: usize,
    pub streamed_units: usize,
    pub streamed_pages: u32,
}

pub struct CookedAsset {
    pub mesh: Arc<Mesh>,
    pub meshlets: Arc<Vec<Meshlet>>,
    pub hierarchy: Arc<Vec<ClusterNode>>,
    pub plant: Option<Arc<PlantGeometry>>,
    pub summary: CookedSummary,
}

impl CookedAsset {
    pub fn into_entity(self, name: impl Into<String>) -> Entity {
        let mut components = crate::scene::ComponentSet::default();
        if self.plant.is_none() && !self.mesh.weights.is_empty() {
            components.insert(WEIGHTED.into(), true.into());
        }
        Entity {
            components,
            name: name.into(),
            mesh: Some(self.mesh),
            meshlets: Some(self.meshlets),
            hierarchy: Some(self.hierarchy),
            plant: self.plant,
            ..Default::default()
        }
    }

    pub fn spawn_into(self, world: &mut World, name: impl Into<String>) -> Id {
        world.spawn(self.into_entity(name))
    }

    pub fn spawn_archived(
        self,
        world: &mut World,
        name: impl Into<String>,
        archive_uri: impl AsRef<Path>,
    ) -> Id {
        world.spawn(self.into_archived_entity(name, archive_uri))
    }
    pub(crate) fn into_archived_entity(
        self,
        name: impl Into<String>,
        archive_uri: impl AsRef<Path>,
    ) -> Entity {
        let mut entity = self.into_entity(name);
        let normalized = archive_uri.as_ref().to_string_lossy().replace('\\', "/");
        entity.components.insert(ARCHIVE.into(), normalized.into());
        entity
    }
}

/// Rehydrate all entities carrying `engine.clusters.archive` (or legacy archive markers) whose
/// cooked Cluster-LOD geometry was stripped during scene serialization.
pub fn restore_world(world: &mut World) -> Result<()> {
    restore_with(world, |_| None)
}
pub(crate) fn restore_with(
    world: &mut World,
    resolve: impl Fn(&str) -> Option<Result<CookedAsset>>,
) -> Result<()> {
    let ids: Vec<Id> = world
        .entities
        .iter()
        .filter(|(_, e)| {
            (e.hierarchy.is_none() || e.mesh.is_none())
                && (e.components.contains_key(ARCHIVE)
                    || e.components.contains_key(LEGACY_BASALT)
                    || LEGACY_ARCHIVES
                        .iter()
                        .any(|key| e.components.contains_key(key)))
        })
        .map(|(&id, _)| id)
        .collect();
    for id in ids {
        let uri_opt = {
            let ent = &mut world.entities.get_mut(&id).unwrap();
            if ent.components.remove(LEGACY_BASALT).is_some() {
                ent.components.insert(
                    ARCHIVE.into(),
                    crate::assets::primitives::BASALT_ARCHIVE_URI.into(),
                );
            }
            for &legacy in LEGACY_ARCHIVES {
                if let Some(val) = ent.components.remove(legacy)
                    && !ent.components.contains_key(ARCHIVE)
                {
                    ent.components.insert(ARCHIVE.into(), val);
                }
            }
            ent.components
                .get(ARCHIVE)
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .context("invalid engine.clusters.archive string")
                })
                .transpose()?
        };
        let Some(uri) = uri_opt else {
            continue;
        };
        let asset = if uri == crate::assets::primitives::DRAGON_ARCHIVE_URI {
            crate::assets::primitives::load_or_cook_dragon()?
        } else if uri == crate::assets::primitives::BASALT_ARCHIVE_URI {
            crate::assets::primitives::load_or_cook_basalt_ridge()?
        } else if let Some(asset) = resolve(&uri) {
            asset?
        } else {
            load(Path::new(&uri))?
        };
        let row = world.entities.get_mut(&id).unwrap();
        row.mesh = Some(asset.mesh);
        row.meshlets = Some(asset.meshlets);
        row.hierarchy = Some(asset.hierarchy);
        row.plant = asset.plant;
    }
    Ok(())
}

/// Cook skinned primitives once, retaining mesh IDs so instances, materials, skins and
/// animation clips keep their authored bindings. Morph surfaces retain their mutable mesh.
pub fn cook_skinned_world(world: &mut World, directory: &Path) -> Result<Vec<(Id, CookedSummary)>> {
    world.validate()?;
    let meshes: std::collections::BTreeSet<_> = world
        .entities
        .values()
        .filter(|e| e.skin_binding.is_some())
        .filter_map(|e| e.instance.as_ref().map(|i| i.mesh))
        .collect();
    let mut staged = world.clone();
    let mut result = Vec::new();
    std::fs::create_dir_all(directory)?;
    for id in meshes {
        let e = &staged.entities[&id];
        if e.hierarchy.is_some()
            || e.plant.is_some()
            || staged
                .entities
                .has_component(id, crate::animation::playback::morph::SURFACE)
            || e.components
                .get(crate::scene::ORDINARY)
                .and_then(|v| v.as_bool())
                == Some(true)
        {
            continue;
        }
        if e.surface_vertices.is_some() {
            continue;
        }
        let mesh = e.mesh.as_ref().context("missing skinned primitive")?;
        if mesh.weights.is_empty() {
            continue;
        }
        let palette = staged
            .entities
            .values()
            .filter_map(|e| e.instance.as_ref())
            .filter(|i| i.mesh == id)
            .filter_map(|i| {
                i.material.and_then(|m| {
                    staged.entities[&m]
                        .resolved_material(&staged)
                        .ok()
                        .flatten()
                })
            })
            .any(|m| matches!(m.pbr_map, Some(crate::scene::PbrMap::SurfacePalette(_))));
        let mut hash = Sha256::new();
        hash.update(b"weighted-mesh-v1");
        hash.update([u8::from(palette)]);
        for stream in [
            bytemuck::cast_slice::<_, u8>(&mesh.positions),
            bytemuck::cast_slice(&mesh.normals),
            bytemuck::cast_slice(&mesh.uv),
            bytemuck::cast_slice(&mesh.joints),
            bytemuck::cast_slice(&mesh.weights),
            bytemuck::cast_slice(&mesh.indices),
        ] {
            hash.update((stream.len() as u64).to_le_bytes());
            hash.update(stream);
        }
        let path = directory.join(format!("mesh-{:x}.clod", hash.finalize()));
        let cooked = match load(&path) {
            Ok(asset) => asset,
            Err(_) => {
                cook_and_save(&path, (**mesh).clone(), None, palette)?;
                load(&path)?
            }
        };
        let summary = cooked.summary.clone();
        let e = staged.entities.get_mut(&id).unwrap();
        e.mesh = Some(cooked.mesh);
        e.meshlets = Some(cooked.meshlets);
        e.hierarchy = Some(cooked.hierarchy);
        e.components.insert(
            ARCHIVE.into(),
            path.to_string_lossy().replace('\\', "/").into(),
        );
        e.components.insert(WEIGHTED.into(), true.into());
        result.push((id, summary));
    }
    staged.validate()?;
    *world = staged;
    Ok(result)
}

/// Cook a raw `Mesh` (and optional `PlantGeometry` wind/voxel recipe) through Cluster LOD
/// and optional 4x4x4 hybrid voxel brick construction, then atomically persist `.clod`.
pub fn cook_and_save(
    path: &Path,
    mesh: Mesh,
    plant: Option<PlantGeometry>,
    use_palette_attrs: bool,
) -> Result<CookedSummary> {
    let mut temp = World::default();
    let mat_id = if use_palette_attrs {
        let pal = temp.spawn(Entity {
            texture: Some(Arc::new(crate::scene::Texture {
                width: 4,
                height: 2,
                rgba: vec![255; 32],
            })),
            ..Default::default()
        });
        Some(temp.spawn(Entity {
            material: Some(crate::scene::Material {
                pbr_map: Some(crate::scene::PbrMap::SurfacePalette(pal)),
                ..Default::default()
            }),
            ..Default::default()
        }))
    } else {
        None
    };
    let mesh_id = temp.spawn(Entity {
        name: "Cook target".into(),
        mesh: Some(Arc::new(mesh)),
        plant: plant.map(Arc::new),
        ..Default::default()
    });
    if let Some(mat) = mat_id {
        temp.spawn(Entity {
            instance: Some(crate::scene::Instance::new(mesh_id, Some(mat))),
            ..Default::default()
        });
    }
    super::prepare(&mut temp)?;
    let entity = &temp.entities[&mesh_id];
    let asset = MeshAsset::from_entity(entity).context("cooked entity missing mesh")?;
    let mixed = entity
        .plant
        .as_ref()
        .is_some_and(|p| p.voxel_cell_size.is_some());
    let packed = Packed::build(&asset, mixed)?;
    let pages_path = path.with_extension("pages");
    let (paged_streams, paged_info) = virtualize_streams(
        &packed.streams,
        asset.plant.is_some() || !asset.mesh.weights.is_empty(),
        &pages_path,
    )?;
    let (streamed_units, streamed_pages, paging_meta) = match paged_info {
        Some((vp, meta)) => (vp.num_units(), vp.total_pages, Some(meta)),
        None => (0, 0, None),
    };
    let summary = CookedSummary {
        vertices: asset.mesh.positions.len(),
        triangles: asset.mesh.indices.len() / 3,
        meshlets: asset.meshlets.as_ref().unwrap().len(),
        dag_groups: asset.hierarchy.as_ref().unwrap().len(),
        gpu_clusters: paged_streams.count,
        voxel_clusters: paged_streams.voxel_count,
        voxel_replacements: packed.voxel_replacements,
        brick_draws: paged_streams.brick_draws,
        plant_bones: asset.plant.as_ref().map_or(0, |p| p.bones.len()),
        streamed_units,
        streamed_pages,
    };
    let payload = encode_payload(
        &asset,
        &paged_streams,
        packed.voxel_replacements,
        mixed,
        paging_meta.as_ref(),
    )?;
    write_atomic(path, &payload)?;
    Ok(summary)
}

/// Load a pre-cooked `.clod` asset from disk, verify its SHA-256 digest, and register its
/// pre-baked resident root streams and optional companion `.pages` + `.index` virtual package.
pub fn load(path: &Path) -> Result<CookedAsset> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let len = file.metadata()?.len();
    ensure!(
        (40..=256 * 1024 * 1024).contains(&len),
        "invalid .clod file size in {}",
        path.display()
    );
    let mut bytes = Vec::with_capacity(len as usize);
    file.read_to_end(&mut bytes)?;
    ensure!(
        &bytes[..4] == MAGIC,
        "invalid .clod magic in {}",
        path.display()
    );
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    ensure!(
        version == VERSION,
        "unsupported .clod version {version} in {}",
        path.display()
    );
    let expected_hash: [u8; 32] = bytes[8..40].try_into().unwrap();
    let payload = &bytes[40..];
    ensure!(
        Sha256::digest(payload)[..] == expected_hash,
        "checksum mismatch in {}",
        path.display()
    );
    let pages_path = path.with_extension("pages");
    let flags = *payload.first().context("empty .clod payload")?;
    if flags & FLAG_PAGED == 0
        || (pages_path.is_file() && pages_path.with_extension("index").is_file())
    {
        let mut cache = ARCHIVE_CACHE.lock().unwrap();
        cache.retain(|_, (m, ..)| m.strong_count() > 0);
        if let Some((mesh, meshlets, hierarchy, plant, summary)) =
            cache.get(&(expected_hash, pages_path.clone()))
            && let (Some(mesh), Some(meshlets), Some(hierarchy)) =
                (mesh.upgrade(), meshlets.upgrade(), hierarchy.upgrade())
        {
            let plant_upgraded = match plant {
                Some(w) => w.upgrade().map(Some),
                None => Some(None),
            };
            if let Some(plant) = plant_upgraded {
                return Ok(CookedAsset {
                    mesh,
                    meshlets,
                    hierarchy,
                    plant,
                    summary: summary.clone(),
                });
            }
        }
    }
    let cooked = decode_payload(path, payload)?;
    ARCHIVE_CACHE.lock().unwrap().insert(
        (expected_hash, pages_path),
        (
            Arc::downgrade(&cooked.mesh),
            Arc::downgrade(&cooked.meshlets),
            Arc::downgrade(&cooked.hierarchy),
            cooked.plant.as_ref().map(Arc::downgrade),
            cooked.summary.clone(),
        ),
    );
    Ok(cooked)
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn write_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn write_pod_slice<T: bytemuck::Pod>(out: &mut Vec<u8>, items: &[T]) -> Result<()> {
    write_u32(out, u32::try_from(items.len())?);
    out.extend_from_slice(bytemuck::cast_slice(items));
    Ok(())
}
fn write_bytes(out: &mut Vec<u8>, bytes: &[u8]) -> Result<()> {
    write_u32(out, u32::try_from(bytes.len())?);
    out.extend_from_slice(bytes);
    Ok(())
}

fn encode_payload(
    asset: &MeshAsset,
    streams: &Streams,
    voxel_replacements: u32,
    mixed: bool,
    paging_meta: Option<&PagingMeta>,
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(1024 * 1024);
    let mut flags = FLAG_STREAMS;
    if asset.plant.is_none() && !asset.mesh.weights.is_empty() {
        flags |= FLAG_SKIN;
    }
    if asset.plant.is_some() {
        flags |= FLAG_PLANT;
    }
    if mixed {
        flags |= FLAG_MIXED;
    }
    if paging_meta.is_some() {
        flags |= FLAG_PAGED;
    }
    out.push(flags);
    write_u32(&mut out, voxel_replacements);
    write_u32(&mut out, streams.count);
    write_u32(&mut out, streams.voxel_count);
    write_u32(&mut out, streams.brick_draws);

    let m = &asset.mesh;
    write_pod_slice(&mut out, &m.positions)?;
    write_pod_slice(&mut out, &m.normals)?;
    write_pod_slice(&mut out, &m.uv)?;
    write_pod_slice(&mut out, &m.joints)?;
    write_pod_slice(&mut out, &m.weights)?;
    write_pod_slice(&mut out, &m.indices)?;

    if let Some(plant) = &asset.plant {
        write_u32(&mut out, u32::try_from(plant.bones.len())?);
        for bone in &plant.bones {
            for c in bone.pivot {
                write_f32(&mut out, c);
            }
            out.extend_from_slice(&bone.parent.unwrap_or(u16::MAX).to_le_bytes());
            write_f32(&mut out, bone.bend);
        }
        write_f32(&mut out, plant.displacement_bound);
        match plant.voxel_cell_size {
            Some(cell) => {
                out.push(1);
                write_f32(&mut out, cell);
            }
            None => out.push(0),
        }
    }

    let meshlets = asset.meshlets.as_ref().context("missing meshlets")?;
    write_u32(&mut out, u32::try_from(meshlets.len())?);
    for ml in meshlets.iter() {
        write_u32(&mut out, ml.refined_group.unwrap_or(u32::MAX));
        write_pod_slice(&mut out, &ml.triangles)?;
    }

    let hierarchy = asset.hierarchy.as_ref().context("missing hierarchy")?;
    write_u32(&mut out, u32::try_from(hierarchy.len())?);
    for node in hierarchy.iter() {
        for c in node.center {
            write_f32(&mut out, c);
        }
        write_f32(&mut out, node.radius);
        write_f32(&mut out, node.error);
        write_pod_slice(&mut out, &node.meshlets)?;
    }

    write_u32(&mut out, streams.shadow_count);
    write_u64(&mut out, streams.shadow_elements[0]);
    write_u64(&mut out, streams.shadow_elements[1]);
    write_pod_slice(&mut out, &streams.level_widths)?;
    write_bytes(&mut out, &streams.tree)?;
    write_bytes(&mut out, &streams.groups)?;
    write_bytes(&mut out, &streams.clusters)?;
    write_bytes(&mut out, &streams.vertices)?;
    write_bytes(&mut out, &streams.indices)?;
    if let Some(meta) = paging_meta {
        let meta_bytes = serde_json::to_vec(meta)?;
        write_bytes(&mut out, &meta_bytes)?;
    }
    Ok(out)
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("truncated .clod stream")?;
        if end > self.buf.len() {
            bail!("truncated .clod stream");
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn pod_vec<T: bytemuck::Pod>(&mut self) -> Result<Vec<T>> {
        let count = self.u32()? as usize;
        let bytes = count
            .checked_mul(size_of::<T>())
            .context("overflow in .clod slice")?;
        let raw = self.take(bytes)?;
        let mut out = vec![T::zeroed(); count];
        bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(raw);
        Ok(out)
    }
    fn arc_bytes(&mut self) -> Result<Arc<[u8]>> {
        let len = self.u32()? as usize;
        Ok(Arc::from(self.take(len)?))
    }
}

fn decode_payload(clod_path: &Path, payload: &[u8]) -> Result<CookedAsset> {
    let mut r = Reader {
        buf: payload,
        pos: 0,
    };
    let flags = r.u8()?;
    let voxel_replacements = r.u32()?;
    let gpu_clusters = r.u32()?;
    let voxel_clusters = r.u32()?;
    let brick_draws = r.u32()?;

    let mesh = Arc::new(Mesh {
        positions: r.pod_vec()?,
        normals: r.pod_vec()?,
        uv: r.pod_vec()?,
        joints: r.pod_vec()?,
        weights: r.pod_vec()?,
        indices: r.pod_vec()?,
    });

    ensure!(
        flags & (FLAG_PLANT | FLAG_SKIN) != 0 || mesh.weights.is_empty(),
        "weighted cluster archive needs recooking"
    );
    let plant = if flags & FLAG_PLANT != 0 {
        let bone_count = r.u32()? as usize;
        let mut bones = Vec::with_capacity(bone_count);
        for _ in 0..bone_count {
            let pivot = [r.f32()?, r.f32()?, r.f32()?];
            let p = r.u16()?;
            let bend = r.f32()?;
            bones.push(PlantBone {
                parent: (p != u16::MAX).then_some(p),
                pivot,
                bend,
            });
        }
        let displacement_bound = r.f32()?;
        let voxel_cell_size = match r.u8()? {
            0 => None,
            1 => Some(r.f32()?),
            other => bail!("invalid voxel_cell_size tag {other}"),
        };
        Some(Arc::new(PlantGeometry {
            bones,
            displacement_bound,
            voxel_cell_size,
        }))
    } else {
        None
    };

    let meshlet_count = r.u32()? as usize;
    let mut meshlets = Vec::with_capacity(meshlet_count);
    for _ in 0..meshlet_count {
        let refined = r.u32()?;
        meshlets.push(Meshlet {
            refined_group: (refined != u32::MAX).then_some(refined),
            triangles: r.pod_vec()?,
        });
    }
    let meshlets = Arc::new(meshlets);

    let group_count = r.u32()? as usize;
    let mut hierarchy = Vec::with_capacity(group_count);
    for _ in 0..group_count {
        hierarchy.push(ClusterNode {
            center: [r.f32()?, r.f32()?, r.f32()?],
            radius: r.f32()?,
            error: r.f32()?,
            meshlets: r.pod_vec()?,
        });
    }
    let hierarchy = Arc::new(hierarchy);

    let mut streamed_units = 0usize;
    let mut streamed_pages = 0u32;
    if flags & FLAG_STREAMS != 0 {
        let shadow_count = r.u32()?;
        let shadow_elements = [r.u64()?, r.u64()?];
        let level_widths = r.pod_vec()?;
        let streams = Streams {
            tree: r.arc_bytes()?,
            groups: r.arc_bytes()?,
            clusters: r.arc_bytes()?,
            vertices: r.arc_bytes()?,
            indices: r.arc_bytes()?,
            level_widths,
            shadow_elements,
            count: gpu_clusters,
            voxel_count: voxel_clusters,
            brick_draws,
            shadow_count,
        };
        let paging = if flags & FLAG_PAGED != 0 {
            let meta_raw = r.arc_bytes()?;
            let meta: PagingMeta = serde_json::from_slice(&meta_raw)?;
            let vp = VirtualPaging::open(
                clod_path.with_extension("pages"),
                &streams.groups,
                &streams.clusters,
                meta,
            )?;
            streamed_units = vp.num_units();
            streamed_pages = vp.total_pages;
            Some(vp)
        } else {
            None
        };
        let mixed = (flags & FLAG_MIXED) != 0;
        bvh::register_prebuilt(
            &mesh,
            &meshlets,
            &hierarchy,
            plant.as_ref(),
            mixed,
            streams,
            paging,
            voxel_replacements,
        );
    }
    ensure!(r.pos == payload.len(), "trailing bytes in .clod payload");

    let summary = CookedSummary {
        vertices: mesh.positions.len(),
        triangles: mesh.indices.len() / 3,
        meshlets: meshlets.len(),
        dag_groups: hierarchy.len(),
        gpu_clusters,
        voxel_clusters,
        voxel_replacements,
        brick_draws,
        plant_bones: plant.as_ref().map_or(0, |p| p.bones.len()),
        streamed_units,
        streamed_pages,
    };
    Ok(CookedAsset {
        mesh,
        meshlets,
        hierarchy,
        plant,
        summary,
    })
}

fn write_atomic(path: &Path, payload: &[u8]) -> Result<()> {
    let parent = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut tmp = NamedTempFile::new_in(parent)?;
    tmp.write_all(MAGIC)?;
    tmp.write_all(&VERSION.to_le_bytes())?;
    tmp.write_all(&Sha256::digest(payload))?;
    tmp.write_all(payload)?;
    tmp.as_file().sync_all()?;
    tmp.persist(path)?;
    Ok(())
}
