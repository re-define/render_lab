use crate::scene::*;
use anyhow::{Context, Result, bail};
use glam::Mat4;
use gltf::{image::Format, mesh::Mode};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

fn material_uv(m: &gltf::Material<'_>) -> u32 {
    m.pbr_metallic_roughness()
        .base_color_texture()
        .or_else(|| m.emissive_texture())
        .or_else(|| m.pbr_metallic_roughness().metallic_roughness_texture())
        .map(|t| t.tex_coord())
        .or_else(|| m.normal_texture().map(|t| t.tex_coord()))
        .unwrap_or(0)
}
fn secondary_uv(m: &gltf::Material<'_>) -> Result<Option<u32>> {
    let primary = material_uv(m);
    let mut sets = BTreeSet::new();
    for set in [
        m.normal_texture().map(|t| t.tex_coord()),
        m.emissive_texture().map(|t| t.tex_coord()),
        m.pbr_metallic_roughness()
            .metallic_roughness_texture()
            .map(|t| t.tex_coord()),
    ]
    .into_iter()
    .flatten()
    {
        if set != primary {
            sets.insert(set);
        }
    }
    anyhow::ensure!(
        sets.len() <= 1,
        "material {:?} requires more than two texture coordinate sets",
        m.index()
    );
    Ok(sets.pop_first())
}
fn texture_from_image(image: gltf::image::Data) -> Result<Texture> {
    let (channels, bytes) = match image.format {
        Format::R8 => (1, 1),
        Format::R8G8 => (2, 1),
        Format::R8G8B8 => (3, 1),
        Format::R8G8B8A8 => (4, 1),
        Format::R16 => (1, 2),
        Format::R16G16 => (2, 2),
        Format::R16G16B16 => (3, 2),
        Format::R16G16B16A16 => (4, 2),
        Format::R32G32B32FLOAT => (3, 4),
        Format::R32G32B32A32FLOAT => (4, 4),
    };
    let count = (image.width as usize)
        .checked_mul(image.height as usize)
        .context("glTF image extent overflow")?;
    anyhow::ensure!(
        count > 0 && count.checked_mul(channels * bytes) == Some(image.pixels.len()),
        "invalid glTF image dimensions or byte count"
    );
    let rgba = if image.format == Format::R8G8B8A8 {
        image.pixels
    } else {
        let mut rgba =
            Vec::with_capacity(count.checked_mul(4).context("glTF RGBA extent overflow")?);
        for pixel in image.pixels.chunks_exact(channels * bytes) {
            let mut c = [0, 0, 0, 255];
            for (j, b) in pixel.chunks_exact(bytes).enumerate() {
                c[j] = match bytes {
                    1 => b[0],
                    2 => (u16::from_ne_bytes(b.try_into()?) >> 8) as u8,
                    _ => (f32::from_ne_bytes(b.try_into()?).clamp(0., 1.) * 255.).round() as u8,
                };
            }
            if channels <= 2 {
                let alpha = if channels == 2 { c[1] } else { 255 };
                c = [c[0], c[0], c[0], alpha];
            }
            rgba.extend(c);
        }
        rgba
    };
    Ok(Texture {
        width: image.width,
        height: image.height,
        rgba,
    })
}

/// Validated, self-contained imported scene graph ready to merge into any live [`World`]
/// without cloning the target world or invalidating its change journal.
pub struct ImportedScene {
    world: World,
    roots: Vec<Id>,
}

impl ImportedScene {
    /// Inspect the staged world before merging.
    pub fn staged_world(&self) -> &World {
        &self.world
    }

    /// Root entity IDs inside the staged world (before target-world ID remapping).
    pub fn staged_roots(&self) -> &[Id] {
        &self.roots
    }

    /// Merge all staged entities in-place into `target`, allocating fresh target IDs and
    /// preserving `target`'s `Entities` change journal, regions, clocks, and existing assets.
    pub fn merge_into(self, target: &mut World) -> Result<Vec<Id>> {
        crate::animation::playback::register_scene_hooks();
        let mut ordered_ids: Vec<Id> = self.world.entities.keys().copied().collect();
        ordered_ids.sort_unstable();
        let base_id = target
            .entities
            .max_global_id()
            .map_or(Ok(1), |k| k.checked_add(1).context("entity IDs exhausted"))?;
        let mut id_map = BTreeMap::new();
        for (offset, &old) in ordered_ids.iter().enumerate() {
            let new = base_id
                .checked_add(offset as u64)
                .context("entity IDs exhausted")?;
            anyhow::ensure!(
                new < crate::scene::regions::FIRST,
                "persistent entity IDs exhausted"
            );
            id_map.insert(old, new);
        }
        let unmapped = std::cell::Cell::new(None);
        let remap = |id: Id| {
            if let Some(&mapped) = id_map.get(&id) {
                mapped
            } else {
                // Reject unmapped references into the persistent entity ID namespace so dangling
                // staged references cannot silently bind to pre-existing target entities.
                if id < crate::scene::regions::FIRST {
                    unmapped.set(Some(id));
                }
                id
            }
        };

        let mut prepared = Vec::with_capacity(ordered_ids.len());
        for old_id in ordered_ids {
            let mut entity = self
                .world
                .entities
                .export_entity(old_id)?
                .context("missing staged imported entity")?;
            entity.remap_ids(&remap)?;
            if let Some(bad) = unmapped.get() {
                bail!("imported entity {old_id} references unmapped internal ID {bad}");
            }
            prepared.push((id_map[&old_id], entity));
        }

        for (new_id, entity) in prepared {
            target.entities.insert(new_id, entity);
        }
        Ok(self.roots.into_iter().map(remap).collect())
    }
}

/// Extensible asset-format importer producing an isolated, validated [`ImportedScene`].
pub trait AssetImporter: Send + Sync {
    fn extensions(&self) -> &[&str];
    fn load(&self, path: &Path) -> Result<ImportedScene>;
}

/// Registry dispatching asset file imports by lowercase file extension.
pub struct ImporterRegistry {
    importers: Vec<Box<dyn AssetImporter>>,
}

impl Default for ImporterRegistry {
    fn default() -> Self {
        let mut reg = Self {
            importers: Vec::new(),
        };
        reg.register(Box::new(GltfImporter));
        reg
    }
}

impl ImporterRegistry {
    pub fn register(&mut self, importer: Box<dyn AssetImporter>) {
        self.importers.push(importer);
    }

    pub fn load(&self, path: &Path) -> Result<ImportedScene> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let importer = self
            .importers
            .iter()
            .find(|imp| {
                imp.extensions()
                    .iter()
                    .any(|e| e.eq_ignore_ascii_case(&ext))
            })
            .with_context(|| {
                format!(
                    "unsupported asset extension '.{ext}' for {}",
                    path.display()
                )
            })?;
        importer.load(path)
    }
}

/// Built-in glTF 2.0 / GLB scene importer.
pub struct GltfImporter;

impl AssetImporter for GltfImporter {
    fn extensions(&self) -> &[&str] {
        &["gltf", "glb"]
    }

    fn load(&self, path: &Path) -> Result<ImportedScene> {
        let (doc, buffers, images) =
            gltf::import(path).with_context(|| format!("opening {}", path.display()))?;
        load_gltf_document(&doc, &buffers, images)
    }
}

fn load_gltf_document(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    images: Vec<gltf::image::Data>,
) -> Result<ImportedScene> {
    use sha2::{Digest, Sha256};

    let mut w = World::default();

    // Deduplicate identical decoded images by SHA-256 content hash so duplicate texture slots
    // share one texture entity and Arc payload.
    let mut textures = Vec::with_capacity(images.len());
    let mut texture_by_hash: BTreeMap<[u8; 32], Id> = BTreeMap::new();
    for image in images {
        let tex = texture_from_image(image)?;
        let mut hasher = Sha256::new();
        hasher.update(tex.width.to_le_bytes());
        hasher.update(tex.height.to_le_bytes());
        hasher.update(&tex.rgba);
        let digest: [u8; 32] = hasher.finalize().into();
        let id = *texture_by_hash.entry(digest).or_insert_with(|| {
            w.spawn(Entity {
                texture: Some(Arc::new(tex)),
                ..Default::default()
            })
        });
        textures.push(id);
    }

    let materials = doc
        .materials()
        .map(|m| {
            let p = m.pbr_metallic_roughness();
            w.spawn(Entity {
                name: m.name().unwrap_or("Material").into(),
                material: Some(Box::new(Material {
                    ink: false,
                    surface: SurfaceMaps {
                        normal: m
                            .normal_texture()
                            .map(|t| textures[t.texture().source().index()]),
                        normal_scale: m.normal_texture().map(|t| t.scale()),
                        emissive: m
                            .emissive_texture()
                            .map(|t| textures[t.texture().source().index()]),
                        emission: m.emissive_factor(),
                        diffuse_transmission: 0.,
                        secondary_normal: m
                            .normal_texture()
                            .is_some_and(|t| t.tex_coord() != material_uv(&m)),
                        secondary_emissive: m
                            .emissive_texture()
                            .is_some_and(|t| t.tex_coord() != material_uv(&m)),
                        secondary_mr: p
                            .metallic_roughness_texture()
                            .is_some_and(|t| t.tex_coord() != material_uv(&m)),
                    },
                    shading: Shading::Pbr,
                    gi_hit: GiHitMaterial {
                        two_sided: m.double_sided(),
                        ..Default::default()
                    },
                    base_color: p.base_color_factor(),
                    alpha_mode: match m.alpha_mode() {
                        gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
                        gltf::material::AlphaMode::Mask => AlphaMode::Mask {
                            cutoff: m.alpha_cutoff().unwrap_or(0.5),
                        },
                        gltf::material::AlphaMode::Blend => AlphaMode::Blend,
                    },
                    pbr_map: p
                        .metallic_roughness_texture()
                        .map(|t| PbrMap::MetallicRoughness(textures[t.texture().source().index()])),
                    metallic: p.metallic_factor(),
                    roughness: p.roughness_factor(),
                    texture: p
                        .base_color_texture()
                        .map(|t| textures[t.texture().source().index()]),
                })),
                ..Default::default()
            })
        })
        .collect::<Vec<_>>();

    // Determine active scene nodes and every ancestor/joint/animation target needed by them so
    // unreferenced orphan nodes are pruned before spawning.
    let scene = doc
        .default_scene()
        .or_else(|| doc.scenes().next())
        .context("no glTF scene")?;
    let mut stack: Vec<_> = scene.nodes().collect();
    let mut active = BTreeSet::new();
    while let Some(n) = stack.pop() {
        if active.insert(n.index()) {
            stack.extend(n.children());
        }
    }
    let mut referenced_nodes = active.clone();
    let mut used_skins = BTreeSet::new();
    for n in doc.nodes() {
        if active.contains(&n.index())
            && let Some(s) = n.skin()
        {
            used_skins.insert(s.index());
        }
    }
    let mut parent_index: BTreeMap<usize, usize> = BTreeMap::new();
    for n in doc.nodes() {
        for c in n.children() {
            parent_index.insert(c.index(), n.index());
        }
    }
    let mark_with_ancestors = |idx: usize, set: &mut BTreeSet<usize>| {
        let mut cursor = Some(idx);
        while let Some(cur) = cursor {
            if !set.insert(cur) {
                break;
            }
            cursor = parent_index.get(&cur).copied();
        }
    };
    for s in doc.skins() {
        if used_skins.contains(&s.index()) {
            for j in s.joints() {
                mark_with_ancestors(j.index(), &mut referenced_nodes);
            }
        }
    }
    for anim in doc.animations() {
        for c in anim.channels() {
            let idx = c.target().node().index();
            if referenced_nodes.contains(&idx) {
                mark_with_ancestors(idx, &mut referenced_nodes);
            }
        }
    }

    let mut meshes = BTreeMap::new();
    for mesh in doc.meshes() {
        for p in mesh.primitives() {
            let r = p.reader(|b| Some(&buffers[b.index()].0));
            let positions: Vec<_> = r
                .read_positions()
                .context("primitive missing POSITION")?
                .collect();
            let indices: Vec<u32> = r
                .read_indices()
                .map(|i| i.into_u32().collect())
                .unwrap_or_else(|| (0..positions.len() as u32).collect());
            let indices = match p.mode() {
                Mode::Triangles => indices,
                Mode::TriangleStrip => indices
                    .windows(3)
                    .enumerate()
                    .flat_map(|(i, t)| {
                        if i % 2 == 0 {
                            [t[0], t[1], t[2]]
                        } else {
                            [t[1], t[0], t[2]]
                        }
                    })
                    .collect(),
                Mode::TriangleFan => indices
                    .windows(2)
                    .skip(1)
                    .flat_map(|t| [indices[0], t[0], t[1]])
                    .collect(),
                other => bail!("unsupported glTF primitive mode {other:?}"),
            };
            let material = p.material();
            let uv_set = material_uv(&material);
            let secondary = secondary_uv(&material)?
                .map(|set| {
                    r.read_tex_coords(set)
                        .with_context(|| {
                            format!(
                                "mesh {} primitive {} lacks TEXCOORD_{set}",
                                mesh.index(),
                                p.index()
                            )
                        })
                        .map(|uv| uv.into_f32().collect())
                })
                .transpose()?
                .unwrap_or_default();
            let tangents = material
                .normal_texture()
                .and_then(|_| r.read_tangents())
                .map(Iterator::collect)
                .unwrap_or_default();
            let attributes = SurfaceVertices {
                secondary_uv: secondary,
                tangents,
            };
            let extended = !attributes.secondary_uv.is_empty() || !attributes.tangents.is_empty();
            let id = w.spawn(Entity {
                name: mesh.name().unwrap_or("Mesh").into(),
                surface_vertices: extended.then(|| Arc::new(attributes)),
                mesh: Some(Arc::new(Mesh {
                    positions,
                    indices,
                    normals: r.read_normals().map(Iterator::collect).unwrap_or_default(),
                    uv: r
                        .read_tex_coords(uv_set)
                        .map(|t| t.into_f32().collect())
                        .unwrap_or_default(),
                    joints: r
                        .read_joints(0)
                        .map(|t| t.into_u16().collect())
                        .unwrap_or_default(),
                    weights: r
                        .read_weights(0)
                        .map(|t| t.into_f32().collect())
                        .unwrap_or_default(),
                })),
                ..Default::default()
            });
            meshes.insert((mesh.index(), p.index()), id);
            let targets = r
                .read_morph_targets()
                .map(
                    |(positions, normals, _)| crate::animation::playback::morph::Delta {
                        positions: positions.map(Iterator::collect).unwrap_or_default(),
                        normals: normals.map(Iterator::collect).unwrap_or_default(),
                    },
                )
                .collect();
            crate::animation::playback::morph::store(&mut w, id, targets)?;
        }
    }

    let mut nodes: Vec<Option<Id>> = vec![None; doc.nodes().len()];
    for n in doc.nodes() {
        if !referenced_nodes.contains(&n.index()) {
            continue;
        }
        let id = w.spawn(Entity {
            name: n.name().unwrap_or("Node").into(),
            local: Mat4::from_cols_array_2d(&n.transform().matrix()),
            ..Default::default()
        });
        if let gltf::scene::Transform::Decomposed {
            translation,
            rotation,
            scale,
        } = n.transform()
        {
            crate::animation::playback::store_singular_rest(
                &mut w,
                id,
                translation,
                rotation,
                scale,
            );
        }
        nodes[n.index()] = Some(id);
    }

    let mut clips = Vec::new();
    for animation in doc.animations() {
        use gltf::animation::util::ReadOutputs;
        let tracks = animation
            .channels()
            .filter_map(|c| {
                let target = nodes[c.target().node().index()]?;
                Some((c, target))
            })
            .map(|(c, target)| {
                let r = c.reader(|b| Some(&buffers[b.index()].0));
                let times = r
                    .read_inputs()
                    .context("missing animation times")?
                    .collect();
                let values = match r.read_outputs().context("missing animation outputs")? {
                    ReadOutputs::Translations(v) => TrackValues::Translation(v.collect()),
                    ReadOutputs::Rotations(v) => TrackValues::Rotation(v.into_f32().collect()),
                    ReadOutputs::Scales(v) => TrackValues::Scale(v.collect()),
                    ReadOutputs::MorphTargetWeights(v) => {
                        TrackValues::MorphWeights(v.into_f32().collect())
                    }
                };
                let interpolation = match c.sampler().interpolation() {
                    gltf::animation::Interpolation::Step => Interpolation::Step,
                    gltf::animation::Interpolation::Linear => Interpolation::Linear,
                    gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
                };
                Ok(Track {
                    target,
                    times,
                    values,
                    interpolation,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if !tracks.is_empty() {
            clips.push(w.spawn(Entity {
                name: animation.name().unwrap_or("Animation").into(),
                animation: Some(Arc::new(tracks)),
                ..Default::default()
            }));
        }
    }

    let mut skins: Vec<Option<Id>> = vec![None; doc.skins().len()];
    for s in doc.skins() {
        if !used_skins.contains(&s.index()) {
            continue;
        }
        let joints = s
            .joints()
            .map(|n| nodes[n.index()].expect("referenced skin joint"))
            .collect::<Vec<_>>();
        let inverse_bind = s
            .reader(|b| Some(&buffers[b.index()].0))
            .read_inverse_bind_matrices()
            .map(|m| m.map(|x| Mat4::from_cols_array_2d(&x)).collect())
            .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()]);
        skins[s.index()] = Some(w.spawn(Entity {
            skin: Some(Box::new(Skin {
                joints,
                inverse_bind,
            })),
            ..Default::default()
        }));
    }

    let roots = scene
        .nodes()
        .map(|n| nodes[n.index()].expect("scene root node"))
        .collect();
    for n in doc.nodes() {
        let Some(node_id) = nodes[n.index()] else {
            continue;
        };
        for c in n.children() {
            if let Some(child_id) = nodes[c.index()] {
                w.entities.get_mut(&child_id).unwrap().parent = Some(node_id);
            }
        }
        if !active.contains(&n.index()) {
            continue;
        }
        if let Some(m) = n.mesh() {
            for p in m.primitives() {
                let mesh = crate::animation::playback::morph::instantiate(
                    &mut w,
                    node_id,
                    meshes[&(m.index(), p.index())],
                    n.weights().or_else(|| m.weights()),
                )?;
                w.spawn(Entity {
                    name: format!("{} / {}", m.name().unwrap_or("Mesh"), p.index()),
                    parent: Some(node_id),
                    skin_binding: n.skin().map(|s| skins[s.index()].expect("referenced skin")),
                    instance: Some(Instance::new(
                        mesh,
                        p.material().index().map(|i| materials[i]),
                    )),
                    ..Default::default()
                });
            }
        }
    }
    if !clips.is_empty() {
        crate::animation::playback::attach(&mut w, &clips)?;
    }
    w.validate()?;
    Ok(ImportedScene { world: w, roots })
}

/// Build into an isolated [`ImportedScene`], validate, and merge in-place into `target`
/// so a bad primitive never partially changes the live scene and the live journal is preserved.
pub fn import(target: &mut World, path: &Path) -> Result<Vec<Id>> {
    GltfImporter.load(path)?.merge_into(target)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn imported_rgba_reuses_pixels_and_luma_alpha_expands() -> Result<()> {
        let pixels = vec![4, 16, 127, 252];
        let original = pixels.as_ptr();
        let rgba = texture_from_image(gltf::image::Data {
            pixels,
            format: Format::R8G8B8A8,
            width: 1,
            height: 1,
        })?;
        assert_eq!(rgba.rgba.as_ptr(), original);
        let lum_alpha = [0x41ff_u16, 0x5e00]
            .into_iter()
            .flat_map(u16::to_ne_bytes)
            .collect();
        let rgba = texture_from_image(gltf::image::Data {
            pixels: lum_alpha,
            format: Format::R16G16,
            width: 1,
            height: 1,
        })?;
        assert_eq!(rgba.rgba, [0x41, 0x41, 0x41, 0x5e]);
        assert!(
            texture_from_image(gltf::image::Data {
                pixels: vec![1, 2, 3],
                format: Format::R8G8B8A8,
                width: 1,
                height: 1
            })
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn import_merges_in_place_preserving_journal_and_pruning_orphan_nodes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let gltf_path = dir.path().join("mini.gltf");
        // Single triangle buffer (3 * 3 * 4 = 36 bytes), inline base64 data URI, plus one orphan node.
        let mut bytes = Vec::new();
        for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in v {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let b64 = encode_base64(&bytes);
        let json = format!(
            r#"{{
              "asset": {{ "version": "2.0" }},
              "scene": 0,
              "scenes": [{{ "nodes": [0] }}],
              "nodes": [
                {{ "name": "VisibleTri", "mesh": 0 }},
                {{ "name": "OrphanUnusedNode" }}
              ],
              "meshes": [{{
                "name": "TriMesh",
                "primitives": [{{ "attributes": {{ "POSITION": 0 }} }}]
              }}],
              "buffers": [{{ "uri": "data:application/octet-stream;base64,{b64}", "byteLength": 36 }}],
              "bufferViews": [{{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }}],
              "accessors": [{{
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [1, 1, 0]
              }}]
            }}"#
        );
        std::fs::write(&gltf_path, json)?;

        let mut world = World::demo();
        let existing_id = world.spawn(Entity {
            name: "ExistingNode".into(),
            ..Default::default()
        });
        world.set_typed_component(existing_id, "test.keep", 42u32);
        let assets_before = world.assets.meshes.clone();
        let before_count = world.entities.len();

        // A failing import must leave the target world and its change cursor completely untouched.
        let cursor_before_fail = world.entities.cursor();
        let bad_path = dir.path().join("broken.gltf");
        std::fs::write(&bad_path, "{ not valid gltf")?;
        assert!(import(&mut world, &bad_path).is_err());
        assert_eq!(world.entities.len(), before_count);
        assert!(world.entities.changes(&cursor_before_fail).is_some());

        // A valid import merges in-place without cloning `target`: existing assets & typed columns
        // stay intact, and unreferenced orphan glTF nodes are pruned.
        let roots = import(&mut world, &gltf_path)?;
        assert_eq!(roots.len(), 1);
        assert!(world.entities.len() > before_count);
        assert!(Arc::ptr_eq(&world.assets.meshes, &assets_before));
        assert_eq!(
            world
                .typed_component::<u32>(existing_id, "test.keep")?
                .as_deref(),
            Some(&42u32)
        );
        assert!(
            !world
                .entities
                .values()
                .any(|e| e.name == "OrphanUnusedNode"),
            "orphan unreferenced glTF node must not be spawned"
        );
        world.validate()?;
        Ok(())
    }

    #[test]
    fn merge_into_remaps_animation_player_exactly_once_with_default_hooks() -> Result<()> {
        crate::animation::playback::register_scene_hooks();
        // Pre-populate target with entity IDs 1..=5 so staged IDs 1..=3 overlap their remap targets
        // if remapped twice (e.g. 1 -> 6 -> ? or 1 -> 2 -> 3).
        let mut target = World::default();
        target.spawn(Entity {
            name: "Existing".into(),
            ..Default::default()
        });
        let mut staged = World::default();
        let node = staged.spawn(Entity {
            name: "RigNode".into(),
            ..Default::default()
        });
        let clip = staged.spawn(Entity {
            name: "Clip".into(),
            animation: Some(Arc::new(vec![Track {
                target: node,
                times: vec![0.0, 1.0],
                interpolation: Interpolation::Linear,
                values: TrackValues::Translation(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            }])),
            ..Default::default()
        });
        let player_entity = Entity {
            name: "Player".into(),
            components: [(
                crate::animation::playback::PLAYER.into(),
                serde_json::json!({
                    "clip": clip,
                    "time": 0.0,
                    "looping": true,
                    "paused": false,
                    "speed": 1.0,
                    "events": [],
                    "state": null,
                    "fade": null,
                    "entering": false
                }),
            )]
            .into(),
            ..Default::default()
        };
        let player_id = staged.spawn(player_entity);
        let imported = ImportedScene {
            world: staged,
            roots: vec![node, clip, player_id],
        };
        let roots = imported.merge_into(&mut target)?;
        let [new_node, new_clip, new_player] = [roots[0], roots[1], roots[2]];
        assert_eq!((new_node, new_clip, new_player), (2, 3, 4));
        let merged_player: crate::animation::playback::Player = serde_json::from_value(
            target.entities[&new_player].components[crate::animation::playback::PLAYER].clone(),
        )?;
        assert_eq!(
            merged_player.clip, new_clip,
            "clip reference must be remapped exactly once, not double-remapped"
        );
        target.validate()?;
        Ok(())
    }

    fn encode_base64(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in input.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
            let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }
}
