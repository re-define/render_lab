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
        .map_or(0, |t| t.tex_coord())
}
fn imported_hit_material(m: &gltf::Material<'_>, textures: &[Id]) -> GiHitMaterial {
    let mut hit = GiHitMaterial {
        two_sided: m.double_sided(),
        ..Default::default()
    };
    let factor = m.emissive_factor();
    if factor == [0.; 3] {
        return hit;
    }
    if let Some(map) = m.emissive_texture() {
        // Ray vertices currently carry one UV channel, selected with the same rule as raster.
        if map.tex_coord() == material_uv(m) {
            hit.model = GiHitModel::Program {
                nodes: vec![
                    GiNode::Texture(GiTexture::Inherit),
                    GiNode::Texture(GiTexture::Texture(textures[map.texture().source().index()])),
                    GiNode::Constant(factor),
                    GiNode::Multiply([1, 2]),
                ],
                diffuse: 0,
                emission: 3,
            };
        }
    } else {
        hit.emission = factor;
    }
    hit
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

/// Build into a temporary world so a bad primitive never partially changes the live scene.
pub fn import(target: &mut World, path: &Path) -> Result<Vec<Id>> {
    let (doc, buffers, images) =
        gltf::import(path).with_context(|| format!("opening {}", path.display()))?;
    let mut w = target.clone();
    let mut textures = Vec::new();
    for image in images {
        textures.push(w.spawn(Entity {
            texture: Some(Arc::new(texture_from_image(image)?)),
            ..Default::default()
        }));
    }
    let materials = doc
        .materials()
        .map(|m| {
            let p = m.pbr_metallic_roughness();
            w.spawn(Entity {
                name: m.name().unwrap_or("Material").into(),
                material: Some(Material {
                    shading: Shading::Pbr,
                    gi_hit: imported_hit_material(&m, &textures),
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
                        .filter(|t| t.tex_coord() == material_uv(&m))
                        .map(|t| PbrMap::MetallicRoughness(textures[t.texture().source().index()])),
                    metallic: p.metallic_factor(),
                    roughness: p.roughness_factor(),
                    texture: p
                        .base_color_texture()
                        .map(|t| textures[t.texture().source().index()]),
                }),
                ..Default::default()
            })
        })
        .collect::<Vec<_>>();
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
            let uv_set = material_uv(&p.material());
            let id = w.spawn(Entity {
                name: mesh.name().unwrap_or("Mesh").into(),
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
    let nodes = doc
        .nodes()
        .map(|n| {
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
            id
        })
        .collect::<Vec<_>>();
    let mut clips = Vec::new();
    for animation in doc.animations() {
        use gltf::animation::util::ReadOutputs;
        let tracks = animation
            .channels()
            .map(|c| {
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
                    target: nodes[c.target().node().index()],
                    times,
                    values,
                    interpolation,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        clips.push(w.spawn(Entity {
            name: animation.name().unwrap_or("Animation").into(),
            animation: Some(Arc::new(tracks)),
            ..Default::default()
        }));
    }
    let skins = doc
        .skins()
        .map(|s| {
            let joints = s.joints().map(|n| nodes[n.index()]).collect::<Vec<_>>();
            let inverse_bind = s
                .reader(|b| Some(&buffers[b.index()].0))
                .read_inverse_bind_matrices()
                .map(|m| m.map(|x| Mat4::from_cols_array_2d(&x)).collect())
                .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()]);
            w.spawn(Entity {
                skin: Some(Skin {
                    joints,
                    inverse_bind,
                }),
                ..Default::default()
            })
        })
        .collect::<Vec<_>>();
    let scene = doc
        .default_scene()
        .or_else(|| doc.scenes().next())
        .context("no glTF scene")?;
    let roots = scene.nodes().map(|n| nodes[n.index()]).collect();
    let mut stack: Vec<_> = scene.nodes().collect();
    let mut active = BTreeSet::new();
    while let Some(n) = stack.pop() {
        if active.insert(n.index()) {
            stack.extend(n.children());
        }
    }
    for n in doc.nodes() {
        for c in n.children() {
            w.entities.get_mut(&nodes[c.index()]).unwrap().parent = Some(nodes[n.index()]);
        }
        if !active.contains(&n.index()) {
            continue;
        }
        if let Some(m) = n.mesh() {
            for p in m.primitives() {
                let mesh = crate::animation::playback::morph::instantiate(
                    &mut w,
                    nodes[n.index()],
                    meshes[&(m.index(), p.index())],
                    n.weights().or_else(|| m.weights()),
                )?;
                w.spawn(Entity {
                    name: format!("{} / {}", m.name().unwrap_or("Mesh"), p.index()),
                    parent: Some(nodes[n.index()]),
                    skin_binding: n.skin().map(|s| skins[s.index()]),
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
    *target = w;
    Ok(roots)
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
}
