//! A mixed DAG can replace its entire coarsest triangle surface with voxel pages.
//! The original mesh and DAG survive in both live assets and cooked v2 archives.
use super::*;

pub(super) struct SourceGeometry {
    streams: Streams,
    roots: ShadowRoots,
}

fn append<T: Pod>(prefix: &[u8], tail: &[T]) -> Arc<[u8]> {
    [prefix, bytemuck::cast_slice(tail)].concat().into()
}

impl Packed {
    pub(in crate::render::geometry::clusters) fn native_shadow_roots(
        &self,
    ) -> Result<&ShadowRoots> {
        if let Some(roots) = self.shadow_roots.get() {
            return Ok(roots);
        }
        let roots = self.streams.shadow_roots()?;
        Ok(self.shadow_roots.get_or_init(|| roots))
    }

    /// All original raster IDs and page slots keep their meaning. The returned
    /// streams also resolve the optional resident source-root IDs in GI shaders.
    pub(in crate::render::geometry::clusters) fn mega_geometry(
        &self,
    ) -> Result<(&Streams, &ShadowRoots)> {
        let native = self.native_shadow_roots()?;
        if !self.mixed || self.streams.voxel_count == 0 {
            return Ok((&self.streams, native));
        }
        let source = if let Some(source) = self.source_shadow.get() {
            source
        } else {
            let source = self.build_source_root(native)?;
            self.source_shadow.get_or_init(|| source)
        };
        Ok(match source {
            Some(source) => (&source.streams, &source.roots),
            None => (&self.streams, native),
        })
    }

    fn build_source_root(&self, native: &ShadowRoots) -> Result<Option<SourceGeometry>> {
        let mut roots = vec![true; self.dag.len()];
        for group in self.dag.iter() {
            for &id in &group.meshlets {
                let c = self
                    .meshlets
                    .get(id as usize)
                    .context("missing source shadow meshlet")?;
                if let Some(child) = c.refined_group {
                    *roots
                        .get_mut(child as usize)
                        .context("invalid source shadow DAG")? = false;
                }
            }
        }
        let mut faces = Vec::new();
        for (group, root) in self.dag.iter().zip(roots) {
            if root {
                for &id in &group.meshlets {
                    faces.extend_from_slice(&self.meshlets[id as usize].triangles);
                }
            }
        }
        if faces.is_empty() {
            return Ok(None);
        }
        let old = &self.streams;
        let original_clusters: &[Cluster] = bytemuck::try_cast_slice(&old.clusters)
            .map_err(|_| anyhow::anyhow!("invalid shadow cluster table"))?;
        ensure!(
            original_clusters.len() == old.shadow_count as usize,
            "invalid physical shadow cluster count"
        );
        let root = native.ids.first().context("missing native shadow root")?;
        let owner = original_clusters[*root as usize].meta[0];
        let plant_bones = self.plant.as_ref().map(|p| p.bones.as_slice());
        let mut clusters = Vec::new();
        let mut indices = Vec::new();
        pack_triangles(
            &self.mesh,
            &faces,
            [owner, NONE, 0, 0],
            plant_bones,
            0.0002,
            &mut indices,
            &mut clusters,
        )?;
        let cost = [
            clusters.len().try_into()?,
            clusters
                .iter()
                .map(|c| u64::from(c.span[1]))
                .sum::<u64>()
                .try_into()?,
            faces.len().try_into()?,
        ];
        if cost == native.cost || cost.iter().zip(native.cost).any(|(&a, b)| a > b) {
            return Ok(None);
        }
        let shadow_count = old
            .shadow_count
            .checked_add(cost[0])
            .context("source shadow cluster count overflow")?;
        ensure!(
            shadow_count <= 1 << 26,
            "source shadow cluster ID exceeds hit encoding"
        );

        // Paginated archives interleave brick words and compacted vertices. Reuse
        // an original source index only if its entire vertex record is present.
        let plant = self.plant.is_some();
        let stride = if plant { 16 } else { 8 };
        let old_vertices: &[u32] = bytemuck::try_cast_slice(&old.vertices)
            .map_err(|_| anyhow::anyhow!("invalid resident shadow vertices"))?;
        let pad = old_vertices.len().next_multiple_of(stride) - old_vertices.len();
        let mut tail = vec![0; pad];
        let mut encoded = Vec::with_capacity(stride);
        let mut remap = HashMap::new();
        let index_base = u32::try_from(old.indices.len() / 4)?;
        ensure!(
            old.indices.len().is_multiple_of(4)
                && u64::from(index_base) + indices.len() as u64 <= u64::from(u32::MAX),
            "source shadow index stream exceeds addressing"
        );
        for c in &mut clusters {
            let start = c.span[0] as usize;
            for v in &mut indices[start..start + c.span[1] as usize] {
                if let Some(&known) = remap.get(v) {
                    *v = known;
                    continue;
                }
                encoded.clear();
                append_vertex(&mut encoded, &self.mesh, *v as usize, plant)?;
                let original = *v as usize * stride;
                let mapped =
                    if old_vertices.get(original..original + stride) == Some(encoded.as_slice()) {
                        *v
                    } else {
                        let next = u32::try_from((old_vertices.len() + tail.len()) / stride)?;
                        tail.extend_from_slice(&encoded);
                        next
                    };
                remap.insert(*v, mapped);
                *v = mapped;
            }
            c.span[0] += index_base;
            c.span[2] += index_base;
        }
        let streams = Streams {
            clusters: append(&old.clusters, &clusters),
            vertices: if tail.len() == pad {
                old.vertices.clone()
            } else {
                append(&old.vertices, &tail)
            },
            indices: append(&old.indices, &indices),
            shadow_count,
            shadow_elements: [
                old.shadow_elements[0]
                    .checked_add(u64::from(cost[1]))
                    .context("source shadow vertex count overflow")?,
                old.shadow_elements[1]
                    .checked_add(u64::from(cost[2]))
                    .context("source shadow triangle count overflow")?,
            ],
            ..old.clone()
        };
        Ok(Some(SourceGeometry {
            streams,
            roots: ShadowRoots {
                ids: (old.shadow_count..shadow_count).collect(),
                cost,
            },
        }))
    }
}
