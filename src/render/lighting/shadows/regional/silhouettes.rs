//! A paged silhouette table for mesh identities that change after world assembly.
use super::*;
use crate::{rdg::rows::Rows, render::MeshAsset};
use std::{ops::Range, sync::Weak};

type Catalog = BTreeMap<MeshId, Arc<MeshAsset>>;

#[derive(Default)]
pub(super) struct Streamed {
    catalog: Weak<Catalog>,
    shapes: BTreeMap<MeshId, (Weak<MeshAsset>, Shape)>,
    rows: Option<Rows>,
    free: Vec<Range<usize>>,
}

impl Streamed {
    pub(super) fn update_catalog(&mut self, catalog: &Arc<Catalog>) {
        let version = Arc::downgrade(catalog);
        if Weak::ptr_eq(&self.catalog, &version) {
            return;
        }
        self.catalog = version;
        self.shapes.retain(|id, (asset, shape)| {
            if catalog
                .get(id)
                .is_some_and(|current| std::ptr::eq(asset.as_ptr(), Arc::as_ptr(current)))
            {
                return true;
            }
            let [base, count] = shape.range;
            self.free
                .push(base as usize..base as usize + 3 * count as usize);
            false
        });
        if self.shapes.is_empty() {
            self.free.clear();
            self.rows = None;
        } else {
            self.free.sort_unstable_by_key(|r| r.start);
            self.free.dedup_by(|right, left| {
                if left.end == right.start {
                    left.end = right.end;
                    true
                } else {
                    false
                }
            });
            let rows = self.rows.as_mut().unwrap();
            if self.free.last().is_some_and(|r| r.end == rows.bytes() / 16) {
                rows.resize_words(self.free.pop().unwrap().start * 4);
            }
        }
    }

    pub(super) fn resolve(
        &mut self,
        id: MeshId,
        asset: &Arc<MeshAsset>,
        target: usize,
        prefix: &[u8],
    ) -> Result<&Shape> {
        if let std::collections::btree_map::Entry::Vacant(entry) = self.shapes.entry(id) {
            let mut vertices = Vec::new();
            // The root cut is already cooked into the .clod DAG and does not depend on page residency.
            let roots = asset.root_triangle_indices()?;
            let source = roots.as_deref().unwrap_or(&asset.mesh.indices);
            let mut shape = Shape::build(
                asset.mesh.clone(),
                source,
                target,
                &mut vertices,
                &mut Workspace::default(),
            )?;
            let rows = self.rows.get_or_insert_with(|| {
                let mut rows = Rows::words();
                rows.resize_words(prefix.len() / 4);
                rows.write_words(0, prefix);
                rows
            });
            let len = vertices.len();
            let start = if let Some(i) = self.free.iter().position(|r| r.len() >= len) {
                let start = self.free[i].start;
                self.free[i].start += len;
                if self.free[i].is_empty() {
                    self.free.remove(i);
                }
                start
            } else {
                let start = rows.bytes() / 16;
                rows.resize_words((start + len) * 4);
                start
            };
            rows.write_words(start * 4, bytemuck::cast_slice(&vertices));
            shape.range[0] = start.try_into()?;
            entry.insert((Arc::downgrade(asset), shape));
        }
        Ok(&self.shapes[&id].1)
    }

    pub(super) fn bind(&self, graph: &mut FrameGraph, prefix: &Arc<[u8]>) -> Resource {
        const NAME: &str = "Regional shadow silhouette library";
        match &self.rows {
            Some(rows) => graph.table(NAME, rows),
            None => graph.resident_input(NAME, prefix.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regional_silhouette_range_reuse_preserves_in_flight_vertices() -> Result<()> {
        let asset = |shift: f32| {
            let mut mesh = crate::assets::primitives::cube();
            for p in &mut mesh.positions {
                p[0] += shift;
            }
            Arc::new(
                MeshAsset::from_entity(&Entity {
                    mesh: Some(Arc::new(mesh)),
                    ..Default::default()
                })
                .unwrap(),
            )
        };
        let first = MeshId(1);
        let second = MeshId(2);
        let mut catalog = Arc::new(Catalog::from([(first, asset(0.)), (second, asset(4.))]));
        let prefix: Arc<[u8]> = Arc::from([0; 16]);
        let mut stream = Streamed::default();
        stream.update_catalog(&catalog);
        let original = stream.resolve(first, &catalog[&first], 32, &prefix)?.range;
        stream.resolve(second, &catalog[&second], 32, &prefix)?;
        let mut old_frame = FrameGraph::new([1, 1]);
        let old = stream.bind(&mut old_frame, &prefix);
        let row = original[0] as usize * 4;
        let old_x = old_frame.tables[&old].record(row).to_vec();

        Arc::make_mut(&mut catalog).insert(first, asset(12.));
        stream.update_catalog(&catalog);
        assert_eq!(
            stream.resolve(first, &catalog[&first], 32, &prefix)?.range,
            original
        );
        let mut new_frame = FrameGraph::new([1, 1]);
        let new = stream.bind(&mut new_frame, &prefix);
        assert_ne!(new_frame.tables[&new].record(row), old_x);
        assert_eq!(old_frame.tables[&old].record(row), old_x);

        stream.update_catalog(&Arc::default());
        assert!(stream.rows.is_none());
        assert_eq!(old_frame.tables[&old].record(row), old_x);
        Ok(())
    }
}
