//! Spatial search and DAG replacement are separate. BVH leaves name replacement groups.
use super::*;

#[derive(Clone, Copy)]
struct Leaf {
    center: Vec3,
    radius: f32,
    error: f32,
    group: u32,
}
/// Preorder and escape indices allow a lane to skip an entire subtree without a stack.
#[derive(Default)]
pub(super) struct Hierarchy {
    nodes: Vec<[u32; 8]>,
    seeds: Vec<[u32; 2]>,
}
impl Hierarchy {
    pub fn build(groups: &[[u32; 12]]) -> Self {
        let mut leaves: Vec<_> = groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g[5] != u32::MAX)
            .map(|(id, g)| Leaf {
                center: Vec3::new(
                    f32::from_bits(g[0]),
                    f32::from_bits(g[1]),
                    f32::from_bits(g[2]),
                ),
                radius: f32::from_bits(g[3]),
                error: f32::from_bits(g[4]),
                group: id as u32,
            })
            .collect();
        let mut tree = Self::default();
        if !leaves.is_empty() {
            tree.emit(&mut leaves, true);
        }
        tree
    }
    fn emit(&mut self, leaves: &mut [Leaf], partition: bool) {
        let start = self.nodes.len();
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut error = 0f32;
        for leaf in leaves.iter() {
            lo = lo.min(leaf.center - Vec3::splat(leaf.radius));
            hi = hi.max(leaf.center + Vec3::splat(leaf.radius));
            error = error.max(leaf.error);
        }
        let center = if leaves.len() == 1 {
            leaves[0].center
        } else {
            (lo + hi) * 0.5
        };
        let radius = leaves
            .iter()
            .map(|l| l.center.distance(center) + l.radius)
            .fold(0., f32::max);
        let seed = partition && leaves.len() <= 16;
        // Splits above the seed level distribute independent subtrees over GPU lanes.
        if partition && !seed {
            self.split(leaves, hi - lo, true);
            return;
        }
        let group = if leaves.len() == 1 {
            leaves[0].group
        } else {
            u32::MAX
        };
        self.nodes.push([
            center.x.to_bits(),
            center.y.to_bits(),
            center.z.to_bits(),
            radius.to_bits(),
            error.to_bits(),
            group,
            0,
            0,
        ]);
        if leaves.len() > 1 {
            self.split(leaves, hi - lo, false);
        }
        let end = self.nodes.len() as u32;
        self.nodes[start][6] = end;
        if seed {
            self.seeds.push([start as u32, end]);
        }
    }
    fn split(&mut self, leaves: &mut [Leaf], extent: Vec3, partition: bool) {
        let axis = (0..3)
            .max_by(|&a, &b| extent[a].total_cmp(&extent[b]))
            .unwrap();
        let mid = leaves.len() / 2;
        leaves.select_nth_unstable_by(mid, |a, b| {
            a.center[axis]
                .total_cmp(&b.center[axis])
                .then(a.group.cmp(&b.group))
        });
        let (a, b) = leaves.split_at_mut(mid);
        self.emit(a, partition);
        self.emit(b, partition);
    }
    pub fn upload(&self) -> (Arc<[u8]>, Arc<[u8]>) {
        (
            bytemuck::cast_slice(&self.nodes).into(),
            bytemuck::cast_slice(&self.seeds).into(),
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranges_cover_nonroot_groups_once_and_bound_descendants() {
        let mut groups = vec![[0; 12]; 94];
        for (i, g) in groups.iter_mut().enumerate() {
            g[0] = (i as f32).to_bits();
            g[1] = ((i % 7) as f32).to_bits();
            g[3] = (0.1 + i as f32 / 50.).to_bits();
            g[4] = ((i % 9) as f32).to_bits();
        }
        groups[31][5] = u32::MAX;
        let tree = Hierarchy::build(&groups);
        let mut ids = Vec::new();
        let mut end = 0;
        for &[start, next] in &tree.seeds {
            assert_eq!(start, end);
            end = next;
            for (i, n) in tree
                .nodes
                .iter()
                .enumerate()
                .take(next as usize)
                .skip(start as usize)
            {
                assert!(n[6] as usize > i && n[6] <= next);
                if n[5] != u32::MAX {
                    ids.push(n[5]);
                }
                let xyz = |n: &[u32; 8]| {
                    Vec3::new(
                        f32::from_bits(n[0]),
                        f32::from_bits(n[1]),
                        f32::from_bits(n[2]),
                    )
                };
                for c in &tree.nodes[i + 1..n[6] as usize] {
                    if c[5] != u32::MAX {
                        assert!(
                            xyz(n).distance(xyz(c)) + f32::from_bits(c[3])
                                <= f32::from_bits(n[3]) + 1e-5
                        );
                        assert!(f32::from_bits(c[4]) <= f32::from_bits(n[4]));
                    }
                }
            }
        }
        ids.sort_unstable();
        assert_eq!(ids, (0..94).filter(|&i| i != 31).collect::<Vec<_>>());
    }
}
