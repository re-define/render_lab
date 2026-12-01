use super::*;
use std::collections::BTreeSet;

fn test_spruce_canopy() -> Result<World> {
    let mut world = World::default();
    let (_, leaves, joints) =
        crate::assets::foliage::tree(0x71b9, crate::assets::foliage::Species::Spruce);
    let rig = crate::assets::foliage::rig(&leaves, &joints, Some(0.56));
    world.spawn(Entity {
        name: "Spruce canopy".into(),
        mesh: Some(Arc::new(leaves)),
        plant: Some(Arc::new(rig)),
        ..Default::default()
    });
    super::super::prepare(&mut world)?;
    Ok(world)
}

fn test_ridged_terrain() -> Result<World> {
    let n = 64u32;
    let mut positions = Vec::with_capacity(((n + 1) * (n + 1)) as usize);
    let mut indices = Vec::with_capacity((n * n * 6) as usize);
    for y in 0..=n {
        for x in 0..=n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let h = 0.6 * (u * 11.).sin() * (v * 8.).cos() + 0.15 * (v * 37. + u * 25.).sin();
            positions.push([(u - 0.5) * 8., h, (v - 0.5) * 8.]);
        }
    }
    for y in 0..n {
        for x in 0..n {
            let a = y * (n + 1) + x;
            indices.extend([a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2]);
        }
    }
    let mesh = Mesh {
        positions,
        indices,
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    let mut world = World::default();
    let terrain = world.spawn(Entity {
        name: "Ridged terrain".into(),
        mesh: Some(Arc::new(mesh)),
        ..Default::default()
    });
    world.spawn(Entity {
        instance: Some(crate::scene::Instance::new(terrain, None)),
        ..Default::default()
    });
    super::super::prepare(&mut world)?;
    Ok(world)
}

#[test]
fn canopy_stores_voxel_replacements_at_multiple_dag_levels() -> Result<()> {
    let world = test_spruce_canopy()?;
    let canopy = world
        .entities
        .values()
        .find(|e| e.name == "Spruce canopy")
        .unwrap();
    let asset = MeshAsset::from_entity(canopy).unwrap();
    let packed = Packed::build(&asset, true)?;
    let groups: &[Group] = bytemuck::cast_slice(&packed.streams.groups);
    let clusters: &[Cluster] = bytemuck::cast_slice(&packed.streams.clusters);
    let mut voxel_levels = BTreeSet::new();
    let mut parent_counts = std::collections::BTreeMap::new();
    let mut replaced = BTreeSet::new();
    let mut triangles = BTreeSet::new();
    for cluster in &clusters[..packed.streams.count as usize] {
        let [owner, child, level, kind] = cluster.meta;
        if child != NONE {
            assert!(child < owner);
            assert!(groups[child as usize].error <= groups[owner as usize].error);
        }
        if kind & 1 != 0 {
            assert_ne!(child, NONE);
            assert!((1..=128).contains(&(kind >> 1)));
            let pages = &clusters[cluster.span[2] as usize..][..cluster.span[1] as usize];
            assert!(
                pages.iter().all(|p| p.span[1] <= 64
                    && p.span[3] <= 64
                    && p.meta[..3] == cluster.meta[..3])
            );
            assert_eq!(
                pages.iter().map(|p| p.span[3]).sum::<u32>(),
                cluster.span[3]
            );
            voxel_levels.insert(level);
            replaced.insert(child);
            *parent_counts.entry(child).or_insert(0usize) += 1;
        } else {
            triangles.insert(child);
        }
    }
    let mut mixed = 0;
    let mut voxel_children = 0;
    for &child in &replaced {
        let group = &groups[child as usize];
        let cut = &clusters[group.first_cluster as usize..][..group.cluster_count as usize];
        let count = cut.iter().filter(|c| c.meta[3] & 1 != 0).count();
        voxel_children += usize::from(count != 0);
        mixed += usize::from(count != 0 && count != cut.len());
    }
    eprintln!(
        "Spruce: {} voxel replacements, {} from voxel children, {} from mixed children, {} emitted parents, {} groups with multiple parents",
        replaced.len(),
        voxel_children,
        mixed,
        parent_counts.values().sum::<usize>(),
        parent_counts.values().filter(|&&n| n > 1).count()
    );
    assert!(mixed > 0 && voxel_children >= mixed);
    assert!(voxel_levels.len() >= 2);
    assert!(triangles.contains(&NONE));
    assert!(replaced.is_disjoint(&triangles));
    assert_eq!(packed.voxel_replacements as usize, replaced.len());
    let plain = Packed::build(&asset, false)?;
    assert_eq!(plain.voxel_replacements, 0);
    Ok(())
}

#[test]
fn mixed_frontier_crosses_saved_boundaries_and_uses_each_leaf_once() -> Result<()> {
    let world = test_spruce_canopy()?;
    let canopy = world
        .entities
        .values()
        .find(|e| e.name == "Spruce canopy")
        .unwrap();
    let mut asset = MeshAsset::from_entity(canopy).unwrap();
    let slots = asset.meshlets.as_ref().unwrap();
    let stored = asset.hierarchy.as_ref().unwrap();
    let size = asset.plant.as_ref().unwrap().voxel_cell_size.unwrap();
    let dag = voxels::Hierarchy::build(&asset.mesh, slots, stored, size)?;
    let mut source_owner = HashMap::new();
    let mut leaf_ids = vec![];
    for (owner, g) in stored.iter().enumerate() {
        for &id in &g.meshlets {
            let c = &slots[id as usize];
            if c.refined_group.is_none() {
                leaf_ids.push(id);
                for &f in &c.triangles {
                    assert!(source_owner.insert(f, owner).is_none());
                }
            }
        }
    }
    let mut seen = vec![0; dag.meshlets.len()];
    let mut leaf_faces = BTreeSet::new();
    let mut crossed = 0;
    for group in &dag.nodes {
        let mut owners = BTreeSet::new();
        for &id in &group.meshlets {
            seen[id as usize] += 1;
            let c = &dag.meshlets[id as usize];
            if c.refined_group.is_none() {
                for &f in &c.triangles {
                    owners.insert(source_owner[&f]);
                    assert!(leaf_faces.insert(f));
                }
            }
        }
        crossed += usize::from(owners.len() > 1);
    }
    assert_eq!(leaf_faces.len(), source_owner.len());
    assert!(seen.iter().all(|&n| n == 1));
    // The input and runtime use the same triangle partitioner. Their first all-triangle level
    // may coincide. Compare descendant sets after actual parents have re-entered grouping.
    let ancestry = |nodes: &[ClusterNode], slots: &[Meshlet]| {
        let mut sets = Vec::<BTreeSet<u32>>::new();
        for n in nodes {
            let mut represented = BTreeSet::new();
            for &id in &n.meshlets {
                let m = &slots[id as usize];
                if let Some(child) = m.refined_group {
                    represented.extend(&sets[child as usize]);
                } else {
                    represented.insert(m.triangles[0]);
                }
            }
            sets.push(represented);
        }
        sets
    };
    let archived = ancestry(stored, slots).into_iter().collect::<BTreeSet<_>>();
    let regenerated = ancestry(&dag.nodes, &dag.meshlets);
    let changed = regenerated
        .iter()
        .filter(|set| !archived.contains(*set))
        .count();
    assert!(
        changed > 0,
        "regrouped ancestors should differ after the first reductions"
    );
    eprintln!(
        "Spruce regroup: {crossed} first-level boundary crossings, {changed} new ancestry sets, {} groups, {} roots, {} source leaf triangles",
        dag.nodes.len(),
        dag.nodes.iter().filter(|n| n.error == f32::MAX).count(),
        leaf_faces.len()
    );
    let a = Packed::build(&asset, true)?.streams;
    // A valid leaf-only archive has different group membership and traversal order.
    // An unreferenced meshlet in the archive must not enter the ray scene or the rendered cut.
    let orphan = slots[leaf_ids[0] as usize].clone();
    Arc::make_mut(asset.meshlets.as_mut().unwrap()).push(orphan);
    leaf_ids.reverse();
    let mut alternate = vec![
        ClusterNode {
            meshlets: vec![],
            center: [0.; 3],
            radius: 100.,
            error: f32::MAX
        };
        7
    ];
    for (i, id) in leaf_ids.into_iter().enumerate() {
        alternate[i % 7].meshlets.push(id);
    }
    asset.hierarchy = Some(Arc::new(alternate));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let b = pool.install(|| Packed::build(&asset, true))?.streams;
    for (x, y) in [
        (&a.tree, &b.tree),
        (&a.groups, &b.groups),
        (&a.clusters, &b.clusters),
        (&a.indices, &b.indices),
        (&a.vertices, &b.vertices),
    ] {
        assert!(
            x == y,
            "mixed DAG changed with old partition or worker count"
        );
    }
    Ok(())
}

#[test]
fn each_leaf_owns_one_complete_group() -> Result<()> {
    let world = test_ridged_terrain()?;
    let entity = world
        .entities
        .values()
        .find(|e| e.hierarchy.is_some())
        .unwrap();
    let packed = Packed::build(&MeshAsset::from_entity(entity).unwrap(), true)?.streams;
    let nodes: &[Node] = bytemuck::cast_slice(&packed.tree);
    let groups: &[Group] = bytemuck::cast_slice(&packed.groups);
    let clusters: &[Cluster] = bytemuck::cast_slice(&packed.clusters);
    let mut group_hits = vec![0; groups.len()];
    let mut cluster_hits = vec![0; clusters.len()];
    let mut frontier = vec![0usize];
    let mut widths = vec![];
    while !frontier.is_empty() {
        let jobs = frontier
            .iter()
            .filter(|&&id| id == 0 || nodes[id].children != 0)
            .count();
        if jobs > 0 {
            widths.push(jobs as u32);
        }
        let mut next = Vec::new();
        for id in frontier {
            let node = nodes[id];
            if node.children > 0 {
                assert!(node.children <= 8);
                assert_eq!(node.group, NONE);
                next.extend((node.first..node.first + node.children).map(|i| i as usize));
                continue;
            }
            let group = groups[node.group as usize];
            group_hits[node.group as usize] += 1;
            assert_eq!(node.projection, group.sphere);
            assert_eq!(node.max_error, group.error);
            for i in group.first_cluster..group.first_cluster + group.cluster_count {
                assert_eq!(clusters[i as usize].meta[0], node.group);
                cluster_hits[i as usize] += 1;
            }
        }
        frontier = next;
    }
    assert_eq!(widths, packed.level_widths);
    assert!(group_hits.iter().all(|&n| n == 1));
    assert!(cluster_hits.iter().all(|&n| n == 1));
    Ok(())
}
