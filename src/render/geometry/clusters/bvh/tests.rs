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
fn shadow_root_cut_uses_every_root_cluster_and_counts_physical_pages_once() -> Result<()> {
    let groups = vec![Group::zeroed(); 4];
    // Groups 2 and 3 jointly replace group 0. Group 1 is an independent root.
    let cluster = |owner, child, kind, span| Cluster {
        meta: [owner, child, 0, kind],
        sphere: [0.; 4],
        span,
    };
    let mut entries = vec![
        cluster(0, NONE, 0, [0, 3, 0, 1]),
        cluster(1, NONE, 0, [0, 4, 0, 2]),
        cluster(2, 0, 0, [0, 5, 0, 3]),
        cluster(3, 0, 1, [0, 2, 4, 0]),
        cluster(3, 0, 1, [0, 8, 0, 6]),
        cluster(3, 0, 1, [0, 16, 0, 12]),
    ];
    let mut streams = Streams {
        groups: bytes(&groups),
        clusters: bytes(&entries),
        count: 4,
        tree: bytes::<u8>(&[]),
        vertices: bytes::<u8>(&[]),
        indices: bytes::<u8>(&[]),
        level_widths: vec![],
        shadow_elements: [0; 2],
        voxel_count: 1,
        brick_draws: 0,
        shadow_count: 6,
    };
    let roots = streams.shadow_roots()?;
    assert_eq!(roots.ids, [1, 2, 3]);
    assert_eq!(roots.cost, [4, 33, 23]);
    entries[3].span[2] = 12;
    streams.clusters = bytes(&entries);
    assert!(streams.shadow_roots().is_err());
    Ok(())
}

fn check_source_triangles(packed: &Packed) -> Result<[u32; 3]> {
    let old = &packed.streams;
    let (rt, roots) = packed.mega_geometry()?;
    assert!(rt.shadow_count > old.shadow_count);
    assert_eq!(rt.count, old.count);
    assert_eq!(rt.voxel_count, old.voxel_count);
    assert_eq!(rt.brick_draws, old.brick_draws);
    assert!(Arc::ptr_eq(&old.groups, &rt.groups) && Arc::ptr_eq(&old.tree, &rt.tree));
    assert!(
        rt.clusters.starts_with(&old.clusters)
            && rt.vertices.starts_with(&old.vertices)
            && rt.indices.starts_with(&old.indices)
    );
    assert_eq!(
        roots.ids,
        (old.shadow_count..rt.shadow_count).collect::<Vec<_>>()
    );
    assert_eq!(
        rt.shadow_elements,
        [
            old.shadow_elements[0] + u64::from(roots.cost[1]),
            old.shadow_elements[1] + u64::from(roots.cost[2])
        ]
    );
    let child: BTreeSet<_> = packed
        .meshlets
        .iter()
        .filter_map(|m| m.refined_group)
        .collect();
    let mut expected = packed
        .dag
        .iter()
        .enumerate()
        .filter(|(i, _)| !child.contains(&(*i as u32)))
        .flat_map(|(_, g)| &g.meshlets)
        .flat_map(|&id| &packed.meshlets[id as usize].triangles)
        .flat_map(|&face| &packed.mesh.indices[face as usize * 3..][..3]);
    let records: &[Cluster] = bytemuck::cast_slice(&rt.clusters);
    let indices: &[u32] = bytemuck::cast_slice(&rt.indices);
    let vertices: &[u32] = bytemuck::cast_slice(&rt.vertices);
    for &id in &roots.ids {
        let page = &records[id as usize];
        assert_eq!(page.meta[2..], [0, 0]); // Resident triangle addressing with no stream slot.
        assert!((1..=64).contains(&page.span[1]) && (1..=64).contains(&page.span[3]));
        for tri in &indices[page.span[2] as usize..][..page.span[3] as usize] {
            for corner in 0..3 {
                let local = (tri >> (8 * corner)) & 255;
                assert!(local < page.span[1]);
                let v = indices[(page.span[0] + local) as usize] as usize * 16;
                let i = *expected.next().expect("more RT corners than source") as usize;
                let mesh = &packed.mesh;
                let [x, y, z] = mesh.positions[i];
                let [u, vv] = mesh.uv.get(i).copied().unwrap_or_default();
                let [nx, ny, nz] = mesh.normals.get(i).copied().unwrap_or_default();
                assert_eq!(
                    vertices[v..v + 8],
                    [x, y, z, u, nx, ny, nz, vv].map(f32::to_bits)
                );
                assert_eq!(vertices[v + 8..v + 12], mesh.joints[i].map(u32::from));
                assert_eq!(vertices[v + 12..v + 16], mesh.weights[i].map(f32::to_bits));
            }
        }
    }
    assert!(expected.next().is_none());
    assert!(std::ptr::eq(rt, packed.mega_geometry()?.0));
    Ok(roots.cost)
}

#[test]
fn source_shadow_roots_extend_real_v2_streams_without_moving_raster_hits() -> Result<()> {
    for (stem, triangles) in [
        ("imperial_pine_canopy", 21),
        ("sacred_banyan_canopy", 19),
        ("blossom_fern", 17),
    ] {
        let loaded = super::super::archive::load(
            &std::path::Path::new("assets/citadel").join(format!("{stem}.clod")),
        )?;
        let asset = MeshAsset::from_entity(&loaded.into_entity(stem)).unwrap();
        let packed = Packed::acquire(&asset, true)?;
        assert!(packed.paging.is_some());
        let cost = check_source_triangles(&packed)?;
        assert_eq!([cost[0], cost[2]], [1, triangles]);
    }
    Ok(())
}

#[test]
fn source_shadow_roots_reuse_nonpaged_vertices_and_triangle_only_streams() -> Result<()> {
    let world = test_spruce_canopy()?;
    let e = world
        .entities
        .values()
        .find(|e| e.name == "Spruce canopy")
        .unwrap();
    let asset = MeshAsset::from_entity(e).unwrap();
    let mixed = Packed::build(&asset, true)?;
    let cost = check_source_triangles(&mixed)?;
    eprintln!(
        "Spruce source root cost {cost:?}; native {:?}",
        mixed.native_shadow_roots()?.cost
    );
    assert_eq!(cost[0], 1);
    assert!(Arc::ptr_eq(
        &mixed.streams.vertices,
        &mixed.mega_geometry()?.0.vertices
    ));
    let standard = Packed::build(&asset, false)?;
    let (rt, root) = standard.mega_geometry()?;
    assert!(
        std::ptr::eq(rt, &standard.streams) && std::ptr::eq(root, standard.native_shadow_roots()?)
    );
    Ok(())
}

#[test]
fn source_shadow_roots_split_at_native_vertex_and_triangle_limits() -> Result<()> {
    let mesh = Mesh {
        positions: (0..66).map(|i| [i as f32, 0., 0.]).collect(),
        indices: (0..66).collect(),
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    for (faces, expected) in [
        ((0..22).collect::<Vec<_>>(), vec![[63, 21], [3, 1]]),
        (vec![0; 65], vec![[3, 64], [3, 1]]),
    ] {
        let mut clusters = vec![];
        let mut indices = vec![];
        pack_triangles(
            &mesh,
            &faces,
            [0, NONE, 0, 0],
            None,
            0.,
            &mut indices,
            &mut clusters,
        )?;
        assert_eq!(
            clusters
                .iter()
                .map(|c| [c.span[1], c.span[3]])
                .collect::<Vec<_>>(),
            expected
        );
    }
    Ok(())
}

#[test]
fn per_cluster_bone_bounds_stay_tight_near_root_and_expand_at_tips() -> Result<()> {
    let bones = [
        PlantBone {
            parent: None,
            pivot: [0., 0., 0.],
            bend: 0.05,
        },
        PlantBone {
            parent: Some(0),
            pivot: [0., 2., 0.],
            bend: 0.25,
        },
    ];
    let mesh = Mesh {
        positions: vec![
            // Root triangle near pivot 0
            [0., 0.1, 0.],
            [0.2, 0.1, 0.],
            [0.1, 0.3, 0.],
            // Tip triangle high up on flexible branch bone 1
            [0., 5.0, 0.],
            [0.2, 5.0, 0.],
            [0.1, 5.2, 0.],
        ],
        indices: vec![0, 1, 2, 3, 4, 5],
        normals: vec![[0., 0., 1.]; 6],
        uv: vec![[0., 0.]; 6],
        joints: vec![
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
        ],
        weights: vec![[1., 0., 0., 0.]; 6],
    };
    let (mut root_clusters, mut tip_clusters, mut indices) = (vec![], vec![], vec![]);
    pack_triangles(
        &mesh,
        &[0],
        [0, NONE, 0, 0],
        Some(&bones),
        0.,
        &mut indices,
        &mut root_clusters,
    )?;
    pack_triangles(
        &mesh,
        &[1],
        [0, NONE, 0, 0],
        Some(&bones),
        0.,
        &mut indices,
        &mut tip_clusters,
    )?;
    assert!(
        root_clusters[0].sphere[3] < 0.3,
        "root cluster sphere should stay tight, got {}",
        root_clusters[0].sphere[3]
    );
    assert!(
        tip_clusters[0].sphere[3] > 1.5
            && tip_clusters[0].sphere[3] > root_clusters[0].sphere[3] * 5.,
        "tip cluster sphere should expand for kinematic sway, got {}",
        tip_clusters[0].sphere[3]
    );
    Ok(())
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
