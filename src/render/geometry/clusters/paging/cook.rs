//! Offline `.clod` v2 virtualization: partitions cooked `Streams` into a compact resident
//! root DAG cut (`page_slot = 0`) plus 64 KiB physical pages (`Package` `.pages` + `.index`).
use super::{PagingMeta, VirtualPaging, VirtualizedStreams, group_work};
use crate::{
    render::clusters::bvh::{Cluster, GROUP_RESIDENT, Group, NONE, Streams},
    streaming::{PAGE_BYTES, Package},
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Mutex},
};

const PAGE_WORDS: usize = PAGE_BYTES / 4;
const MIN_STREAMABLE_BYTES: usize = 16 * 1024;
const MAX_UNITS_PER_ASSET: usize = 24;

/// Partition cooked `Streams` into a compact resident root cut (`Streams`) plus a 64 KiB-paged
/// `Package` (`pages_path` + `.index`) when streamable refinement data exceeds `MIN_STREAMABLE_BYTES`.
pub(in crate::render::geometry::clusters) fn virtualize_streams(
    streams: &Streams,
    weighted_vertices: bool,
    pages_path: &Path,
) -> Result<VirtualizedStreams> {
    let base_groups: &[Group] = bytemuck::cast_slice(&streams.groups);
    let all_clusters: &[Cluster] = bytemuck::cast_slice(&streams.clusters);
    let old_verts: &[u32] = bytemuck::cast_slice(&streams.vertices);
    let old_indices: &[u32] = bytemuck::cast_slice(&streams.indices);
    let logical_count = streams.count as usize;
    let num_groups = base_groups.len();

    let mut group_parents: Vec<Vec<u32>> = vec![Vec::new(); num_groups];
    for c in &all_clusters[..logical_count] {
        let owner = c.meta[0];
        let child = c.meta[1];
        if child != NONE {
            let parents = &mut group_parents[child as usize];
            if !parents.contains(&owner) {
                parents.push(owner);
            }
        }
    }

    let is_root: Vec<bool> = (0..num_groups)
        .map(|g| group_parents[g].is_empty())
        .collect();
    let pinned: Vec<bool> = (0..num_groups)
        .map(|g| {
            is_root[g] || (num_groups > 6 && group_parents[g].iter().all(|&p| is_root[p as usize]))
        })
        .collect();
    if pinned.iter().all(|&p| p)
        || streams.vertices.len() + streams.indices.len() < MIN_STREAMABLE_BYTES
    {
        return Ok((mark_all_groups_resident(streams), None));
    }

    let vertex_words = if weighted_vertices { 16usize } else { 8usize };

    // Estimate per-group payload words so we can pack streamable groups cleanly into <= MAX_UNITS_PER_ASSET units.
    let mut group_words = vec![0usize; num_groups];
    for (g_idx, group) in base_groups.iter().enumerate() {
        if pinned[g_idx] {
            continue;
        }
        let start = group.first_cluster as usize;
        let end = start + group.cluster_count as usize;
        for c in &all_clusters[start..end] {
            group_words[g_idx] += cluster_payload_words(c, all_clusters, old_verts, vertex_words);
        }
    }
    let total_stream_words: usize = group_words.iter().sum();
    if total_stream_words * 4 < MIN_STREAMABLE_BYTES {
        return Ok((mark_all_groups_resident(streams), None));
    }

    // Order streamable groups coarse-to-fine by `(depth desc, group index desc)` so sibling coarse levels page in first.
    let mut streamable_groups: Vec<usize> = (0..num_groups).filter(|&g| !pinned[g]).collect();
    streamable_groups.sort_by(|&a, &b| {
        let da = base_groups[a].level & 0xff;
        let db = base_groups[b].level & 0xff;
        db.cmp(&da).then_with(|| b.cmp(&a))
    });

    let target_unit_words = PAGE_WORDS
        .max(total_stream_words.div_ceil(MAX_UNITS_PER_ASSET))
        .next_multiple_of(PAGE_WORDS / 2);

    let mut unit_groups: Vec<Vec<usize>> = Vec::new();
    let mut current_unit = Vec::new();
    let mut current_words = 0usize;
    let mut current_depth = None;
    for g in streamable_groups {
        let depth = base_groups[g].level & 0xff;
        let w = group_words[g];
        let depth_changed = current_depth.is_some_and(|d| d != depth);
        if !current_unit.is_empty()
            && unit_groups.len() + 1 < MAX_UNITS_PER_ASSET
            && (current_words + w > target_unit_words
                || (depth_changed && current_words >= PAGE_WORDS / 2))
        {
            unit_groups.push(std::mem::take(&mut current_unit));
            current_words = 0;
        }
        current_depth = Some(depth);
        current_unit.push(g);
        current_words += w;
    }
    if !current_unit.is_empty() {
        unit_groups.push(current_unit);
    }

    let mut group_local_unit: Vec<Option<u32>> = vec![None; num_groups];
    for (lu, gs) in unit_groups.iter().enumerate() {
        for &g in gs {
            group_local_unit[g] = Some(lu as u32);
        }
    }

    let mut new_clusters = all_clusters.to_vec();

    // 1. Repack pinned root groups into compact resident `root_verts` + `root_indices` (`page_slot = 0`).
    let mut root_verts: Vec<u32> = Vec::new();
    let mut root_indices: Vec<u32> = Vec::new();
    let mut root_vert_remap: BTreeMap<u32, u32> = BTreeMap::new();
    for (g_idx, group) in base_groups.iter().enumerate() {
        if !pinned[g_idx] {
            continue;
        }
        let start = group.first_cluster as usize;
        let end = start + group.cluster_count as usize;
        for cid in start..end {
            let c = all_clusters[cid];
            if (c.meta[3] & 1) != 0 {
                let b_len = voxel_brick_words(old_verts, c.span[0] as usize);
                let new_stream = u32::try_from(root_verts.len())?;
                root_verts.extend_from_slice(&old_verts[c.span[0] as usize..][..b_len]);
                new_clusters[cid].span[0] = new_stream;
                new_clusters[cid].meta[2] = c.meta[2] & 0xff;
                let hp_start = c.span[2] as usize;
                let hp_end = hp_start + c.span[1] as usize;
                for hpid in hp_start..hp_end {
                    let hp = all_clusters[hpid];
                    let face_words = (hp.span[3] / 2) as usize;
                    let new_f_start = u32::try_from(root_indices.len())?;
                    root_indices
                        .extend_from_slice(&old_indices[hp.span[2] as usize..][..face_words]);
                    new_clusters[hpid].span[0] = new_stream;
                    new_clusters[hpid].span[2] = new_f_start;
                    new_clusters[hpid].meta[2] = hp.meta[2] & 0xff;
                }
            } else {
                let nv = c.span[1] as usize;
                let nt = c.span[3] as usize;
                let new_idx_start = u32::try_from(root_indices.len())?;
                for &old_v in &old_indices[c.span[0] as usize..][..nv] {
                    let mapped = *root_vert_remap.entry(old_v).or_insert_with(|| {
                        let next_v = (root_verts.len() / vertex_words) as u32;
                        let src = old_v as usize * vertex_words;
                        root_verts.extend_from_slice(&old_verts[src..src + vertex_words]);
                        next_v
                    });
                    root_indices.push(mapped);
                }
                let new_tri_start = u32::try_from(root_indices.len())?;
                root_indices.extend_from_slice(&old_indices[c.span[2] as usize..][..nt]);
                new_clusters[cid].span = [new_idx_start, nv as u32, new_tri_start, nt as u32];
                new_clusters[cid].meta[2] = c.meta[2] & 0xff;
            }
        }
    }
    if root_verts.is_empty() {
        root_verts.resize(vertex_words, 0);
    }
    if root_indices.is_empty() {
        root_indices.resize(4, 0);
    }

    // 2. Pack each streamable unit into self-contained 64 KiB physical pages (`page_slot >= 1`).
    let mut package_parts: Vec<Vec<Vec<u8>>> = Vec::with_capacity(unit_groups.len());
    let mut unit_page_counts: Vec<u32> = Vec::with_capacity(unit_groups.len());
    let mut asset_page_cursor = 0u32;
    let shared_root_stub = vec![0u8; 16];

    for gs in &unit_groups {
        let mut unit_words: Vec<u32> = Vec::new();
        for &g_idx in gs {
            let group = base_groups[g_idx];
            let start = group.first_cluster as usize;
            let end = start + group.cluster_count as usize;
            for cid in start..end {
                let c = all_clusters[cid];
                let is_voxel = (c.meta[3] & 1) != 0;
                let align = if is_voxel { 4usize } else { vertex_words };
                let needed = cluster_payload_words(&c, all_clusters, old_verts, vertex_words);
                ensure!(
                    needed <= PAGE_WORDS,
                    "single cluster payload ({needed} words) exceeds 64 KiB physical page"
                );
                // Align within the current 64 KiB page; if the cluster would straddle a page boundary,
                // pad cleanly to the start of the next 64 KiB page.
                let cur_page = unit_words.len() / PAGE_WORDS;
                let in_page = unit_words.len() % PAGE_WORDS;
                let aligned_in_page = in_page.next_multiple_of(align);
                if aligned_in_page + needed > PAGE_WORDS {
                    unit_words.resize((cur_page + 1) * PAGE_WORDS, 0);
                } else {
                    unit_words.resize(cur_page * PAGE_WORDS + aligned_in_page, 0);
                }

                let local_page = (unit_words.len() / PAGE_WORDS) as u32;
                let word_in_page = unit_words.len() % PAGE_WORDS;
                let page_slot = 1 + asset_page_cursor + local_page;
                ensure!(page_slot < (1 << 24), "asset virtual page count overflow");

                if is_voxel {
                    let b_len = voxel_brick_words(old_verts, c.span[0] as usize);
                    unit_words.extend_from_slice(&old_verts[c.span[0] as usize..][..b_len]);
                    new_clusters[cid].span[0] = word_in_page as u32;
                    new_clusters[cid].meta[2] = (c.meta[2] & 0xff) | (page_slot << 8);

                    let hp_start = c.span[2] as usize;
                    let hp_end = hp_start + c.span[1] as usize;
                    for hpid in hp_start..hp_end {
                        let hp = all_clusters[hpid];
                        let f_word_in_page = (unit_words.len() % PAGE_WORDS) as u32;
                        let face_words = (hp.span[3] / 2) as usize;
                        unit_words
                            .extend_from_slice(&old_indices[hp.span[2] as usize..][..face_words]);
                        new_clusters[hpid].span[0] = word_in_page as u32;
                        new_clusters[hpid].span[2] = f_word_in_page;
                        new_clusters[hpid].meta[2] = (hp.meta[2] & 0xff) | (page_slot << 8);
                    }
                } else {
                    let nv = c.span[1] as usize;
                    let nt = c.span[3] as usize;
                    for &old_v in &old_indices[c.span[0] as usize..][..nv] {
                        let src = old_v as usize * vertex_words;
                        unit_words.extend_from_slice(&old_verts[src..src + vertex_words]);
                    }
                    let tri_word_in_page = (unit_words.len() % PAGE_WORDS) as u32;
                    unit_words.extend_from_slice(&old_indices[c.span[2] as usize..][..nt]);
                    new_clusters[cid].span = [
                        (word_in_page / vertex_words) as u32,
                        nv as u32,
                        tri_word_in_page,
                        nt as u32,
                    ];
                    new_clusters[cid].meta[2] = (c.meta[2] & 0xff) | (page_slot << 8);
                }
            }
        }
        // Ensure out-of-line disk storage (`> 256` bytes in `Package::cook`).
        if unit_words.len() < 72 {
            unit_words.resize(72, 0);
        }
        let pages_for_unit = u32::try_from((unit_words.len() * 4).div_ceil(PAGE_BYTES))?;
        unit_page_counts.push(pages_for_unit);
        asset_page_cursor = asset_page_cursor
            .checked_add(pages_for_unit)
            .context("virtual page cursor overflow")?;
        package_parts.push(vec![
            shared_root_stub.clone(),
            bytemuck::cast_slice(&unit_words).to_vec(),
        ]);
    }

    if pages_path.exists() {
        let _ = std::fs::remove_file(pages_path);
    }
    let idx_path = pages_path.with_extension("index");
    if idx_path.exists() {
        let _ = std::fs::remove_file(&idx_path);
    }
    let cooked_pkg = Arc::new(Package::cook(pages_path, package_parts)?);

    let mut base_groups_marked = base_groups.to_vec();
    for (g, group) in base_groups_marked.iter_mut().enumerate() {
        group.level = (group.level & 0xff) | if pinned[g] { GROUP_RESIDENT } else { 0 };
    }
    let new_streams = Streams {
        tree: streams.tree.clone(),
        groups: bytemuck::cast_slice(&base_groups_marked).into(),
        clusters: bytemuck::cast_slice(&new_clusters).into(),
        vertices: bytemuck::cast_slice(&root_verts).into(),
        indices: bytemuck::cast_slice(&root_indices).into(),
        level_widths: streams.level_widths.clone(),
        shadow_elements: streams.shadow_elements,
        count: streams.count,
        voxel_count: streams.voxel_count,
        brick_draws: streams.brick_draws,
        shadow_count: streams.shadow_count,
    };
    let meta = PagingMeta {
        unit_page_counts,
        group_local_unit,
        group_parents,
    };
    let paging = Arc::new(VirtualPaging {
        path: pages_path.into(),
        package: cooked_pkg,
        total_pages: asset_page_cursor,
        base_groups: group_work(&base_groups_marked, &new_clusters)?,
        meta: meta.clone(),
        group_variants: Mutex::default(),
    });
    Ok((new_streams, Some((paging, meta))))
}

fn mark_all_groups_resident(streams: &Streams) -> Streams {
    let groups: &[Group] = bytemuck::cast_slice(&streams.groups);
    let patched: Vec<Group> = groups
        .iter()
        .copied()
        .map(|mut g| {
            g.level = (g.level & 0xff) | GROUP_RESIDENT;
            g
        })
        .collect();
    Streams {
        tree: streams.tree.clone(),
        groups: bytemuck::cast_slice(&patched).into(),
        clusters: streams.clusters.clone(),
        vertices: streams.vertices.clone(),
        indices: streams.indices.clone(),
        level_widths: streams.level_widths.clone(),
        shadow_elements: streams.shadow_elements,
        count: streams.count,
        voxel_count: streams.voxel_count,
        brick_draws: streams.brick_draws,
        shadow_count: streams.shadow_count,
    }
}

fn voxel_brick_words(verts: &[u32], stream: usize) -> usize {
    let num_bricks = verts[stream] as usize;
    let mut total_cells = 0usize;
    for b in 0..num_bricks {
        let base = stream + 1 + 8 * b;
        let lo = verts[base + 4] as u64;
        let hi = verts[base + 5] as u64;
        total_cells += (lo | (hi << 32)).count_ones() as usize;
    }
    1 + 8 * num_bricks + 6 * total_cells
}

fn cluster_payload_words(
    c: &Cluster,
    all_clusters: &[Cluster],
    old_verts: &[u32],
    vertex_words: usize,
) -> usize {
    if (c.meta[3] & 1) != 0 {
        let b_len = voxel_brick_words(old_verts, c.span[0] as usize);
        let hp_start = c.span[2] as usize;
        let hp_end = hp_start + c.span[1] as usize;
        let f_len: usize = all_clusters[hp_start..hp_end]
            .iter()
            .map(|hp| (hp.span[3] / 2) as usize)
            .sum();
        b_len + f_len
    } else {
        c.span[1] as usize * vertex_words + c.span[3] as usize
    }
}
