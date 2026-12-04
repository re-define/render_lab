//! Expand stable scene slots on the GPU into the ABI shared with ordinary visibility draws.
use super::*;
use crate::render::SurfacePrefix;
pub(super) enum ClusterHistory {
    Indexed,
    Remapped(crate::rdg::rows::Rows),
}
impl ClusterHistory {
    pub(super) fn for_view(s: &Snapshot) -> Result<Self> {
        let Some((frame, prior)) = s
            .temporal
            .as_ref()
            .and_then(|f| Some((f, f.previous_scene.as_ref()?)))
        else {
            return Ok(Self::Indexed);
        };
        if Arc::ptr_eq(&s.scene.meshes, &prior.meshes)
            && (s.scene.instances.same_layout(&prior.instances)
                || Arc::ptr_eq(&s.scene.routes.bindings, &prior.routes.bindings))
        {
            return Ok(Self::Indexed);
        }
        // The new compact draw indices can differ from both snapshots' stable model slots.
        // Copy old rows in current dispatch order, preserving the previous identity token.
        let mut rows = Vec::new();
        for slots in s.scene.routes.groups.values() {
            for &index in slots {
                let now = &s.scene.instances[index];
                let prior_row = if let Some((old_index, old)) =
                    frame.previous_instance(&s.scene, now)
                {
                    let mut row: [u32; 24] = bytemuck::pod_read_unaligned(
                        prior.models.record(prior.routes.model_slots[&old.id]),
                    );
                    row[19] = crate::render::motion::token(old_index)?;
                    row
                } else if let Some((slot, model)) = frame.previous_proxy_for_instance(&s.scene, now)
                {
                    let mut row = regions::model_record(model);
                    row[19] = crate::render::motion::token(slot)?;
                    row
                } else {
                    [0; 24]
                };
                rows.push(prior_row);
            }
        }
        Ok(Self::Remapped(crate::rdg::rows::Rows::new(&rows)))
    }
}
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare(
    g: &mut FrameGraph,
    t: &mut DrawContext,
    s: &Snapshot,
    assets: &[[u32; 8]],
    count: u32,
    extra_instances: u32,
    wind: Option<Resource>,
    history: &ClusterHistory,
    regional: &regions::Draws,
    sources: &RegionTables,
) -> Result<(Resource, Option<Resource>)> {
    let routes = &s.scene.routes;
    let layout = g.resident_input("Cluster slot bindings", routes.bindings.clone());
    let (current, mat) = t.materials.scene_tables(g, s)?;
    let temporal = s.temporal.as_ref();
    let previous = temporal.and_then(|f| f.previous_scene.as_ref());
    let prior = match history {
        ClusterHistory::Remapped(rows) => Some(rows),
        _ => previous.map(|p| &p.models),
    };
    let old = if let Some(prior) = prior {
        g.table("Prior instance slots", prior)
    } else {
        g.input("Empty previous slot", vec![0; 96])
    };
    let metadata = g.input(
        "Cluster asset surface bindings",
        bytemuck::cast_slice(assets).to_vec(),
    );
    let mut buffer = |name: &str, n: usize| g.local_buffer(name, n.max(16));
    let total = s.scene.instances.len() + extra_instances as usize;
    let total_cluster = count as usize + extra_instances as usize;
    let cull = buffer(
        "Cluster instances",
        total_cluster * size_of::<SurfaceInstance>(),
    );
    let shading = buffer(
        "Cluster and ordinary surfaces",
        total * size_of::<crate::render::ShadeItem>(),
    );
    let motion = buffer(
        "Cluster and ordinary motion",
        if temporal.is_some() { total * 80 } else { 16 },
    );
    let old_plants = buffer(
        "Previous plant transforms",
        if wind.is_some() {
            total_cluster * 80
        } else {
            16
        },
    );
    // Visibility writes only the current logical rows. Let the frame slot keep its backing
    // allocation as streaming adds and removes placements.
    g.retain_buffer_capacity(cull);
    g.retain_buffer_capacity(shading);
    let palette = wind
        .map(|r| t.records.motion_address(r))
        .transpose()?
        .unwrap_or(0);
    let valid = if matches!(history, ClusterHistory::Remapped(_)) {
        2
    } else {
        u32::from(previous.is_some())
    };
    let emit = |g: &mut FrameGraph,
                name: &str,
                shader: &'static [u8],
                inputs: [Resource; 3],
                access: Access,
                n: u32,
                groups: u32| {
        let [layout, models, prior] = inputs;
        let push = [
            n,
            u32::from(temporal.is_some()),
            valid,
            u32::from(wind.is_some()),
            palette,
            s.camera.eye().x.to_bits(),
            s.camera.eye().z.to_bits(),
            s.region_visual_radius.unwrap_or(0.).to_bits(),
            s.hlod_handoff().to_bits(),
            crate::scene::regions::cell_pattern(s.region_origin),
        ];
        g.pass_in(
            PassPhase::Raster,
            name,
            Op::Compute {
                program: compute(
                    shader,
                    &[
                        (layout, R),
                        (models, R),
                        (prior, R),
                        (mat, R),
                        (metadata, R),
                        (cull, access),
                        (shading, access),
                        (motion, access),
                        (old_plants, access),
                    ],
                    bytemuck::bytes_of(&push).to_vec(),
                ),
                groups: [groups.min(32768), groups.div_ceil(32768), 1],
            },
        );
    };
    if count > 0 {
        emit(
            g,
            "Resolve resident cluster slots",
            spirv!("cluster_tables.comp"),
            [layout, current, old],
            W,
            count,
            count.div_ceil(64),
        );
    }
    if extra_instances > 0 {
        let inputs = regional.inputs(g, sources);
        let blocks = regional.groups_count();
        emit(
            g,
            "Resolve resident regional slots",
            spirv!("regional_cluster_tables.comp"),
            inputs,
            if count > 0 { RW } else { W },
            blocks,
            blocks,
        );
    }
    t.records.prefix = Some(SurfacePrefix {
        count: count
            .checked_add(extra_instances)
            .context("surface count overflow")?,
        shade: shading,
        motion: temporal.map(|_| motion),
    });
    Ok((cull, wind.map(|_| old_plants)))
}
