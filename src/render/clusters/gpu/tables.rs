//! Expand stable scene slots on the GPU into the ABI shared with ordinary visibility draws.
use super::*;
use crate::render::SurfacePrefix;
pub(super) enum ClusterHistory {
    Indexed,
    Remapped(crate::rdg::rows::Rows),
    Promoted,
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
                let prior_row =
                    if let Some((old_index, old)) = frame.previous_instance(&s.scene, now) {
                        let mut row: [u32; 20] = bytemuck::pod_read_unaligned(
                            prior.models.record(prior.routes.model_slots[&old.id]),
                        );
                        row[19] = crate::render::motion::token(old_index)?;
                        row
                    } else if frame.previous_proxy_for_instance(&s.scene, now).is_some() {
                        // A promoted placement obtains its prior pose from the sector rather
                        // than the persistent model table. Use the existing per-object path.
                        return Ok(Self::Promoted);
                    } else {
                        [0; 20]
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
    t: &mut Targets,
    s: &Snapshot,
    assets: &[[u32; 8]],
    count: u32,
    extra_instances: u32,
    wind: Option<Resource>,
    history: &ClusterHistory,
) -> Result<(Resource, Option<Resource>)> {
    let routes = &s.scene.routes;
    let layout = g.resident_input("Cluster slot bindings", routes.bindings.clone());
    let (current, mat) = t.scene_tables(g, s)?;
    let temporal = s.temporal.as_ref();
    let previous = temporal.and_then(|f| f.previous_scene.as_ref());
    let prior = match history {
        ClusterHistory::Remapped(rows) => Some(rows),
        _ => previous.map(|p| &p.models),
    };
    let old = if let Some(prior) = prior {
        g.table("Prior instance slots", prior)
    } else {
        g.input("Empty previous slot", vec![0; 80])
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
    let palette = wind.map(|r| t.motion_address(r)).transpose()?.unwrap_or(0);
    let push = [
        count,
        u32::from(temporal.is_some()),
        if matches!(history, ClusterHistory::Remapped(_)) {
            2
        } else {
            u32::from(previous.is_some())
        },
        u32::from(wind.is_some()),
        palette,
    ];
    g.pass_in(
        PassPhase::Raster,
        "Resolve resident cluster slots",
        Op::Compute {
            program: compute(
                spirv!("cluster_tables.comp"),
                &[
                    (layout, R),
                    (current, R),
                    (old, R),
                    (mat, R),
                    (metadata, R),
                    (cull, W),
                    (shading, W),
                    (motion, W),
                    (old_plants, W),
                ],
                bytemuck::bytes_of(&push).to_vec(),
            ),
            groups: [
                count.div_ceil(64).min(32768),
                count.div_ceil(64).div_ceil(32768),
                1,
            ],
        },
    );
    t.prefix = Some(SurfacePrefix {
        count,
        shade: shading,
        motion: temporal.map(|_| motion),
    });
    Ok((cull, wind.map(|_| old_plants)))
}
