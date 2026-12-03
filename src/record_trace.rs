//! Optional telemetry for the exact primary frames sent to the offline video encoder.
use anyhow::Result;
use render_lab::{engine::Engine, movement::character::CHARACTER_BODY, rhi::Frame};
use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};

pub struct Trace {
    file: tempfile::NamedTempFile,
    path: PathBuf,
}
impl Trace {
    pub fn new(path: &Path) -> Result<Self> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        Ok(Self {
            file: tempfile::NamedTempFile::new_in(parent)?,
            path: path.to_owned(),
        })
    }
    pub fn frame(
        &mut self,
        engine: &Engine,
        f: &Frame,
        number: u64,
        seconds: f64,
        elapsed: Duration,
    ) -> Result<()> {
        let world = &engine.world;
        let sector_cells = world.regions.as_ref().map(|i| i.sector_cells());
        let layout = world.regions.as_ref().filter(|_| number == 0).map(|i| {
            let (packs, cells, placements) = i.layout_counts();
            serde_json::json!({"packs":packs,"cells":cells,"placements":placements,"sector_cells":i.sector_cells(),
                "visual_radius_m":i.visual_radius,"prefetch_margin_m":i.prefetch_margin})
        });
        let crowd = engine
            .residency
            .as_ref()
            .filter(|_| {
                world.first_raw_component("lab.windward_reach").is_some()
                    || world.first_raw_component("lab.highlands").is_some()
            })
            .map(|r| {
                render_lab::experiments::windward::residents::census(
                    world,
                    r,
                    engine.camera,
                    f.extent,
                )
            });
        let mut actors = Vec::new();
        for &id in world.entities.component_owners(CHARACTER_BODY) {
            let entity = &world.entities[&id];
            let mut transform = entity.local;
            let mut parent = entity.parent;
            while let Some(p) = parent {
                let e = &world.entities[&p];
                transform = e.local * transform;
                parent = e.parent;
            }
            let resolved = world.resolved_motion(id)?;
            let mut actor = serde_json::json!({
                "id":id,"name":entity.name,"position":transform.w_axis.truncate(),
                "owner_cell":world.region_actor_cell(id),
                "support":resolved.as_ref().and_then(|r|r.support),
                "step":resolved.as_ref().map(|r|r.step),"ready":world.region_contact_ready(id)
            });
            let members: Vec<_> = world.placement_members(id).collect();
            if !members.is_empty() {
                actor["owned_members"] = serde_json::to_value(members)?;
            }
            actors.push(actor);
        }
        let p = &f.profile;
        let mut gpu_pass_ms = BTreeMap::new();
        for pass in &f.passes {
            *gpu_pass_ms.entry(pass.name.as_str()).or_insert(0.) += pass.ms;
        }
        let mut bodies = Vec::new();
        for &id in world
            .entities
            .component_owners(render_lab::movement::linear::LINEAR_BODY)
        {
            if let Some(body) = world.linear_body(id)? {
                let e = &world.entities[&id];
                let mut transform = e.local;
                let mut parent = e.parent;
                while let Some(p) = parent {
                    let row = &world.entities[&p];
                    transform = row.local * transform;
                    parent = row.parent;
                }
                bodies.push(serde_json::json!({"id":id,"name":e.name,"parent":e.parent,
                    "position":transform.w_axis.truncate(),"velocity":body.momentum/body.mass,"support":body.support}));
            }
        }
        serde_json::to_writer(
            self.file.as_file_mut(),
            &serde_json::json!({
                "frame":number,"seconds":seconds,"gpu":f.gpu,"extent":f.extent,
                "origin":world.region_origin,"eye":engine.camera.eye(),"target":engine.camera.target,"actors":actors,"bodies":bodies,
                "regions":engine.residency.as_ref().map(|r|r.counts()),"counters":f.counters,
                "sector_cells":sector_cells,"layout":layout,"crowd":crowd,"initial_view":engine.initial_view,
                "gpu_ms":p.gpu_span_ms,"gpu_pass_ms":gpu_pass_ms,"main_ms":p.main_ms,"extract_ms":p.extract_ms,
                "build_ms":p.build_ms,"compile_ms":p.compile_ms,"rhi_prepare_ms":p.rhi_prepare_ms,
                "readback_wall_ms":elapsed.as_secs_f64()*1000.,"submitted":p.submission_id,
                "skipped":p.skipped_render_ticks,"table_upload_bytes":p.scene_table_upload_bytes,"updated_palettes":p.updated_palettes,
                "stream_pool_bytes":f.memory.managed.stream_pool_bytes,
                "stream_staging_bytes":f.memory.managed.stream_staging_bytes,
                "stream_evictions":f.memory.managed.stream_eviction_requests,
                "device_local_peak_bytes":f.memory.managed.peak_device_local_bytes
            }),
        )?;
        self.file.write_all(b"\n")?;
        Ok(())
    }
    pub fn finish(mut self) -> Result<()> {
        self.file.flush()?;
        self.file.persist(self.path)?;
        Ok(())
    }
}
