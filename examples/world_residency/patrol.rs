//! Per-actor motion, contact and extraction measurements for a recorded forest route.
use anyhow::{Result, ensure};
use glam::Vec3;
use render_lab::{
    experiments::motion::silver::{self, contact::patrol},
    rhi::FrameProfile,
    scene::{Id, World, regions::Counts},
};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

struct ActorTravel {
    id: Id,
    last_position: Vec3,
    distance: f32,
}

pub(super) struct PatrolReport {
    csv: BufWriter<File>,
    actors: Vec<ActorTravel>,
    planted: bool,
    max_error: f32,
}

impl PatrolReport {
    pub(super) fn create(output: &Path, world: &World, expected: usize) -> Result<Self> {
        let ids = world.entities.component_owners(silver::PLAYER);
        ensure!(ids.len() == expected, "missing NPCs");
        let actors = ids
            .iter()
            .map(|&id| ActorTravel {
                id,
                last_position: world.entities[&id].local.w_axis.truncate(),
                distance: 0.,
            })
            .collect();
        let mut csv = BufWriter::new(File::create(output.join("patrol.csv"))?);
        writeln!(
            csv,
            "frame,npcs,paired,observed,grounded,planted,on_plank,max_root_error_m,distance_m,skin_bytes,missing_visual,pending,world_ms,extract_ms,gpu_ms,locked_feet,authored_sq_m,solved_sq_m,full_rebuild,visited,updated_instances,updated_palettes,pose_blocks,palette_joints"
        )?;
        Ok(Self {
            csv,
            actors,
            planted: false,
            max_error: 0.,
        })
    }

    pub(super) fn observe(
        &mut self,
        world: &World,
        frame: Option<usize>,
        residency: Counts,
        profile: &FrameProfile,
    ) -> Result<()> {
        let counts = patrol::sample(world)?;
        let npcs = self.actors.len();
        ensure!(counts.actors == npcs, "missing NPCs");
        let mut total_distance = 0.;
        for actor in &mut self.actors {
            let position = world.entities[&actor.id].local.w_axis.truncate();
            if frame.is_some() {
                actor.distance += position.distance(actor.last_position);
                total_distance += actor.distance;
            }
            actor.last_position = position;
        }
        let Some(frame) = frame else { return Ok(()) };
        self.max_error = self.max_error.max(counts.max_root_error);
        self.planted |= counts.planted > 0;
        ensure!(
            counts.paired == npcs && counts.observed == npcs,
            "NPC motion and physics are out of step at recorded frame {frame}"
        );
        writeln!(
            self.csv,
            "{},{},{},{},{},{},{},{:.6},{:.4},{},{},{},{:.5},{:.5},{:.5},{},{:.9},{:.9},{},{},{},{},{},{}",
            frame,
            npcs,
            counts.paired,
            counts.observed,
            counts.grounded,
            counts.planted,
            counts.on_plank,
            counts.max_root_error,
            total_distance,
            profile.skin_pose_upload_bytes,
            residency.missing_visual,
            residency.pending,
            profile.main_ms,
            profile.extract_ms,
            profile.gpu_span_ms.unwrap_or_default(),
            counts.residual.samples,
            counts.residual.authored_sq,
            counts.residual.solved_sq,
            u8::from(profile.extraction_full_rebuild),
            profile.extracted_entities,
            profile.updated_instances,
            profile.updated_palettes,
            profile.pose_blocks_read,
            profile.palette_joints_examined
        )?;
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<()> {
        self.csv.flush()?;
        let npcs = self.actors.len();
        let max_error = self.max_error;
        if npcs > 0 {
            let min = self
                .actors
                .iter()
                .map(|a| a.distance)
                .fold(f32::INFINITY, f32::min);
            println!(
                "{npcs} NPCs: shortest path {min:.3} m, worst resolved root error {max_error:.6} m"
            );
            ensure!(
                self.planted && min > 0.01 && max_error < 0.002,
                "missing coupled patrol movement / pose"
            );
        }
        Ok(())
    }
}
