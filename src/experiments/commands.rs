//! Scene-specific diagnostics registered by the experiment package.
use super::{cartoon, composition, effects, gaussian, motion, restir, texture, vegetation};
use crate::engine::Engine;
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

enum Handler {
    Query(fn(&mut Engine, &str) -> Result<String>),
    Action(fn(&mut Engine, &str) -> Result<()>),
}

struct Command {
    usage: &'static str,
    handler: Handler,
}

const COMMANDS: &[Command] = &[
    Command {
        usage: "vegetation auto/triangles/voxels/raster/pixels/cache/shadows/wind/time/view/camera",
        handler: Handler::Query(vegetation::command),
    },
    Command {
        usage: "hair status/wind/stiffness/head/view/reset",
        handler: Handler::Query(hair),
    },
    Command {
        usage: "motion SPEED TURN [STRAFE]",
        handler: Handler::Action(motion_goal),
    },
    Command {
        usage: "motionroot controller/clip",
        handler: Handler::Action(motion_root),
    },
    Command {
        usage: "motionsearch kd/scan",
        handler: Handler::Action(motion_search),
    },
    Command {
        usage: "motionbudget N/off",
        handler: Handler::Query(motion_budget),
    },
    Command {
        usage: "contact status/physics/auto/manual/target/hand/grip/limbs/feet/view/action/graph/param/inject · contact mode free/contact · contact gravity G · contact impulse J · contact spin DEG/S",
        handler: Handler::Query(motion::silver::contact::command),
    },
    Command {
        usage: "toon outline/width/light/threshold/sdf/view",
        handler: Handler::Query(cartoon::command),
    },
    Command {
        usage: "texture neural/original/stats",
        handler: Handler::Query(texture::command),
    },
    Command {
        usage: "gaussian load/tile/bvh/compact-tile/compact-bvh/scan/original/stats",
        handler: Handler::Query(gaussian::command),
    },
    Command {
        usage: "restir gi/uniform/ris/reuse/reference/rays/denoise/source/lights/candidates/samples/ev/camera/history-stats",
        handler: Handler::Query(restir::command),
    },
    Command {
        usage: "effect restart/time SECONDS",
        handler: Handler::Query(effects::command),
    },
    Command {
        usage: "feature forest/water/actor/ibl/restir on/off",
        handler: Handler::Query(composition::command),
    },
];

pub(crate) fn help() -> impl Iterator<Item = &'static str> {
    COMMANDS.iter().map(|cmd| cmd.usage)
}

pub(crate) fn execute(engine: &mut Engine, verb: &str, args: &str) -> Result<Option<String>> {
    let command = COMMANDS
        .iter()
        .find(|cmd| cmd.usage.split_whitespace().next() == Some(verb))
        .with_context(|| format!("Unknown command '{verb}'. Type help."))?;
    match command.handler {
        Handler::Query(f) => f(engine, args).map(Some),
        Handler::Action(f) => {
            f(engine, args)?;
            Ok(None)
        }
    }
}

fn hair(engine: &mut Engine, arg: &str) -> Result<String> {
    let mut reply = super::hair::command(Arc::make_mut(&mut engine.world), arg)?;
    if matches!(arg, "" | "status")
        && let Some(ppm) = engine.last_counter(super::hair::STRETCH)
    {
        reply.push_str(&format!(
            " · last rendered peak stretch {:.2}%",
            ppm as f64 / 10_000.
        ));
    }
    Ok(reply)
}

fn motion_budget(engine: &mut Engine, arg: &str) -> Result<String> {
    if !arg.is_empty() {
        let limit = if arg == "off" {
            None
        } else {
            Some(
                arg.parse()
                    .context("motionbudget requires a positive actor count or off")?,
            )
        };
        engine
            .extraction
            .set_visual_pose_budget(limit, motion::silver::cosmetic_pose);
    }
    Ok(format!(
        "Visual pose budget {:?}; {} cosmetic actors held at the last snapshot",
        engine.extraction.visual_pose_budget(),
        engine.extraction.held_visual_actors()
    ))
}

fn motion_root(engine: &mut Engine, arg: &str) -> Result<()> {
    let target = engine.movement.target(&engine.world);
    motion::silver::set_root_source(Arc::make_mut(&mut engine.world), target, arg)
}

fn motion_search(engine: &mut Engine, arg: &str) -> Result<()> {
    motion::silver::set_search(Arc::make_mut(&mut engine.world), arg)
}

fn motion_goal(engine: &mut Engine, arg: &str) -> Result<()> {
    let values: Vec<f32> = arg
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    ensure!(
        (2..=3).contains(&values.len()),
        "motion SPEED TURN [STRAFE]"
    );
    motion::silver::set_goal(
        Arc::make_mut(&mut engine.world),
        values[0],
        values[1],
        values.get(2).copied().unwrap_or(0.),
    )
}
