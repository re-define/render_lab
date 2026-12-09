//! Scene-specific diagnostics registered by the experiment package.
use super::{cartoon, citadel, composition, effects, motion, motion_gym, vegetation};
use crate::{
    console::{CommandExtension, CommandOutcome},
    engine::Engine,
};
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

const HELP: &[&str] = &[
    "vegetation auto/triangles/voxels/raster/pixels/cache/shadows/wind/time/view/camera",
    "motion SPEED TURN [STRAFE]",
    "motionroot controller/clip",
    "motionsearch kd/scan",
    "motionbudget N/off",
    "contact status/physics/auto/manual/target/hand/grip/limbs/feet/view/action/graph/param/inject · contact mode free/contact · contact gravity G · contact impulse J · contact spin DEG/S",
    "toon outline/width/light/threshold/sdf/view",
    "effect restart/time SECONDS",
    "feature forest/water/actor/ibl/restir on/off",
    "citadel time [0..24] · citadel day-cycle [on|off|speed SECONDS]",
    "gym status|debug [on|off]|jump|vault|tp center|vault|mantle|lowg|slope|crowd N|reset",
];

const COMMANDS: &[Command] = &[
    Command {
        usage: HELP[0],
        handler: Handler::Query(vegetation::command),
    },
    Command {
        usage: HELP[1],
        handler: Handler::Action(motion_goal),
    },
    Command {
        usage: HELP[2],
        handler: Handler::Action(motion_root),
    },
    Command {
        usage: HELP[3],
        handler: Handler::Action(motion_search),
    },
    Command {
        usage: HELP[4],
        handler: Handler::Query(motion_budget),
    },
    Command {
        usage: HELP[5],
        handler: Handler::Query(motion::silver::contact::command),
    },
    Command {
        usage: HELP[6],
        handler: Handler::Query(cartoon::command),
    },
    Command {
        usage: HELP[7],
        handler: Handler::Query(effects::command),
    },
    Command {
        usage: HELP[8],
        handler: Handler::Query(composition::command),
    },
    Command {
        usage: HELP[9],
        handler: Handler::Query(citadel::day_night::command),
    },
    Command {
        usage: HELP[10],
        handler: Handler::Query(motion_gym::command),
    },
];

pub(super) struct ExperimentCommands;

impl CommandExtension for ExperimentCommands {
    fn help(&self) -> &'static [&'static str] {
        HELP
    }

    fn execute(&self, engine: &mut Engine, verb: &str, args: &str) -> Result<CommandOutcome> {
        let Some(command) = COMMANDS
            .iter()
            .find(|cmd| cmd.usage.split_whitespace().next() == Some(verb))
        else {
            return Ok(CommandOutcome::Unhandled);
        };
        match command.handler {
            Handler::Query(f) => f(engine, args).map(CommandOutcome::Handled),
            Handler::Action(f) => {
                f(engine, args)?;
                Ok(CommandOutcome::Handled(String::new()))
            }
        }
    }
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
