use super::*;

pub(super) const MACHINE: &str = "animation.clip_state_machine";

pub(super) fn restore(w: &mut World) -> Result<()> {
    w.hydrate_components::<Machine>(MACHINE)
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ClipState {
    pub clip: Id,
    pub speed: f32,
    pub looping: bool,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Transition {
    pub from: String,
    pub on: String,
    pub to: String,
    pub fade_seconds: f32,
    #[serde(default)]
    pub sync_markers: bool,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Machine {
    pub initial: String,
    pub states: BTreeMap<String, ClipState>,
    pub transitions: Vec<Transition>,
}

pub fn attach_machine(w: &mut World, id: Id, machine: Machine) -> Result<()> {
    let b = w
        .typed_component::<Binding>(id, BINDING)?
        .context("missing animation binding")?;
    let first = machine
        .states
        .get(&machine.initial)
        .context("animation machine requires an initial state")?;
    for (name, s) in &machine.states {
        ensure!(
            !name.is_empty() && b.clips.contains(&s.clip) && s.speed.is_finite() && s.speed >= 0.,
            "invalid animation state '{name}'"
        );
    }
    let mut edges = BTreeSet::new();
    for t in &machine.transitions {
        ensure!(
            machine.states.contains_key(&t.from)
                && machine.states.contains_key(&t.to)
                && !t.on.is_empty()
                && t.fade_seconds.is_finite()
                && t.fade_seconds >= 0.
                && edges.insert((&t.from, &t.on)),
            "invalid or ambiguous animation transition '{}' from '{}'",
            t.on,
            t.from
        );
    }
    switch(w, id, first.clip, 0.)?;
    enter(w, id, &machine.initial, first)?;
    w.set_typed_component(id, MACHINE, machine);
    Ok(())
}

fn enter(w: &mut World, id: Id, name: &str, next: &ClipState) -> Result<()> {
    let mut s = state(w, id)?;
    s.state = Some(name.to_owned());
    s.speed = next.speed;
    s.looping = next.looping;
    w.set_typed_component(id, PLAYER, s);
    Ok(())
}

/// An unmatched signal is harmless and returns false. A successful transition may interrupt an active fade.
pub fn trigger(w: &mut World, id: Id, signal: &str) -> Result<bool> {
    let machine = w
        .typed_component::<Machine>(id, MACHINE)?
        .context("missing animation state machine")?;
    let s = state(w, id)?;
    let Some(t) = machine
        .transitions
        .iter()
        .find(|t| s.state.as_ref() == Some(&t.from) && t.on == signal)
        .cloned()
    else {
        return Ok(false);
    };
    let next = machine
        .states
        .get(&t.to)
        .context("missing target animation state")?
        .clone();
    if t.sync_markers {
        switch_synced(w, id, next.clip, t.fade_seconds)?;
    } else {
        switch(w, id, next.clip, t.fade_seconds)?;
    }
    enter(w, id, &t.to, &next)?;
    Ok(true)
}
