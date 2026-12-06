//! Scene-bound clip playback. Targets can be ordinary entities or joints of any hierarchy.
use super::TransformTRS;
use crate::{
    engine::{
        Schedule, SimulationData, SimulationSystem, SystemAccess, SystemContext, TransformBindings,
        TransformTargets,
    },
    scene::{Entity, Id, Interpolation, Track, TrackValues, World},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

mod machine;
pub(crate) mod morph;
pub mod ragdoll;
mod sampler;
pub use machine::{ClipState, Machine, Transition, attach_machine, trigger};

pub const PLAYER: &str = "animation.clip_player";
const BINDING: &str = "animation.clip_binding";
const WEIGHTS: &str = "animation.morph_weights";
const SINGULAR_TRS: &str = "animation.singular_trs";

#[derive(Clone, Serialize, Deserialize)]
struct NodePose {
    local: TransformTRS,
    weights: Vec<f32>,
}
type Pose = BTreeMap<Id, NodePose>;

#[derive(Clone, Serialize, Deserialize)]
struct Binding {
    clips: Vec<Id>,
    rest: Pose,
    #[serde(default)]
    markers: BTreeMap<Id, Vec<Marker>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Marker {
    pub name: String,
    pub time: f32,
}

/// Number of crossings since the last update. Long frames do not allocate per revolution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MarkerEvent {
    pub clip: Id,
    pub name: String,
    pub count: u64,
}

#[derive(Clone, Serialize, Deserialize)]
struct Fade {
    from: Pose,
    elapsed: f32,
    duration: f32,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Player {
    pub clip: Id,
    pub time: f64,
    pub looping: bool,
    pub paused: bool,
    pub speed: f32,
    pub events: Vec<MarkerEvent>,
    #[serde(default)]
    pub state: Option<String>,
    fade: Option<Fade>,
    entering: bool,
}

pub(crate) fn remap_entity_references(e: &mut Entity, map: &dyn Fn(Id) -> Id) -> Result<()> {
    fn keys<T>(rows: &mut BTreeMap<Id, T>, map: &dyn Fn(Id) -> Id) {
        *rows = std::mem::take(rows)
            .into_iter()
            .map(|(k, v)| (map(k), v))
            .collect();
    }
    remap_component(e, BINDING, |b: &mut Binding| {
        for clip in &mut b.clips {
            *clip = map(*clip);
        }
        keys(&mut b.rest, map);
        keys(&mut b.markers, map);
    })?;
    remap_component(e, PLAYER, |p: &mut Player| {
        p.clip = map(p.clip);
        for event in &mut p.events {
            event.clip = map(event.clip);
        }
        if let Some(f) = &mut p.fade {
            keys(&mut f.from, map);
        }
    })?;
    remap_component(e, machine::MACHINE, |m: &mut Machine| {
        for state in m.states.values_mut() {
            state.clip = map(state.clip);
        }
    })?;
    morph::remap_references(e, map)?;
    ragdoll::remap_references(e, map)
}
fn remap_component<T: serde::de::DeserializeOwned + Serialize>(
    e: &mut Entity,
    key: &str,
    edit: impl FnOnce(&mut T),
) -> Result<()> {
    if let Some(raw) = e.components.get_mut(key) {
        let mut value = serde_json::from_value(raw.clone())?;
        edit(&mut value);
        *raw = serde_json::to_value(value)?;
    }
    Ok(())
}

pub fn state(w: &World, id: Id) -> Result<Player> {
    Ok(w.typed_component::<Player>(id, PLAYER)?
        .context("missing animation player")?
        .into_owned())
}

pub fn clips(w: &World, player: Id) -> Result<Vec<Id>> {
    Ok(w.typed_component::<Binding>(player, BINDING)?
        .context("missing animation binding")?
        .clips
        .clone())
}

pub(crate) fn command(w: &mut World, arg: &str) -> Result<String> {
    use std::fmt::Write;
    let args: Vec<_> = arg.split_whitespace().collect();
    match args.as_slice() {
        [] | ["list"] => {
            let mut out = String::new();
            for &id in w.entities.component_owners(PLAYER) {
                let s = state(w, id)?;
                writeln!(
                    out,
                    "Player {id}, clip {}, {:.3}s, {}",
                    s.clip,
                    s.time,
                    if s.paused { "paused" } else { "playing" }
                )?;
                for clip in clips(w, id)? {
                    writeln!(out, "  {clip} {}", w.entities[&clip].name)?;
                }
            }
            Ok(if out.is_empty() {
                "No clip players".into()
            } else {
                out.trim_end().to_owned()
            })
        }
        [verb @ ("pause" | "resume"), id] => {
            set_paused(w, id.parse()?, *verb == "pause")?;
            Ok(format!("Player {id} {verb}"))
        }
        ["switch", id, clip, fade] => {
            switch(w, id.parse()?, clip.parse()?, fade.parse()?)?;
            Ok(format!("Player {id} switched to {clip}"))
        }
        ["rate", id, speed, m @ ("loop" | "once")] => {
            set_rate(w, id.parse()?, speed.parse()?, *m == "loop")?;
            Ok(format!("Player {id}, {speed}x {m}"))
        }
        ["signal", id, signal] => Ok(if trigger(w, id.parse()?, signal)? {
            "Transition started"
        } else {
            "No matching transition"
        }
        .into()),
        _ => anyhow::bail!(
            "clip list | pause ID | resume ID | switch ID CLIP FADE_SECONDS | rate ID SPEED loop/once | signal ID EVENT"
        ),
    }
}

fn tracks(w: &World, id: Id) -> Result<&Arc<Vec<Track>>> {
    w.entities
        .get(&id)
        .and_then(|e| e.animation.as_ref())
        .with_context(|| format!("missing animation clip {id}"))
}

fn duration(tracks: &[Track]) -> f32 {
    tracks
        .iter()
        .filter_map(|t| t.times.last().copied())
        .fold(0., f32::max)
}

fn read_pose(w: &World, id: Id) -> Result<NodePose> {
    let local = w
        .entities
        .get(&id)
        .with_context(|| format!("missing animation target {id}"))?
        .local;
    let local = if local.determinant() == 0. {
        let saved = w
            .typed_component::<TransformTRS>(id, SINGULAR_TRS)?
            .with_context(|| format!("singular target {id} requires its authored TRS"))?;
        ensure!(
            saved.to_mat4().abs_diff_eq(local, 1e-5),
            "singular target {id} changed outside the animation player"
        );
        *saved
    } else {
        TransformTRS::from_mat4(local)
    };
    ensure!(
        local.to_mat4().is_finite(),
        "invalid animation target transform {id}"
    );
    Ok(NodePose {
        local,
        weights: w
            .typed_component::<Vec<f32>>(id, WEIGHTS)?
            .map(|v| v.into_owned())
            .unwrap_or_default(),
    })
}

pub(crate) fn store_singular_rest(w: &mut World, id: Id, t: [f32; 3], r: [f32; 4], s: [f32; 3]) {
    if s.contains(&0.) {
        w.set_typed_component(
            id,
            SINGULAR_TRS,
            TransformTRS::new(t.into(), glam::Quat::from_array(r), s.into()),
        );
    }
}

/// Binds clips that address the same instance. The first clip starts at time zero.
pub fn attach(w: &mut World, clips: &[Id]) -> Result<Id> {
    register_scene_hooks();
    let &first = clips
        .first()
        .context("animation player needs at least one clip")?;
    let mut rest = Pose::new();
    let mut seen = BTreeSet::new();
    for &clip in clips {
        ensure!(seen.insert(clip), "duplicate animation clip {clip}");
        let mut channels = BTreeSet::new();
        let tracks = tracks(w, clip)?;
        ensure!(!tracks.is_empty(), "empty animation clip {clip}");
        for track in tracks.iter() {
            sampler::validate(track)?;
            let target = track.target;
            let channel = std::mem::discriminant(&track.values);
            let pose = match rest.entry(target) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => e.insert(read_pose(w, target)?),
            };
            let key = match &track.values {
                TrackValues::Translation(_) => 0,
                TrackValues::Rotation(_) => 1,
                TrackValues::Scale(_) => 2,
                TrackValues::MorphWeights(v) => {
                    let width = v.len()
                        / track.times.len()
                        / if matches!(track.interpolation, Interpolation::CubicSpline) {
                            3
                        } else {
                            1
                        };
                    if pose.weights.is_empty() {
                        pose.weights.resize(width, 0.);
                    }
                    ensure!(
                        pose.weights.len() == width,
                        "morph width mismatch at target {target}"
                    );
                    3
                }
            };
            ensure!(
                channels.insert((target, key)),
                "duplicate {channel:?} channel for target {target} in clip {clip}"
            );
        }
    }
    for &id in w.entities.component_owners(BINDING) {
        let previous = w
            .typed_component::<Binding>(id, BINDING)?
            .context("missing animation binding")?;
        ensure!(
            !previous.rest.keys().any(|key| rest.contains_key(key)),
            "animation player {id} already writes one of these targets"
        );
    }
    let id = w.spawn(Entity {
        name: "Animation player".into(),
        ..Default::default()
    });
    w.set_typed_component(
        id,
        BINDING,
        Binding {
            clips: clips.to_vec(),
            rest,
            markers: Default::default(),
        },
    );
    w.set_typed_component(
        id,
        PLAYER,
        Player {
            clip: first,
            time: 0.,
            looping: true,
            speed: 1.,
            paused: false,
            events: vec![],
            state: None,
            fade: None,
            entering: true,
        },
    );
    Ok(id)
}

pub fn set_paused(w: &mut World, id: Id, paused: bool) -> Result<()> {
    let mut s = state(w, id)?;
    s.paused = paused;
    w.set_typed_component(id, PLAYER, s);
    Ok(())
}

pub fn set_rate(w: &mut World, id: Id, speed: f32, looping: bool) -> Result<()> {
    ensure!(
        speed.is_finite() && speed >= 0.,
        "animation speed must be finite and nonnegative"
    );
    let mut s = state(w, id)?;
    s.speed = speed;
    s.looping = looping;
    w.set_typed_component(id, PLAYER, s);
    Ok(())
}

pub fn set_markers(w: &mut World, id: Id, clip: Id, mut markers: Vec<Marker>) -> Result<()> {
    let mut b = w
        .typed_component::<Binding>(id, BINDING)?
        .context("missing animation binding")?
        .into_owned();
    ensure!(
        b.clips.contains(&clip),
        "clip {clip} is not bound to player {id}"
    );
    let end = duration(tracks(w, clip)?);
    ensure!(
        markers
            .iter()
            .all(|m| !m.name.is_empty() && (0. ..=end).contains(&m.time)),
        "invalid animation marker"
    );
    markers.sort_by(|a, b| a.time.total_cmp(&b.time));
    b.markers.insert(clip, markers);
    w.set_typed_component(id, BINDING, b);
    Ok(())
}

pub fn switch(w: &mut World, id: Id, clip: Id, fade_seconds: f32) -> Result<()> {
    start(w, id, clip, fade_seconds, 0.)
}

fn start(w: &mut World, id: Id, clip: Id, fade_seconds: f32, time: f64) -> Result<()> {
    ensure!(
        fade_seconds.is_finite() && fade_seconds >= 0.,
        "invalid animation fade duration"
    );
    let mut s = state(w, id)?;
    let b = w
        .typed_component::<Binding>(id, BINDING)?
        .context("missing animation binding")?;
    ensure!(
        b.clips.contains(&clip),
        "clip {clip} is not bound to player {id}"
    );
    s.fade = if fade_seconds > 0. {
        let from = b
            .rest
            .iter()
            .map(|(&target, rest)| {
                let mut pose = read_pose(w, target)?;
                if pose.weights.is_empty() {
                    pose.weights.clone_from(&rest.weights);
                }
                Ok((target, pose))
            })
            .collect::<Result<_>>()?;
        Some(Fade {
            from,
            elapsed: 0.,
            duration: fade_seconds,
        })
    } else {
        None
    };
    s.clip = clip;
    s.state = None;
    s.time = time;
    s.entering = true;
    s.events.clear();
    w.set_typed_component(id, PLAYER, s);
    Ok(())
}

/// Match phase between two named markers, including intervals crossing a loop boundary.
pub fn switch_synced(w: &mut World, id: Id, clip: Id, fade_seconds: f32) -> Result<()> {
    let s = state(w, id)?;
    let b = w
        .typed_component::<Binding>(id, BINDING)?
        .context("missing animation binding")?;
    let markers = |c| {
        b.markers
            .get(&c)
            .filter(|m| m.len() >= 2)
            .context("marker synchronization needs two markers per clip")
    };
    let (src, dst) = (markers(s.clip)?, markers(clip)?);
    let (src_len, dst_len) = (
        duration(tracks(w, s.clip)?) as f64,
        duration(tracks(w, clip)?) as f64,
    );
    ensure!(
        src_len > 0. && dst_len > 0.,
        "cannot synchronize zero-duration clips"
    );
    let phase = s.time.rem_euclid(src_len);
    let next = src.partition_point(|m| m.time as f64 <= phase) % src.len();
    let prev = (next + src.len() - 1) % src.len();
    let interval = |a: f32, b: f32, len: f64| {
        if b > a {
            (b - a) as f64
        } else {
            len - a as f64 + b as f64
        }
    };
    let width = interval(src[prev].time, src[next].time, src_len);
    ensure!(width > 0., "empty animation marker interval");
    let fraction = (phase - src[prev].time as f64).rem_euclid(src_len) / width;
    let index = (0..dst.len())
        .find(|&i| dst[i].name == src[prev].name && dst[(i + 1) % dst.len()].name == src[next].name)
        .context("target clip lacks matching consecutive markers")?;
    let start_time = (dst[index].time as f64
        + fraction * interval(dst[index].time, dst[(index + 1) % dst.len()].time, dst_len))
    .rem_euclid(dst_len);
    start(w, id, clip, fade_seconds, start_time)
}

fn advance(
    b: &Binding,
    s: &mut Player,
    tracks: &[Track],
    dt: f32,
    pose: &mut Vec<(Id, NodePose)>,
) -> Result<()> {
    ensure!(
        dt.is_finite()
            && dt >= 0.
            && s.time.is_finite()
            && s.time >= 0.
            && s.speed.is_finite()
            && s.speed >= 0.,
        "invalid animation clock"
    );
    let end = duration(tracks) as f64;
    let old = s.time;
    let next = old + dt as f64 * s.speed as f64;
    let loops = s.looping && end > 0.;
    s.events.clear();
    if let Some(markers) = b.markers.get(&s.clip) {
        for m in markers {
            let key = m.time as f64;
            let count = if loops {
                ((next - key) / end).floor() - ((old - key) / end).floor()
            } else {
                f64::from(old < key && next >= key)
            };
            let count = (count as u64).saturating_add(u64::from(s.entering && old == key));
            if count > 0 {
                s.events.push(MarkerEvent {
                    clip: s.clip,
                    name: m.name.clone(),
                    count,
                });
            }
        }
    }
    s.entering = false;
    s.time = if loops {
        next.rem_euclid(end)
    } else {
        next.min(end)
    };
    pose.truncate(b.rest.len());
    for (i, (&id, rest)) in b.rest.iter().enumerate() {
        if let Some((target, node)) = pose.get_mut(i) {
            *target = id;
            node.local = rest.local;
            node.weights.clone_from(&rest.weights);
        } else {
            pose.push((id, rest.clone()));
        }
    }
    for track in tracks {
        let index = pose
            .binary_search_by_key(&track.target, |(id, _)| *id)
            .ok()
            .context("animation target missing from binding")?;
        sampler::sample(track, s.time as f32, &mut pose[index].1)?;
    }
    if let Some(fade) = &mut s.fade {
        fade.elapsed = (fade.elapsed + dt).min(fade.duration);
        let alpha = fade.elapsed / fade.duration;
        for (target, dest) in pose.iter_mut() {
            let from = fade.from.get(target).context("missing fade target")?;
            dest.local = from.local.blend(dest.local, alpha);
            for (v, &initial) in dest.weights.iter_mut().zip(&from.weights) {
                *v = initial + (*v - initial) * alpha;
            }
        }
        if fade.elapsed == fade.duration {
            s.fade = None;
        }
    }
    Ok(())
}

struct Players {
    reads: Vec<SimulationData>,
}
impl SimulationSystem for Players {
    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Scene clip playback",
            reads: &self.reads,
            writes: &[
                SimulationData::LocalTransformsById,
                SimulationData::Component(PLAYER),
                SimulationData::Component(WEIGHTS),
                SimulationData::Component(SINGULAR_TRS),
                SimulationData::Component(ragdoll::SIMULATION),
            ],
        }
    }
    fn transform_targets(&self, bindings: &TransformBindings<'_>) -> Result<TransformTargets> {
        let mut targets = TransformTargets::default();
        for &id in bindings.component_owners(PLAYER)? {
            if let Some(binding) = bindings.component::<Binding>(id, BINDING)? {
                targets.writes.extend(binding.rest.keys().copied());
            }
            ragdoll::targets(bindings, id, &mut targets)?;
        }
        Ok(targets)
    }
    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        cx.for_each_parallel_init(cx.component_owners(PLAYER)?, Vec::new, |pose, &id, cx| {
            if ragdoll::advance(cx, id, dt)? {
                return Ok(());
            }
            let mut s = cx
                .component::<Player>(id, PLAYER)?
                .context("missing animation player")?
                .into_owned();
            if s.paused {
                if !s.events.is_empty() {
                    s.events.clear();
                    cx.set_bound_state(id, PLAYER, s)?;
                }
                return Ok(());
            }
            let b = cx
                .component::<Binding>(id, BINDING)?
                .context("missing animation binding")?;
            let clip = cx.clip_tracks(s.clip)?;
            advance(&b, &mut s, clip, dt, pose)?;
            let mut locals = Vec::with_capacity(pose.len());
            for (target, p) in pose.iter() {
                let target = *target;
                let driven = cx.root_driven(target)?;
                if !driven {
                    locals.push((target, p.local.to_mat4()));
                }
                if !driven && p.local.scale.to_array().contains(&0.) {
                    cx.set_bound_state(target, SINGULAR_TRS, p.local)?;
                }
                if !p.weights.is_empty()
                    && cx.component::<Vec<f32>>(target, WEIGHTS)?.as_deref() != Some(&p.weights)
                {
                    cx.set_bound_state(target, WEIGHTS, p.weights.clone())?;
                }
            }
            cx.set_pose(locals)?;
            cx.set_bound_state(id, PLAYER, s)
        })
    }
}

pub(crate) fn register(w: &World, schedule: &mut Schedule) -> Result<()> {
    register_scene_hooks();
    if w.can_spawn_component(PLAYER) {
        use SimulationData::{ClipTracks, Component, Hierarchy, LocalTransformsById};
        let mut reads = vec![
            ClipTracks,
            Hierarchy,
            LocalTransformsById,
            Component(PLAYER),
            Component(BINDING),
            Component(WEIGHTS),
            Component(ragdoll::OWNER),
            Component(ragdoll::SIMULATION),
            Component(crate::physics::COLLIDER),
        ];
        reads.extend(
            w.motion_writers
                .iter()
                .flat_map(|writer| writer.inputs().map(Component)),
        );
        reads.sort_unstable();
        reads.dedup();
        schedule.add_frame_system(PLAYER, Arc::new(Players { reads }))?;
    }
    morph::register(w, schedule)
}

/// Register animation playback floating-origin and prefab hooks with `scene::hooks` (once per process).
pub fn register_scene_hooks() {
    static REGISTERED: std::sync::Once = std::sync::Once::new();
    REGISTERED.call_once(|| {
        crate::scene::hooks::register_default_world_rebase(rebase);
        crate::scene::hooks::register_default_placement_rebase(rebase_placement_player);
        crate::scene::hooks::register_default_prefab_references(remap_entity_references);
    });
}

pub(crate) fn restore(w: &mut World) -> Result<()> {
    register_scene_hooks();
    w.hydrate_components::<Binding>(BINDING)?;
    w.hydrate_components::<Player>(PLAYER)?;
    w.hydrate_components::<Vec<f32>>(WEIGHTS)?;
    w.hydrate_components::<TransformTRS>(SINGULAR_TRS)?;
    machine::restore(w)?;
    morph::restore(w)?;
    ragdoll::restore(w)?;
    let mut targets = BTreeSet::new();
    for &id in w.entities.component_owners(PLAYER) {
        let b = w
            .typed_component::<Binding>(id, BINDING)?
            .context("missing animation binding")?;
        let s = state(w, id)?;
        ensure!(
            b.clips.contains(&s.clip)
                && s.time.is_finite()
                && s.time >= 0.
                && s.speed.is_finite()
                && s.speed >= 0.,
            "invalid saved animation cursor {id}"
        );
        for (&target, p) in &b.rest {
            ensure!(
                w.entities.contains_key(&target)
                    && targets.insert(target)
                    && p.local.to_mat4().is_finite()
                    && p.weights.iter().all(|n| n.is_finite()),
                "invalid or multiply owned animation target {target}"
            );
        }
        for &clip in &b.clips {
            for t in tracks(w, clip)?.iter() {
                sampler::validate(t)?;
                let p = b.rest.get(&t.target).context("unbound animation target")?;
                if let TrackValues::MorphWeights(values) = &t.values {
                    let stride = if matches!(t.interpolation, Interpolation::CubicSpline) {
                        3
                    } else {
                        1
                    };
                    ensure!(
                        p.weights.len() == values.len() / t.times.len() / stride,
                        "invalid saved morph target width"
                    );
                }
            }
        }
        if let Some(f) = &s.fade {
            ensure!(
                f.duration.is_finite()
                    && f.duration > 0.
                    && (0. ..=f.duration).contains(&f.elapsed)
                    && f.from.keys().eq(b.rest.keys()),
                "invalid saved animation transition"
            );
        }
    }
    Ok(())
}

/// The partition rebases source translation keys. Move the saved reference pose and any interrupted blend with them.
pub(crate) fn rebase(w: &mut World, shift: glam::Vec3) -> Result<()> {
    for id in w.entities.component_owners(BINDING).to_vec() {
        rebase_binding(w, id, shift)?;
    }
    ragdoll::rebase(w, shift)
}
fn rebase_binding(w: &mut World, id: Id, shift: glam::Vec3) -> Result<()> {
    let binding = w
        .typed_component::<Binding>(id, BINDING)?
        .context("missing animation binding")?;
    let roots: Vec<_> = binding
        .rest
        .keys()
        .copied()
        .filter(|target| w.entities.get(target).is_some_and(|e| e.parent.is_none()))
        .collect();
    if roots.is_empty() {
        return Ok(());
    }
    let mut binding = binding.into_owned();
    let mut s = state(w, id)?;
    for target in roots {
        binding.rest.get_mut(&target).unwrap().local.translation -= shift;
        if let Some(p) = w.typed_component::<TransformTRS>(target, SINGULAR_TRS)? {
            let mut p = *p;
            p.translation -= shift;
            w.set_typed_component(target, SINGULAR_TRS, p);
        }
        if let Some(from) = s.fade.as_mut().and_then(|fade| fade.from.get_mut(&target)) {
            from.local.translation -= shift;
        }
    }
    w.set_typed_component(id, BINDING, binding);
    w.set_typed_component(id, PLAYER, s);

    Ok(())
}
pub(crate) fn rebase_placement_player(w: &mut World, id: Id, shift: glam::Vec3) -> Result<bool> {
    let binding = w.entities.has_component(id, BINDING);
    let ragdoll = w.entities.has_component(id, ragdoll::SIMULATION);
    if binding {
        rebase_binding(w, id, shift)?;
    }
    if ragdoll {
        ragdoll::rebase_player(w, id, shift)?;
    }
    Ok(binding || ragdoll)
}

#[cfg(test)]
mod tests;
