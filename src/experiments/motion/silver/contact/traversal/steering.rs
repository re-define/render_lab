//! Course section progression, waypoint patrol, and RVO-lite crowd steering.
use super::{CourseFrame, Section, *};
use crate::physics::CrowdSnapshot;
use glam::Vec3Swizzles;

pub(in super::super) struct SteerContext<'a> {
    pub actor_id: Id,
    pub root: Vec3,
    pub parent_world: Mat4,
    pub crowd: Option<&'a CrowdSnapshot>,
    pub target: Vec3,
    pub rail: Option<Mat4>,
    pub dt: f32,
}

/// RVO-lite time-to-closest-approach lateral avoidance for patrolling / crowd characters.
fn apply_rvo_avoidance(p: &mut State, ctx: &SteerContext<'_>) {
    let Some(snapshot) = ctx.crowd else { return };
    if !p.move_root || (p.speed.abs() + p.side.abs()) <= 0.05 {
        return;
    }
    let world_pos = ctx.parent_world.transform_point3(ctx.root);
    let parent_rot = ctx.parent_world.to_scale_rotation_translation().1;
    let char_rot = parent_rot * Quat::from_rotation_y(p.yaw);
    let world_fwd = char_rot * Vec3::Z;
    let world_right = char_rot * Vec3::X;
    let fwd_2d = Vec2::new(world_fwd.x, world_fwd.z).normalize_or_zero();
    let right_2d = Vec2::new(world_right.x, world_right.z).normalize_or_zero();
    let my_vel = fwd_2d * p.speed + right_2d * p.side;

    let mut turn_delta = 0.0f32;
    let mut side_delta = 0.0f32;
    let mut speed_scale = 1.0f32;

    let radius = crate::config::simulation::movement().crowd_neighbor_radius_m;
    thread_local! { static NEARBY: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) }; }
    NEARBY.with_borrow_mut(|nearby| {
        for other in snapshot.neighbors(ctx.actor_id, world_pos, radius, nearby) {
            let rel_p = Vec2::new(
                other.world_pos.x - world_pos.x,
                other.world_pos.z - world_pos.z,
            );
            let other_v = Vec2::new(other.world_vel.x, other.world_vel.z);
            let rel_v = my_vel - other_v;
            let combined_r = 2.0 * other.radius + 0.24;
            if rel_v.dot(rel_p) <= 0.02 {
                continue;
            }
            let t_cpa = (rel_p.dot(rel_v) / rel_v.length_squared().max(1e-5)).clamp(0., 2.0);
            let miss = rel_p - rel_v * t_cpa;
            let miss_len = miss.length();
            if miss_len < combined_r {
                let urgency =
                    ((combined_r - miss_len) / combined_r) * (1.0 - t_cpa / 2.2).clamp(0.15, 1.0);
                let steer_sign = if rel_p.dot(right_2d) <= 0.04 {
                    1.0
                } else {
                    -1.0
                };
                turn_delta += steer_sign * 1.5 * urgency;
                side_delta += steer_sign * 0.35 * urgency;
                if rel_p.length() < combined_r * 1.25 && rel_p.dot(fwd_2d) > 0. {
                    speed_scale = speed_scale.min(1.0 - 0.35 * urgency);
                }
            }
        }
    });

    if turn_delta != 0. || side_delta != 0. || speed_scale < 1. {
        p.turn = (p.turn + turn_delta).clamp(-2.6, 2.6);
        p.side = (p.side + side_delta).clamp(-1.2, 1.2);
        p.speed *= speed_scale;
    }
}

/// Read-only patrol steering for actors that rarely mutate `Contact`.
/// Returns `None` if full `steer()` is needed, `Some(None)` if handled with zero `Contact`
/// mutation, or `Some(Some(new_wp))` if only `patrol_waypoint` advanced.
pub(in super::super) fn steer_patrol_readonly(
    c: &Contact,
    p: &mut State,
    ctx: &SteerContext<'_>,
) -> Option<Option<usize>> {
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("Intent steer");
    if !c.auto_walk || c.course.is_some() || c.play.is_some() {
        return None;
    }
    let old_wp = c.patrol_waypoint?;
    if let Some(points) = &c.patrol_points
        && super::super::patrol::steer_sidewalk(points, p, ctx.root)
    {
        apply_rvo_avoidance(p, ctx);
        return Some(None);
    }
    let mut next_wp = old_wp;
    let (goal, heading) =
        super::super::patrol::destination(&mut next_wp, ctx.root, c.patrol_points.as_ref());
    let delta = Quat::from_rotation_y(-p.yaw) * (goal - ctx.root);
    let diff = heading - p.yaw;
    let v = if delta.xz().length() < 0.018 {
        Vec2::ZERO
    } else {
        (delta.xz() * 4.).clamp_length_max(1.55)
    };
    p.move_root = true;
    p.side = v.x;
    p.speed = v.y;
    p.turn = (4. * diff.sin().atan2(diff.cos())).clamp(-2.4, 2.4);
    apply_rvo_avoidance(p, ctx);
    Some((next_wp != old_wp).then_some(next_wp))
}

pub(in super::super) fn steer(c: &mut Contact, p: &mut State, ctx: &SteerContext<'_>) {
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("Intent steer");
    let reference = CourseFrame::new(ctx.rail);
    if c.course.is_some()
        && let Some(clip) = c.section.clip()
    {
        if c.play.is_none()
            && c.auto_walk
            && ctx.root.xz().distance(reference.point(clip.entry).xz()) < 0.03
        {
            c.play = Some(reference.start(&clip, c.section, c, ctx.root));
        }
        if let Some(play) = &mut c.play {
            if play.frame < clip.end() {
                let end = if play.launched && !play.landed {
                    play.action(c.section)
                        .flight
                        .map_or(clip.end(), |f| f.landing - 0.5)
                } else {
                    clip.end()
                };
                play.previous_frame = play.frame;
                play.frame = (play.frame + ctx.dt * 30.).min(end);
                p.move_root = true;
                p.speed = 0.;
                p.side = 0.;
                p.turn = 0.;
                p.velocity = Vec2::ZERO;
                p.acceleration = Vec2::ZERO;
                p.yaw_rate = 0.;
                return;
            }
            c.section = c.section.next();
            c.play = None;
        }
    }
    if !c.auto_walk {
        return;
    }
    let pos = ctx.root;
    if c.course.is_some()
        && c.section == Section::Bend
        && pos.xz().distance(reference.point(course::TURN).xz()) < 0.09
    {
        c.section = Section::Console;
    }
    if c.patrol_waypoint.is_some()
        && let Some(points) = &c.patrol_points
        && super::super::patrol::steer_sidewalk(points, p, pos)
    {
        apply_rvo_avoidance(p, ctx);
        return;
    }
    let (goal, heading) = if let Some(next) = &mut c.patrol_waypoint {
        super::super::patrol::destination(next, pos, c.patrol_points.as_ref())
    } else if c.course.is_none() {
        (
            ctx.target + Quat::from_rotation_y(p.yaw) * Vec3::new(0.37, 0., -0.28),
            p.yaw,
        )
    } else if let Some(clip) = c.section.clip() {
        (reference.point(clip.entry), reference.yaw)
    } else if c.section == Section::Bend {
        (reference.point(course::TURN), reference.yaw)
    } else {
        let h = reference.yaw + std::f32::consts::FRAC_PI_2;
        (
            ctx.target + Quat::from_rotation_y(h) * Vec3::new(0.37, 0., -0.28),
            h,
        )
    };
    let delta = Quat::from_rotation_y(-p.yaw) * (goal - pos);
    let diff = heading - p.yaw;
    let v = if delta.xz().length() < 0.018 {
        Vec2::ZERO
    } else {
        (delta.xz() * 4.).clamp_length_max(1.55)
    };
    p.move_root = true;
    p.side = v.x;
    p.speed = v.y;
    p.turn = (4. * diff.sin().atan2(diff.cos())).clamp(-2.4, 2.4);
    if c.patrol_waypoint.is_some() {
        apply_rvo_avoidance(p, ctx);
    }
}
