use super::*;

/// Extend each local ground and turn the two lanes around before the street corners.
#[cfg(test)]
pub(in crate::experiments::motion::silver::contact) fn sidewalks(
    w: &mut World,
    half_length: f32,
) -> Result<()> {
    for id in w.entities.component_owners(SETTING).to_vec() {
        let mut contact = w
            .typed_component::<Contact>(id, SETTING)?
            .context("missing patrol state")?
            .into_owned();
        contact.patrol_points = Some([
            Vec3::new(1., 0., half_length - 1.),
            Vec3::new(-1., 0., half_length - 1.),
            Vec3::new(-1., 0., -half_length + 1.),
            Vec3::new(1., 0., -half_length + 1.),
        ]);
        w.entities.get_mut(&contact.floor).unwrap().local.z_axis.z = 2. * (half_length + 2.);
        if let Some(plate) = contact.plate.take() {
            w.entities.remove(&plate);
            for foot in &mut contact.feet {
                if foot.anchor.is_some_and(|(anchor_id, _)| anchor_id == plate) {
                    *foot = Foot::default();
                }
            }
            if let Some(binding) = &mut contact.source_binding {
                Arc::make_mut(binding).plate = None;
            }
            if let Some(body) = w.typed_component::<CharacterBody>(id, CHARACTER_BODY)? {
                let mut body = body.into_owned();
                body.forget_support(plate);
                w.set_typed_component(id, CHARACTER_BODY, body);
            }
            if let Some(resolved) = w.typed_component::<ResolvedMotion>(id, RESOLVED)?
                && resolved.support == Some(plate)
            {
                let mut resolved = resolved.into_owned();
                resolved.support = None;
                w.set_typed_component(id, RESOLVED, resolved);
            }
        }
        w.set_typed_component(id, SETTING, contact);
    }
    Ok(())
}
/// Two parallel walking lanes joined by semicircles tangent to both straights.
/// The actor is projected onto its lane from the *solved* root on each substep.
struct Sidewalk {
    south: Vec2,
    along: Vec2,
    right: Vec2,
    length: f32,
    radius: f32,
}
impl Sidewalk {
    fn from_points(points: &[Vec3; 4]) -> Option<Self> {
        let [a, b, c, d] = points.map(|p| p.xz());
        let south = (c + d) * 0.5;
        let axis = (a + b) * 0.5 - south;
        let along = axis.try_normalize()?;
        let right = Vec2::new(along.y, -along.x);
        let radius = ((a - b + d - c).dot(right) * 0.25).max(0.);
        (radius > 0.05).then_some(Self {
            south,
            along,
            right,
            length: axis.length(),
            radius,
        })
    }
    fn arc(&self) -> f32 {
        std::f32::consts::PI * self.radius
    }
    fn sample(&self, s: f32) -> Vec2 {
        let l = self.length;
        let r = self.radius;
        let a = self.arc();
        let t = s.rem_euclid(2. * (l + a));
        let (x, z) = if t < l {
            (r, t)
        } else if t < l + a {
            let (sin, cos) = ((t - l) / r).sin_cos();
            (r * cos, l + r * sin)
        } else if t < 2. * l + a {
            (-r, 2. * l + a - t)
        } else {
            let (sin, cos) = ((t - 2. * l - a) / r).sin_cos();
            (-r * cos, -r * sin)
        };
        self.south + self.right * x + self.along * z
    }
    fn project(&self, position: Vec2, forward: Vec2) -> f32 {
        let p = position - self.south;
        let x = p.dot(self.right);
        let z = p.dot(self.along);
        let r = self.radius;
        let l = self.length;
        let a = self.arc();
        if z > l {
            return l + r * (z - l).atan2(x);
        }
        if z < 0. {
            return 2. * l + a + r * (-z).atan2(-x);
        }
        if x > 0. || (x.abs() < 0.001 && forward.dot(self.along) >= 0.) {
            z
        } else {
            2. * l + a - z
        }
    }
    fn distance_to_bend(&self, s: f32) -> f32 {
        let l = self.length;
        let a = self.arc();
        if s < l {
            l - s
        } else if s >= l + a && s < 2. * l + a {
            2. * l + a - s
        } else {
            0.
        }
    }
}
pub(in crate::experiments::motion::silver::contact) fn steer_sidewalk(
    points: &[Vec3; 4],
    p: &mut State,
    pos: Vec3,
) -> bool {
    let Some(path) = Sidewalk::from_points(points) else {
        return false;
    };
    let forward = Vec2::new(p.yaw.sin(), p.yaw.cos());
    let right = Vec2::new(forward.y, -forward.x);
    let s = path.project(pos.xz(), forward);
    // Brake into the bend; walking speed follows the lateral acceleration budget v²/r.
    let bend_speed = (1.15 * path.radius).sqrt().min(1.55);
    let speed = (bend_speed * bend_speed + 2. * 0.85 * (path.distance_to_bend(s) - 0.35).max(0.))
        .sqrt()
        .min(1.55);
    let aim = path.sample(s + 0.88) - pos.xz();
    let angle = aim.dot(right).atan2(aim.dot(forward));
    // Pure pursuit's curvature yields the tangent yaw rate even while following an arc.
    let turn = if angle.abs() > 1.25 {
        2.4 * angle.signum()
    } else {
        2. * speed * angle.sin() / aim.length().max(0.30)
    };
    p.move_root = true;
    p.turn = turn.clamp(-2.4, 2.4);
    p.speed = speed * angle.cos().clamp(0.15, 1.);
    p.side = 0.;
    true
}
