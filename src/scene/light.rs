use super::*;
use glam::Quat;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightKind {
    /// Infinite parallel light (sun/moon), oriented along local `-Z`.
    Directional,
    /// Omnidirectional point light (`radius == 0`) or spherical area light (`radius > 0`).
    Point {
        range: f32,
        #[serde(default)]
        radius: f32,
    },
    /// Focused cone spotlight oriented along local `-Z` with smooth inner-to-outer falloff
    /// and optional finite aperture `radius` for soft shadows and specular broadening.
    Spot {
        range: f32,
        inner_cone_degrees: f32,
        outer_cone_degrees: f32,
        #[serde(default)]
        radius: f32,
    },
    /// Rectangular area light centered at entity origin, emitting along local `-Z`
    /// (or both `±Z` when `two_sided`), spanning `width` along local `+X` and `height` along `+Y`.
    RectArea {
        width: f32,
        height: f32,
        range: f32,
        #[serde(default)]
        two_sided: bool,
    },
    /// Circular disk area light centered at entity origin, emitting along local `-Z`
    /// (or both `±Z` when `two_sided`) with radius `radius` in the local XY plane.
    DiskArea {
        radius: f32,
        range: f32,
        #[serde(default)]
        two_sided: bool,
    },
    /// Linear (`radius == 0`) or capsule/fluorescent tube (`radius > 0`) area light
    /// spanning `length` along local `+X`.
    TubeArea {
        length: f32,
        #[serde(default)]
        radius: f32,
        range: f32,
    },
    /// Infinite sky-to-ground hemisphere gradient light (`color` = sky, `ground_color` = ground),
    /// with sky pole along local `+Y`.
    Hemisphere { ground_color: [f32; 3] },
}

impl LightKind {
    /// Whether this light sits at infinity and does not shift under floating-origin rebasing.
    pub fn is_infinite(self) -> bool {
        matches!(self, Self::Directional | Self::Hemisphere { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Light {
    pub kind: LightKind,
    pub color: [f32; 3],
    pub intensity: f32,
    /// Apparent half angle of a directional emitter. Zero gives a hard shadow.
    #[serde(default)]
    pub angular_radius_degrees: f32,
    /// Fraction of this directional emitter integrated as diffuse sky irradiance.
    #[serde(default)]
    pub sky_fraction: f32,
    #[serde(default = "enabled")]
    pub enabled: bool,
}

fn enabled() -> bool {
    true
}

impl Light {
    pub fn point(color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self::sphere(color, intensity, range, 0.)
    }

    pub fn sphere(color: [f32; 3], intensity: f32, range: f32, radius: f32) -> Self {
        Self {
            kind: LightKind::Point { range, radius },
            color,
            intensity,
            enabled: true,
            angular_radius_degrees: 0.,
            sky_fraction: 0.,
        }
    }

    pub fn directional(color: [f32; 3], intensity: f32) -> Self {
        Self {
            kind: LightKind::Directional,
            color,
            intensity,
            enabled: true,
            angular_radius_degrees: 0.,
            sky_fraction: 0.,
        }
    }

    pub fn spot(
        color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_cone_degrees: f32,
        outer_cone_degrees: f32,
    ) -> Self {
        Self {
            kind: LightKind::Spot {
                range,
                inner_cone_degrees,
                outer_cone_degrees,
                radius: 0.,
            },
            color,
            intensity,
            enabled: true,
            angular_radius_degrees: 0.,
            sky_fraction: 0.,
        }
    }

    pub fn rect_area(color: [f32; 3], intensity: f32, width: f32, height: f32, range: f32) -> Self {
        Self {
            kind: LightKind::RectArea {
                width,
                height,
                range,
                two_sided: false,
            },
            color,
            intensity,
            enabled: true,
            angular_radius_degrees: 0.,
            sky_fraction: 0.,
        }
    }

    pub fn disk_area(color: [f32; 3], intensity: f32, radius: f32, range: f32) -> Self {
        Self {
            kind: LightKind::DiskArea {
                radius,
                range,
                two_sided: false,
            },
            color,
            intensity,
            enabled: true,
            angular_radius_degrees: 0.,
            sky_fraction: 0.,
        }
    }

    pub fn tube_area(
        color: [f32; 3],
        intensity: f32,
        length: f32,
        radius: f32,
        range: f32,
    ) -> Self {
        Self {
            kind: LightKind::TubeArea {
                length,
                radius,
                range,
            },
            color,
            intensity,
            enabled: true,
            angular_radius_degrees: 0.,
            sky_fraction: 0.,
        }
    }

    pub fn hemisphere(sky_color: [f32; 3], ground_color: [f32; 3], intensity: f32) -> Self {
        Self {
            kind: LightKind::Hemisphere { ground_color },
            color: sky_color,
            intensity,
            enabled: true,
            angular_radius_degrees: 0.,
            sky_fraction: 0.,
        }
    }

    /// Set emitter radius on Point/Sphere, Spot, DiskArea, or TubeArea lights.
    pub fn with_radius(mut self, radius: f32) -> Self {
        match &mut self.kind {
            LightKind::Point { radius: r, .. }
            | LightKind::Spot { radius: r, .. }
            | LightKind::DiskArea { radius: r, .. }
            | LightKind::TubeArea { radius: r, .. } => *r = radius,
            LightKind::Directional | LightKind::RectArea { .. } | LightKind::Hemisphere { .. } => {}
        }
        self
    }

    /// Toggle two-sided emission on RectArea or DiskArea lights.
    pub fn with_two_sided(mut self, two_sided: bool) -> Self {
        match &mut self.kind {
            LightKind::RectArea { two_sided: ts, .. }
            | LightKind::DiskArea { two_sided: ts, .. } => *ts = two_sided,
            _ => {}
        }
        self
    }

    /// Build a rotation aligning local `-Z` with `direction` (for Directional, Spot, RectArea, DiskArea).
    pub fn aiming(direction: Vec3) -> Result<Mat4> {
        let direction = direction.normalize_or_zero();
        ensure!(
            direction.is_finite() && direction != Vec3::ZERO,
            "expected a finite nonzero light direction"
        );
        Ok(Mat4::from_quat(Quat::from_rotation_arc(
            Vec3::NEG_Z,
            direction,
        )))
    }

    /// Build a translation + rotation placing a light at `position` aimed along `direction` (`-Z`).
    pub fn placed(position: Vec3, direction: Vec3) -> Result<Mat4> {
        ensure!(position.is_finite(), "expected a finite light position");
        Ok(Mat4::from_translation(position) * Self::aiming(direction)?)
    }

    /// Build a rotation aligning local `+X` with `axis` (for TubeArea lights).
    pub fn aiming_axis(axis: Vec3) -> Result<Mat4> {
        let axis = axis.normalize_or_zero();
        ensure!(
            axis.is_finite() && axis != Vec3::ZERO,
            "expected a finite nonzero tube axis"
        );
        Ok(Mat4::from_quat(Quat::from_rotation_arc(Vec3::X, axis)))
    }

    /// Build a rotation aligning local `+Y` with `up` (for Hemisphere lights).
    pub fn aiming_up(up: Vec3) -> Result<Mat4> {
        let up = up.normalize_or_zero();
        ensure!(
            up.is_finite() && up != Vec3::ZERO,
            "expected a finite nonzero hemisphere up axis"
        );
        Ok(Mat4::from_quat(Quat::from_rotation_arc(Vec3::Y, up)))
    }

    pub(crate) fn validate(self, transform: Mat4) -> Result<()> {
        ensure!(
            transform.is_finite()
                && self.intensity.is_finite()
                && self.intensity >= 0.
                && self
                    .color
                    .iter()
                    .all(|&c| c.is_finite() && c >= 0. && (c * self.intensity).is_finite()),
            "invalid light transform, linear color or intensity"
        );
        ensure!(
            (0. ..=89.).contains(&self.angular_radius_degrees)
                && (self.kind == LightKind::Directional || self.angular_radius_degrees == 0.),
            "angular radius must be 0 to 89 degrees and only directional lights have extent"
        );
        ensure!(
            (0. ..=1.).contains(&self.sky_fraction)
                && (self.kind == LightKind::Directional || self.sky_fraction == 0.),
            "sky fraction must be in [0,1] and only applies to directional lights"
        );
        match self.kind {
            LightKind::Directional => ensure!(
                transform.transform_vector3(Vec3::NEG_Z).normalize_or_zero() != Vec3::ZERO,
                "directional light transform has no direction"
            ),
            LightKind::Point { range, radius } => ensure!(
                range.is_finite() && range > 0. && radius.is_finite() && radius >= 0.,
                "point/sphere light range must be positive and radius non-negative"
            ),
            LightKind::Spot {
                range,
                inner_cone_degrees,
                outer_cone_degrees,
                radius,
            } => ensure!(
                range.is_finite()
                    && range > 0.
                    && radius.is_finite()
                    && radius >= 0.
                    && inner_cone_degrees.is_finite()
                    && outer_cone_degrees.is_finite()
                    && (0. ..=89.5).contains(&inner_cone_degrees)
                    && (inner_cone_degrees..=89.5).contains(&outer_cone_degrees)
                    && transform.transform_vector3(Vec3::NEG_Z).normalize_or_zero() != Vec3::ZERO,
                "spot light requires positive range, non-negative radius, 0 <= inner <= outer <= 89.5°, and nonzero direction"
            ),
            LightKind::RectArea {
                width,
                height,
                range,
                ..
            } => {
                let normal = transform.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
                let tangent = transform.transform_vector3(Vec3::X);
                ensure!(
                    width.is_finite()
                        && width > 0.
                        && height.is_finite()
                        && height > 0.
                        && range.is_finite()
                        && range > 0.
                        && normal != Vec3::ZERO
                        && (tangent - normal * tangent.dot(normal)).length_squared() > 1e-8,
                    "rect area light requires positive width, height, range, and non-degenerate orientation"
                );
            }
            LightKind::DiskArea { radius, range, .. } => {
                let normal = transform.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
                ensure!(
                    radius.is_finite()
                        && radius > 0.
                        && range.is_finite()
                        && range > 0.
                        && normal != Vec3::ZERO,
                    "disk area light requires positive radius, positive range, and nonzero normal"
                );
            }
            LightKind::TubeArea {
                length,
                radius,
                range,
            } => ensure!(
                length.is_finite()
                    && length > 0.
                    && radius.is_finite()
                    && radius >= 0.
                    && range.is_finite()
                    && range > 0.
                    && transform.transform_vector3(Vec3::X).normalize_or_zero() != Vec3::ZERO,
                "tube area light requires positive length and range, non-negative radius, and nonzero +X axis"
            ),
            LightKind::Hemisphere { ground_color } => ensure!(
                ground_color
                    .iter()
                    .all(|&c| c.is_finite() && c >= 0. && (c * self.intensity).is_finite())
                    && transform.transform_vector3(Vec3::Y).normalize_or_zero() != Vec3::ZERO,
                "hemisphere light requires finite non-negative ground color and nonzero +Y up axis"
            ),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directional_extent_round_trips_and_old_scenes_keep_hard_shadows() -> Result<()> {
        let mut sun = Light::directional([1.; 3], 2.);
        let mut old = serde_json::to_value(sun)?;
        old.as_object_mut()
            .unwrap()
            .remove("angular_radius_degrees");
        old.as_object_mut().unwrap().remove("sky_fraction");
        assert_eq!(serde_json::from_value::<Light>(old)?, sun);
        sun.angular_radius_degrees = 0.27;
        sun.sky_fraction = 0.78;
        sun.validate(Mat4::IDENTITY)?;
        assert_eq!(
            serde_json::from_value::<Light>(serde_json::to_value(sun)?)?,
            sun
        );
        for radius in [-0.1, 90., f32::NAN] {
            assert!(
                Light {
                    angular_radius_degrees: radius,
                    ..sun
                }
                .validate(Mat4::IDENTITY)
                .is_err()
            );
        }
        sun.kind = LightKind::Point {
            range: 5.,
            radius: 0.,
        };
        assert!(sun.validate(Mat4::IDENTITY).is_err());
        sun.angular_radius_degrees = 0.;
        assert!(sun.validate(Mat4::IDENTITY).is_err());
        for fraction in [-0.1, 1.01, f32::NAN] {
            assert!(
                Light {
                    sky_fraction: fraction,
                    ..Light::directional([1.; 3], 1.)
                }
                .validate(Mat4::IDENTITY)
                .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn all_light_kinds_validate_round_trip_and_preserve_legacy_point_json() -> Result<()> {
        // Legacy point JSON without `radius` must still deserialize cleanly.
        let legacy_point = serde_json::json!({
            "kind": { "point": { "range": 12.0 } },
            "color": [1.0, 0.8, 0.5],
            "intensity": 10.0
        });
        assert_eq!(
            serde_json::from_value::<Light>(legacy_point)?,
            Light::point([1.0, 0.8, 0.5], 10.0, 12.0)
        );

        let valid = [
            (
                Light::sphere([1., 0.9, 0.8], 12., 18., 0.35),
                Mat4::IDENTITY,
            ),
            (
                Light::spot([1., 0.95, 0.85], 25., 20., 15., 35.).with_radius(0.1),
                Light::placed(Vec3::new(0., 5., 0.), Vec3::NEG_Y)?,
            ),
            (
                Light::rect_area([1., 1., 1.], 8., 2.5, 1.2, 16.).with_two_sided(true),
                Light::placed(Vec3::new(0., 3., 0.), Vec3::NEG_Y)?,
            ),
            (
                Light::disk_area([0.9, 0.95, 1.], 14., 0.8, 15.),
                Light::placed(Vec3::new(1., 4., 2.), Vec3::NEG_Y)?,
            ),
            (
                Light::tube_area([0.7, 0.9, 1.], 6., 3.0, 0.08, 14.),
                Mat4::from_translation(Vec3::new(0., 2.5, 0.)) * Light::aiming_axis(Vec3::Z)?,
            ),
            (
                Light::hemisphere([0.4, 0.65, 1.], [0.22, 0.18, 0.14], 0.8),
                Light::aiming_up(Vec3::Y)?,
            ),
        ];
        for (light, xf) in valid {
            light.validate(xf)?;
            let round = serde_json::from_value::<Light>(serde_json::to_value(light)?)?;
            assert_eq!(round, light);
        }

        // Invalid parameters rejected cleanly.
        assert!(
            Light::sphere([1.; 3], 5., 10., -0.1)
                .validate(Mat4::IDENTITY)
                .is_err()
        );
        assert!(
            Light::spot([1.; 3], 5., 10., 40., 20.)
                .validate(Mat4::IDENTITY)
                .is_err()
        );
        assert!(
            Light::spot([1.; 3], 5., 10., 10., 95.)
                .validate(Mat4::IDENTITY)
                .is_err()
        );
        assert!(
            Light::rect_area([1.; 3], 5., 0., 2., 10.)
                .validate(Mat4::IDENTITY)
                .is_err()
        );
        assert!(
            Light::disk_area([1.; 3], 5., 0., 10.)
                .validate(Mat4::IDENTITY)
                .is_err()
        );
        assert!(
            Light::tube_area([1.; 3], 5., 0., 0.1, 10.)
                .validate(Mat4::IDENTITY)
                .is_err()
        );
        assert!(
            Light::hemisphere([1.; 3], [-0.1, 0., 0.], 1.)
                .validate(Mat4::IDENTITY)
                .is_err()
        );
        Ok(())
    }
}
