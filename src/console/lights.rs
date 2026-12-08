use super::*;
use crate::scene::{Entity, Id, Light, LightKind};
use glam::{Mat4, Vec3};

fn vector(values: &[&str]) -> Result<Vec3> {
    let [x, y, z] = values else {
        bail!("expected three numbers")
    };
    let v = Vec3::new(x.parse()?, y.parse()?, z.parse()?);
    ensure!(v.is_finite(), "expected finite coordinates");
    Ok(v)
}

fn color(values: &[&str]) -> Result<[f32; 3]> {
    if values.is_empty() {
        Ok([1.; 3])
    } else {
        Ok(vector(values)?.to_array())
    }
}

pub(super) fn command(engine: &mut Engine, args: &str) -> Result<String> {
    let words: Vec<_> = args.split_whitespace().collect();
    match words.as_slice() {
        ["list"] => {
            let mut descriptions = engine.world.entities.iter().filter_map(|(id, e)| {
                let light = e.light.as_deref()?;
                let kind = match light.kind {
                    LightKind::Directional => format!("sun ({:.2}°)", light.angular_radius_degrees),
                    LightKind::Point { radius, .. } if radius > 0. => {
                        format!("sphere (r={radius:.2})")
                    }
                    LightKind::Point { .. } => "point".into(),
                    LightKind::Spot {
                        inner_cone_degrees,
                        outer_cone_degrees,
                        ..
                    } => format!("spot ({inner_cone_degrees:.0}°/{outer_cone_degrees:.0}°)"),
                    LightKind::RectArea {
                        width,
                        height,
                        two_sided,
                        ..
                    } => format!(
                        "rect ({width:.2}x{height:.2}{})",
                        if two_sided { " 2s" } else { "" }
                    ),
                    LightKind::DiskArea {
                        radius, two_sided, ..
                    } => format!("disk (r={radius:.2}{})", if two_sided { " 2s" } else { "" }),
                    LightKind::TubeArea { length, radius, .. } => {
                        format!("tube (l={length:.2} r={radius:.2})")
                    }
                    LightKind::Hemisphere { .. } => "hemi".into(),
                };
                Some(format!(
                    "#{id} {kind}{} {:.2}",
                    if light.enabled { "" } else { " off" },
                    light.intensity
                ))
            });
            let preview = descriptions.by_ref().take(12).collect::<Vec<_>>();
            let remaining = descriptions.count();
            return Ok(if preview.is_empty() {
                "No scene light instances".into()
            } else if remaining == 0 {
                preview.join(" · ")
            } else {
                format!("{} · +{remaining} more", preview.join(" · "))
            });
        }
        ["point", x, y, z, intensity, range, rgb @ ..] => {
            let local = Mat4::from_translation(vector(&[*x, *y, *z])?);
            let light = Light::point(color(rgb)?, intensity.parse()?, range.parse()?);
            return spawn(engine, "Point light", light, local);
        }
        ["sphere", x, y, z, intensity, range, radius, rgb @ ..] => {
            let local = Mat4::from_translation(vector(&[*x, *y, *z])?);
            let light = Light::sphere(
                color(rgb)?,
                intensity.parse()?,
                range.parse()?,
                radius.parse()?,
            );
            return spawn(engine, "Sphere light", light, local);
        }
        ["sun", x, y, z, intensity, rgb @ ..] => {
            let local = Light::aiming(vector(&[*x, *y, *z])?)?;
            let light = Light::directional(color(rgb)?, intensity.parse()?);
            return spawn(engine, "Directional light", light, local);
        }
        [
            "spot",
            x,
            y,
            z,
            dx,
            dy,
            dz,
            intensity,
            range,
            inner,
            outer,
            rgb @ ..,
        ] => {
            let local = Light::placed(vector(&[*x, *y, *z])?, vector(&[*dx, *dy, *dz])?)?;
            let light = Light::spot(
                color(rgb)?,
                intensity.parse()?,
                range.parse()?,
                inner.parse()?,
                outer.parse()?,
            );
            return spawn(engine, "Spot light", light, local);
        }
        [
            "rect",
            x,
            y,
            z,
            dx,
            dy,
            dz,
            width,
            height,
            intensity,
            range,
            rgb @ ..,
        ] => {
            let local = Light::placed(vector(&[*x, *y, *z])?, vector(&[*dx, *dy, *dz])?)?;
            let light = Light::rect_area(
                color(rgb)?,
                intensity.parse()?,
                width.parse()?,
                height.parse()?,
                range.parse()?,
            );
            return spawn(engine, "Rect area light", light, local);
        }
        [
            "disk",
            x,
            y,
            z,
            dx,
            dy,
            dz,
            radius,
            intensity,
            range,
            rgb @ ..,
        ] => {
            let local = Light::placed(vector(&[*x, *y, *z])?, vector(&[*dx, *dy, *dz])?)?;
            let light = Light::disk_area(
                color(rgb)?,
                intensity.parse()?,
                radius.parse()?,
                range.parse()?,
            );
            return spawn(engine, "Disk area light", light, local);
        }
        [
            "tube",
            x,
            y,
            z,
            ax,
            ay,
            az,
            length,
            radius,
            intensity,
            range,
            rgb @ ..,
        ] => {
            let local = Mat4::from_translation(vector(&[*x, *y, *z])?)
                * Light::aiming_axis(vector(&[*ax, *ay, *az])?)?;
            let light = Light::tube_area(
                color(rgb)?,
                intensity.parse()?,
                length.parse()?,
                radius.parse()?,
                range.parse()?,
            );
            return spawn(engine, "Tube area light", light, local);
        }
        ["hemi", intensity, sr, sg, sb, gr, gg, gb] => {
            let sky = vector(&[*sr, *sg, *sb])?.to_array();
            let ground = vector(&[*gr, *gg, *gb])?.to_array();
            let light = Light::hemisphere(sky, ground, intensity.parse()?);
            return spawn(engine, "Hemisphere light", light, Mat4::IDENTITY);
        }
        [
            action @ ("move" | "aim" | "power" | "color" | "enable" | "angular-radius" | "radius"
            | "two-sided"),
            id,
            values @ ..,
        ] => {
            let id: Id = id.parse()?;
            let e = engine
                .world
                .entities
                .get(&id)
                .context("unknown light entity")?;
            let mut light = *e.light.as_deref().context("entity has no light")?;
            let mut local = e.local;
            match (*action, values) {
                ("move", [_, _, _]) => local.w_axis = vector(values)?.extend(1.),
                ("aim", [_, _, _]) => {
                    let dir = vector(values)?;
                    let orientation = match light.kind {
                        LightKind::Directional
                        | LightKind::Spot { .. }
                        | LightKind::RectArea { .. }
                        | LightKind::DiskArea { .. } => Light::aiming(dir)?,
                        LightKind::TubeArea { .. } => Light::aiming_axis(dir)?,
                        LightKind::Hemisphere { .. } => Light::aiming_up(dir)?,
                        LightKind::Point { .. } => {
                            bail!(
                                "aim requires an oriented light (sun, spot, rect, disk, tube, or hemi)"
                            )
                        }
                    };
                    let (scale, _, position) = local.to_scale_rotation_translation();
                    let (_, rotation, _) = orientation.to_scale_rotation_translation();
                    local = Mat4::from_scale_rotation_translation(scale, rotation, position);
                }
                ("angular-radius", [value]) => {
                    ensure!(
                        light.kind == LightKind::Directional,
                        "angular radius requires a directional light"
                    );
                    light.angular_radius_degrees = value.parse()?;
                }
                ("radius", [value]) => {
                    let r: f32 = value.parse()?;
                    match &mut light.kind {
                        LightKind::Point { radius, .. }
                        | LightKind::Spot { radius, .. }
                        | LightKind::DiskArea { radius, .. }
                        | LightKind::TubeArea { radius, .. } => *radius = r,
                        _ => bail!("radius requires a point/sphere, spot, disk, or tube light"),
                    }
                }
                ("two-sided", ["on" | "off"]) => {
                    let on = values[0] == "on";
                    match &mut light.kind {
                        LightKind::RectArea { two_sided, .. }
                        | LightKind::DiskArea { two_sided, .. } => *two_sided = on,
                        _ => bail!("two-sided requires a rect or disk area light"),
                    }
                }
                ("power", [value]) => light.intensity = value.parse()?,
                ("color", [_, _, _]) => light.color = color(values)?,
                ("enable", ["on"]) => light.enabled = true,
                ("enable", ["off"]) => light.enabled = false,
                _ => bail!(
                    "light angular-radius ID DEG · radius ID R · two-sided ID on/off · move/aim ID X Y Z · power ID I · color ID R G B · enable ID on/off"
                ),
            }
            Arc::make_mut(&mut engine.world).set_light_instance(id, light, local)?;
            return Ok(format!("Light #{id} updated"));
        }
        _ => (),
    }
    bail!(
        "light list · light point/sphere/sun/spot/rect/disk/tube/hemi ... · move/aim/power/color/enable/angular-radius/radius/two-sided ID"
    )
}

fn spawn(engine: &mut Engine, name: &str, light: Light, local: Mat4) -> Result<String> {
    light.validate(local)?;
    let id = Arc::make_mut(&mut engine.world).spawn(Entity {
        name: name.into(),
        local,
        light: Some(Box::new(light)),
        ..Default::default()
    });
    Ok(format!("Created {name} #{id}"))
}
