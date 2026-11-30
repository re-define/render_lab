use crate::{
    engine::Engine,
    render::{Camera, CameraMode},
};
use anyhow::{Context, Result, bail, ensure};
use glam::Vec3;

pub(super) fn command(engine: &mut Engine, arg: &str) -> Result<String> {
    let mut words = arg.split_whitespace();
    let Some(sub) = words.next() else {
        return Ok(status(engine));
    };
    match sub {
        "status" => {
            ensure!(words.next().is_none(), "camera status");
            Ok(status(engine))
        }
        "orbit" => {
            ensure!(words.next().is_none(), "camera orbit");
            engine.camera_control.mode = CameraMode::Orbit;
            Ok("Camera mode: Orbit".into())
        }
        "fly" | "free" | "freefly" => {
            ensure!(words.next().is_none(), "camera fly");
            engine.camera_control.mode = CameraMode::FreeFly;
            Ok("Camera mode: FreeFly".into())
        }
        "mode" => match words.next().context("camera mode orbit|fly")? {
            "orbit" => {
                ensure!(words.next().is_none(), "camera mode orbit|fly");
                engine.camera_control.mode = CameraMode::Orbit;
                Ok("Camera mode: Orbit".into())
            }
            "fly" | "free" | "freefly" => {
                ensure!(words.next().is_none(), "camera mode orbit|fly");
                engine.camera_control.mode = CameraMode::FreeFly;
                Ok("Camera mode: FreeFly".into())
            }
            other => bail!("unknown camera mode '{other}'; expected orbit or fly"),
        },
        "toggle" => {
            ensure!(words.next().is_none(), "camera toggle");
            let mode = engine.camera_control.toggle_mode();
            Ok(format!("Camera mode: {mode:?}"))
        }
        "speed" => {
            let val = words.next().context("camera speed <S|auto>")?;
            ensure!(words.next().is_none(), "camera speed <S|auto>");
            if val == "auto" {
                engine.camera_control.speed_override = None;
                engine.camera_control.speed_scale = 1.;
                Ok(format!(
                    "Camera speed auto ({:.2}/s)",
                    engine
                        .camera_control
                        .effective_speed(engine.camera, false, false)
                ))
            } else {
                let s: f32 = val.parse()?;
                ensure!(s.is_finite() && s > 0., "camera speed must be positive");
                engine.camera_control.speed_override = Some(s);
                engine.camera_control.speed_scale = 1.;
                Ok(format!("Camera speed {s:.2}/s"))
            }
        }
        "pos" | "eye" => {
            let p = parse_vec3(&mut words, "camera pos X Y Z")?;
            let forward = engine.camera.forward();
            let dir = if forward.length_squared() > 1e-6 {
                forward
            } else {
                -Vec3::Z
            };
            engine.camera.target = p + dir * engine.camera.distance;
            engine.post.reset();
            Ok(status(engine))
        }
        "target" => {
            let p = parse_vec3(&mut words, "camera target X Y Z")?;
            engine.camera.target = p;
            engine.post.reset();
            Ok(status(engine))
        }
        "angles" => {
            let yaw_deg: f32 = words
                .next()
                .context("camera angles YAW_DEG PITCH_DEG")?
                .parse()?;
            let pitch_deg: f32 = words
                .next()
                .context("camera angles YAW_DEG PITCH_DEG")?
                .parse()?;
            ensure!(
                words.next().is_none() && yaw_deg.is_finite() && pitch_deg.is_finite(),
                "camera angles YAW_DEG PITCH_DEG"
            );
            let old_eye = engine.camera.eye();
            engine.camera.yaw = yaw_deg.to_radians();
            engine.camera.pitch = pitch_deg.to_radians().clamp(-1.55, 1.55);
            if engine.camera_control.mode == CameraMode::FreeFly {
                engine.camera.target += old_eye - engine.camera.eye();
            }
            engine.post.reset();
            Ok(status(engine))
        }
        "distance" => {
            let d: f32 = words.next().context("camera distance D")?.parse()?;
            ensure!(
                words.next().is_none() && d.is_finite() && d > 0.,
                "camera distance D"
            );
            engine.camera.distance = d;
            engine.post.reset();
            Ok(status(engine))
        }
        "near" => {
            let z: f32 = words.next().context("camera near Z")?.parse()?;
            ensure!(
                words.next().is_none() && z.is_finite() && z >= 0.,
                "camera near Z"
            );
            engine.camera.near_floor = z;
            engine.post.reset();
            Ok(status(engine))
        }
        _ => bail!(
            "camera [status | orbit | fly | toggle | speed S|auto | pos X Y Z | target X Y Z | angles YAW PITCH | distance D | near Z]"
        ),
    }
}

fn parse_vec3<'a>(words: &mut impl Iterator<Item = &'a str>, usage: &'static str) -> Result<Vec3> {
    let x: f32 = words.next().context(usage)?.parse()?;
    let y: f32 = words.next().context(usage)?.parse()?;
    let z: f32 = words.next().context(usage)?.parse()?;
    ensure!(
        words.next().is_none() && x.is_finite() && y.is_finite() && z.is_finite(),
        "{usage}"
    );
    Ok(Vec3::new(x, y, z))
}

fn status(engine: &Engine) -> String {
    let c: Camera = engine.camera;
    let eye = c.eye();
    let speed = engine.camera_control.effective_speed(c, false, false);
    format!(
        "Camera {:?} · eye ({:.2}, {:.2}, {:.2}) · target ({:.2}, {:.2}, {:.2}) · distance {:.2} · yaw {:.1}° pitch {:.1}° · speed {:.2}/s",
        engine.camera_control.mode,
        eye.x,
        eye.y,
        eye.z,
        c.target.x,
        c.target.y,
        c.target.z,
        c.distance,
        c.yaw.to_degrees(),
        c.pitch.to_degrees(),
        speed
    )
}
