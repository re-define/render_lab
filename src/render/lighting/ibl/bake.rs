use anyhow::{Context, Result, ensure};
use glam::{Vec2, Vec3};
use half::f16;
use rayon::prelude::*;
use std::{
    f32::consts::{PI, TAU},
    io::Cursor,
    path::Path,
    sync::Arc,
};

pub(super) const HDR: &[u8] =
    include_bytes!("../../../../assets/environments/studio_small_02_1k.hdr");
pub(super) const CUBE_SIZE: u32 = 128;
pub(super) const CUBE_MIPS: u32 = 7; // 128, 64, 32, 16, 8, 4, 2
const PREFILTER_SAMPLES: u32 = 128;
const SH_BYTES: usize = 9 * 16;

/// Decoded hardware cubemap mip chain (`Rgba16Float`, 6 faces x 7 mips) + L2 Spherical Harmonics.
pub(super) struct BakedCube {
    pub(super) sh: [[f32; 4]; 9],
    pub(super) texels: Arc<[u8]>,
}

impl BakedCube {
    pub(super) fn from_packed(bytes: &[u8]) -> Result<Self> {
        let expected_texels = cube_packed_bytes() as usize;
        ensure!(
            bytes.len() == SH_BYTES + expected_texels,
            "unexpected baked cubemap size {} (expected {})",
            bytes.len(),
            SH_BYTES + expected_texels
        );
        let sh: [[f32; 4]; 9] = *bytemuck::from_bytes(&bytes[..SH_BYTES]);
        let texels: Arc<[u8]> = Arc::from(&bytes[SH_BYTES..]);
        Ok(Self { sh, texels })
    }
}

pub(super) const fn cube_packed_bytes() -> u64 {
    let mut total = 0u64;
    let mut mip = 0u32;
    while mip < CUBE_MIPS {
        let edge = (CUBE_SIZE >> mip) as u64;
        total += edge * edge * 6 * 8; // Rgba16Float = 8 bytes/texel
        mip += 1;
    }
    total
}

/// Standard Vulkan cubemap face direction for face `0..6` (`+X, -X, +Y, -Y, +Z, -Z`)
/// and normalized texel coordinates `(u, v)` in `[-1, 1]`.
pub(super) fn cube_direction(face: u32, u: f32, v: f32) -> Vec3 {
    match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    }
    .normalize()
}

/// Exact solid angle subtended by a cubemap texel at `(u, v)` in `[-1, 1]` on a `size x size` face.
fn cube_texel_solid_angle(u: f32, v: f32, size: u32) -> f32 {
    let inv = 1.0 / size as f32;
    let area = |x: f32, y: f32| (x * y).atan2((x * x + y * y + 1.0).sqrt());
    let (x0, x1) = (u - inv, u + inv);
    let (y0, y1) = (v - inv, v + inv);
    (area(x0, y0) - area(x0, y1) - area(x1, y0) + area(x1, y1)).abs()
}

/// Project a cubemap face array (`size x size x 6`) into cosine-convolved L2 Spherical Harmonics
/// divided by `PI`, so evaluating `eval_sh(n)` yields `(1 / PI) * integral L(w) max(n.w, 0) dw`.
pub(super) fn project_cube_sh(size: u32, faces: &[Vec3]) -> [[f32; 4]; 9] {
    let mut raw = [Vec3::ZERO; 9];
    let inv = 2.0 / size as f32;
    for face in 0..6u32 {
        let base = (face * size * size) as usize;
        for y in 0..size {
            let v = (y as f32 + 0.5) * inv - 1.0;
            for x in 0..size {
                let u = (x as f32 + 0.5) * inv - 1.0;
                let w = cube_direction(face, u, v);
                let omega = cube_texel_solid_angle(u, v, size);
                let rad = faces[base + (y * size + x) as usize] * omega;
                raw[0] += rad;
                raw[1] += rad * w.y;
                raw[2] += rad * w.z;
                raw[3] += rad * w.x;
                raw[4] += rad * (w.x * w.y);
                raw[5] += rad * (w.y * w.z);
                raw[6] += rad * (3.0 * w.z * w.z - 1.0);
                raw[7] += rad * (w.x * w.z);
                raw[8] += rad * (w.x * w.x - w.y * w.y);
            }
        }
    }
    // Pre-multiplied Ramamoorthi-Hanrahan projection & evaluation weights divided by PI:
    //   l=0: 1 / (4*PI)
    //   l=1: 1 / (2*PI)
    //   l=2 (xy, yz, xz): 15 / (16*PI)
    //   l=2 (3z^2 - 1):    5 / (64*PI)
    //   l=2 (x^2 - y^2):  15 / (64*PI)
    const WEIGHTS: [f32; 9] = [
        1.0 / (4.0 * PI),
        1.0 / (2.0 * PI),
        1.0 / (2.0 * PI),
        1.0 / (2.0 * PI),
        15.0 / (16.0 * PI),
        15.0 / (16.0 * PI),
        5.0 / (64.0 * PI),
        15.0 / (16.0 * PI),
        15.0 / (64.0 * PI),
    ];
    let mut out = [[0.0f32; 4]; 9];
    for i in 0..9 {
        let c = raw[i] * WEIGHTS[i];
        out[i] = [c.x, c.y, c.z, 0.0];
    }
    out
}

#[cfg(test)]
pub(super) fn eval_sh(sh: &[[f32; 4]; 9], n: Vec3) -> Vec3 {
    let n = n.normalize();
    let v = |i: usize| Vec3::new(sh[i][0], sh[i][1], sh[i][2]);
    (v(0)
        + v(1) * n.y
        + v(2) * n.z
        + v(3) * n.x
        + v(4) * (n.x * n.y)
        + v(5) * (n.y * n.z)
        + v(6) * (3.0 * n.z * n.z - 1.0)
        + v(7) * (n.x * n.z)
        + v(8) * (n.x * n.x - n.y * n.y))
        .max(Vec3::ZERO)
}

struct EquirectMap {
    width: u32,
    pixels: Vec<Vec3>,
}

impl EquirectMap {
    fn sample(&self, v: Vec3) -> Vec3 {
        let u = (v.z.atan2(v.x) / TAU + 0.5) * self.width as f32 - 0.5;
        let h = (self.width / 2) as i32;
        let y = v.y.clamp(-1., 1.).acos() / PI * h as f32 - 0.5;
        let xy = |x: i32, y: i32| {
            self.pixels[(y.clamp(0, h - 1) as u32 * self.width
                + x.rem_euclid(self.width as i32) as u32) as usize]
        };
        let (x0, y0) = (u.floor() as i32, y.floor() as i32);
        let (fx, fy) = (u - u.floor(), y - y.floor());
        xy(x0, y0)
            .lerp(xy(x0 + 1, y0), fx)
            .lerp(xy(x0, y0 + 1).lerp(xy(x0 + 1, y0 + 1), fx), fy)
    }
}

struct CubeMip {
    size: u32,
    texels: Vec<Vec3>, // 6 * size * size
}

impl CubeMip {
    fn downsample(&self) -> Self {
        let size = (self.size / 2).max(1);
        let texels = (0..6 * size * size)
            .into_par_iter()
            .map(|idx| {
                let face = idx / (size * size);
                let rem = idx % (size * size);
                let (x, y) = (rem % size, rem / size);
                let base = (face * self.size * self.size) as usize;
                let s = self.size as usize;
                let (sx, sy) = ((x * 2) as usize, (y * 2) as usize);
                let sx1 = (sx + 1).min(s - 1);
                let sy1 = (sy + 1).min(s - 1);
                (self.texels[base + sy * s + sx]
                    + self.texels[base + sy * s + sx1]
                    + self.texels[base + sy1 * s + sx]
                    + self.texels[base + sy1 * s + sx1])
                    * 0.25
            })
            .collect();
        Self { size, texels }
    }

    fn sample(&self, dir: Vec3) -> Vec3 {
        let a = dir.abs();
        let (face, u, v) = if a.x >= a.y && a.x >= a.z {
            if dir.x >= 0.0 {
                (0u32, -dir.z / a.x, -dir.y / a.x)
            } else {
                (1u32, dir.z / a.x, -dir.y / a.x)
            }
        } else if a.y >= a.x && a.y >= a.z {
            if dir.y >= 0.0 {
                (2u32, dir.x / a.y, dir.z / a.y)
            } else {
                (3u32, dir.x / a.y, -dir.z / a.y)
            }
        } else if dir.z >= 0.0 {
            (4u32, dir.x / a.z, -dir.y / a.z)
        } else {
            (5u32, -dir.x / a.z, -dir.y / a.z)
        };
        let s = self.size as f32;
        let fx_pos = (u * 0.5 + 0.5) * s - 0.5;
        let fy_pos = (v * 0.5 + 0.5) * s - 0.5;
        let max_i = (self.size - 1) as i32;
        let x0 = (fx_pos.floor() as i32).clamp(0, max_i);
        let y0 = (fy_pos.floor() as i32).clamp(0, max_i);
        let x1 = (x0 + 1).min(max_i);
        let y1 = (y0 + 1).min(max_i);
        let tx = (fx_pos - fx_pos.floor()).clamp(0.0, 1.0);
        let ty = (fy_pos - fy_pos.floor()).clamp(0.0, 1.0);
        let base = (face * self.size * self.size) as usize;
        let stride = self.size as usize;
        let t00 = self.texels[base + y0 as usize * stride + x0 as usize];
        let t10 = self.texels[base + y0 as usize * stride + x1 as usize];
        let t01 = self.texels[base + y1 as usize * stride + x0 as usize];
        let t11 = self.texels[base + y1 as usize * stride + x1 as usize];
        t00.lerp(t10, tx).lerp(t01.lerp(t11, tx), ty)
    }
}

fn hammersley(i: u32, n: u32) -> Vec2 {
    Vec2::new(
        (i as f32 + 0.5) / n as f32,
        i.reverse_bits() as f32 / 4_294_967_296.0,
    )
}

fn orient(local: Vec3, n: Vec3) -> Vec3 {
    let up = if n.y.abs() < 0.995 { Vec3::Y } else { Vec3::X };
    let t = up.cross(n).normalize();
    t * local.x + n.cross(t) * local.y + n * local.z
}

fn ggx(u: Vec2, alpha: f32) -> Vec3 {
    let (sin, cos) = (TAU * u.x).sin_cos();
    let z = ((1. - u.y) / (1. + (alpha * alpha - 1.) * u.y)).sqrt();
    let radius = (1. - z * z).max(0.).sqrt();
    Vec3::new(radius * cos, radius * sin, z)
}

fn prefilter_cube_dir(mips: &[CubeMip], roughness: f32, n: Vec3) -> Vec3 {
    let alpha = roughness * roughness;
    let a2 = alpha * alpha;
    let base_texel = 4.0 * PI / (6.0 * (mips[0].size * mips[0].size) as f32);
    let mut sum = Vec3::ZERO;
    let mut weight = 0.0;
    for i in 0..PREFILTER_SAMPLES {
        let h = ggx(hammersley(i, PREFILTER_SAMPLES), alpha);
        let l = 2.0 * h.z * h - Vec3::Z;
        if l.z > 0.0 {
            let world = orient(l, n);
            let d = (h.z * h.z * (a2 - 1.0) + 1.0).max(1e-6);
            let pdf = (a2 / (4.0 * PI * d * d)).max(1e-6);
            let sample_sa = 1.0 / (PREFILTER_SAMPLES as f32 * pdf);
            let mip = (0.5 * (sample_sa / base_texel).log2()).clamp(0.0, (mips.len() - 1) as f32);
            let lo = mip.floor() as usize;
            let hi = mip.ceil() as usize;
            let c = mips[lo]
                .sample(world)
                .lerp(mips[hi].sample(world), mip.fract());
            sum += c * l.z;
            weight += l.z;
        }
    }
    sum / weight.max(1e-6)
}

fn pack_rgba16f(texels: &[Vec3], out: &mut Vec<u8>) {
    let one = f16::from_f32(1.0).to_bits();
    for &rgb in texels {
        let r = f16::from_f32(rgb.x.clamp(0.0, 65504.0)).to_bits();
        let g = f16::from_f32(rgb.y.clamp(0.0, 65504.0)).to_bits();
        let b = f16::from_f32(rgb.z.clamp(0.0, 65504.0)).to_bits();
        out.extend_from_slice(&r.to_le_bytes());
        out.extend_from_slice(&g.to_le_bytes());
        out.extend_from_slice(&b.to_le_bytes());
        out.extend_from_slice(&one.to_le_bytes());
    }
}

fn bake_from_base_cube(base: CubeMip) -> Arc<[u8]> {
    // Build source mip pyramid for filtered importance sampling (prevents fireflies from bright suns).
    let mut src_mips = vec![base];
    while src_mips.last().unwrap().size > 2 {
        src_mips.push(src_mips.last().unwrap().downsample());
    }
    // Use 32x32 mip for fast, exact solid-angle L2 SH projection.
    let sh_source = src_mips
        .iter()
        .find(|m| m.size <= 32)
        .unwrap_or(&src_mips[0]);
    let sh = project_cube_sh(sh_source.size, &sh_source.texels);

    let mut packed = Vec::with_capacity(SH_BYTES + cube_packed_bytes() as usize);
    packed.extend_from_slice(bytemuck::bytes_of(&sh));
    // Mip 0: sharp environment cubemap for mirror reflections & sky backdrop.
    pack_rgba16f(&src_mips[0].texels, &mut packed);

    // Mips 1..CUBE_MIPS: GGX prefiltered specular mip chain.
    for mip in 1..CUBE_MIPS {
        let size = (CUBE_SIZE >> mip).max(1);
        let roughness = mip as f32 / (CUBE_MIPS - 1) as f32;
        let inv = 2.0 / size as f32;
        let level_texels: Vec<Vec3> = (0..6 * size * size)
            .into_par_iter()
            .map(|idx| {
                let face = idx / (size * size);
                let rem = idx % (size * size);
                let (x, y) = (rem % size, rem / size);
                let u = (x as f32 + 0.5) * inv - 1.0;
                let v = (y as f32 + 0.5) * inv - 1.0;
                let dir = cube_direction(face, u, v);
                prefilter_cube_dir(&src_mips, roughness, dir)
            })
            .collect();
        pack_rgba16f(&level_texels, &mut packed);
    }
    Arc::from(packed)
}

pub(super) fn bake_hdr_bytes(hdr_bytes: &[u8]) -> Result<Arc<[u8]>> {
    let src = image::DynamicImage::from_decoder(image::codecs::hdr::HdrDecoder::new(
        Cursor::new(hdr_bytes),
    )?)?
    .into_rgb32f();
    ensure!(
        src.width() == src.height() * 2,
        "expected a 2:1 HDR environment"
    );
    let equirect = EquirectMap {
        width: src.width(),
        pixels: src.pixels().map(|p| p.0.into()).collect(),
    };
    let inv = 2.0 / CUBE_SIZE as f32;
    let base_texels: Vec<Vec3> = (0..6 * CUBE_SIZE * CUBE_SIZE)
        .into_par_iter()
        .map(|idx| {
            let face = idx / (CUBE_SIZE * CUBE_SIZE);
            let rem = idx % (CUBE_SIZE * CUBE_SIZE);
            let (x, y) = (rem % CUBE_SIZE, rem / CUBE_SIZE);
            let u = (x as f32 + 0.5) * inv - 1.0;
            let v = (y as f32 + 0.5) * inv - 1.0;
            equirect.sample(cube_direction(face, u, v)).max(Vec3::ZERO)
        })
        .collect();
    Ok(bake_from_base_cube(CubeMip {
        size: CUBE_SIZE,
        texels: base_texels,
    }))
}

pub(super) fn bake_studio() -> Result<Arc<[u8]>> {
    bake_hdr_bytes(HDR)
}

pub(super) fn bake_hdr_file(path: &Path) -> Result<Arc<[u8]>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read HDR environment '{}'", path.display()))?;
    bake_hdr_bytes(&bytes)
}

/// Evaluate a physically-inspired Rayleigh + Mie + Ozone + Ground-Bounce atmospheric sky.
pub(super) fn evaluate_physical_sky(
    dir: Vec3,
    sun_dir: Vec3,
    sun_color: Vec3,
    turbidity: f32,
    ground_albedo: Vec3,
) -> Vec3 {
    let sun = sun_dir.normalize_or_zero();
    let sun_elev = sun.y.clamp(-0.2, 1.0);
    let daylight = ((sun_elev + 0.14) / 0.45).clamp(0.0, 1.0);
    let sunset = (1.0 - (sun_elev.max(0.0) / 0.35).clamp(0.0, 1.0)) * daylight;

    // Optical air mass as a function of view elevation.
    let cos_theta = dir.dot(sun).clamp(-1.0, 1.0);
    let up = dir.y;
    let turb = turbidity.clamp(1.0, 10.0);

    // Rayleigh zenith & horizon colors blended cleanly across sun elevation.
    let zenith_day = Vec3::new(0.10, 0.27, 0.68);
    let zenith_sunset = Vec3::new(0.14, 0.17, 0.38);
    let zenith_night = Vec3::new(0.008, 0.015, 0.036);
    let zenith = zenith_night.lerp(zenith_day.lerp(zenith_sunset, sunset * 0.75), daylight);

    let horizon_day = Vec3::new(0.58, 0.74, 0.88) * (1.0 + 0.08 * (turb - 2.0));
    let horizon_sunset = Vec3::new(1.15, 0.52, 0.24);
    let horizon_night = Vec3::new(0.022, 0.034, 0.062);
    let horizon = horizon_night.lerp(horizon_day.lerp(horizon_sunset, sunset * 0.85), daylight);

    if up < 0.0 {
        // Lower hemisphere: ground bounce illuminated by sun + ambient sky dome.
        let sun_bounce = sun_color * sun_elev.max(0.0) * 0.65;
        let sky_bounce = (zenith + horizon) * 0.35;
        let ground = ground_albedo * (sun_bounce + sky_bounce);
        let horizon_blend = (-up * 5.0).clamp(0.0, 1.0);
        return horizon.lerp(ground, horizon_blend.powf(0.65));
    }

    // Upper hemisphere: Rayleigh gradient + Cornette-Shanks Mie scattering + limb-darkened solar disk.
    let elev_curve = up.powf(0.42);
    let rayleigh_phase = 0.75 * (1.0 + cos_theta * cos_theta);
    let mut sky = horizon.lerp(zenith, elev_curve) * (0.72 + 0.28 * rayleigh_phase);

    // Cornette-Shanks Mie forward scattering around the sun.
    let g = (0.76 - 0.03 * (turb - 2.0)).clamp(0.55, 0.88);
    let g2 = g * g;
    let mie_denom = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-4);
    let mie_phase = (3.0 * (1.0 - g2)) / (2.0 * (2.0 + g2)) * (1.0 + cos_theta * cos_theta)
        / mie_denom.powf(1.5);
    let horizon_boost = 1.0 + (1.0 - up).powi(4) * 1.6;
    let mie_tint = sun_color.lerp(Vec3::new(1.0, 0.68, 0.42), sunset * 0.65);
    sky += mie_tint * (mie_phase * 0.035 * turb * horizon_boost * daylight);

    // Soft HDR solar disk (capped to stay friendly for mip prefiltering without ringing).
    let sun_glow = ((cos_theta - 0.9965) / 0.0035).clamp(0.0, 1.0);
    let sun_disk = sun_glow * sun_glow * (3.0 - 2.0 * sun_glow);
    sky += sun_color * (14.0 * sun_disk * daylight);

    sky.max(Vec3::ZERO)
}

pub(super) fn bake_procedural_sky(
    sun_dir: Vec3,
    sun_color: Vec3,
    turbidity: f32,
    ground_albedo: Vec3,
) -> Arc<[u8]> {
    let inv = 2.0 / CUBE_SIZE as f32;
    let base_texels: Vec<Vec3> = (0..6 * CUBE_SIZE * CUBE_SIZE)
        .into_par_iter()
        .map(|idx| {
            let face = idx / (CUBE_SIZE * CUBE_SIZE);
            let rem = idx % (CUBE_SIZE * CUBE_SIZE);
            let (x, y) = (rem % CUBE_SIZE, rem / CUBE_SIZE);
            let u = (x as f32 + 0.5) * inv - 1.0;
            let v = (y as f32 + 0.5) * inv - 1.0;
            let dir = cube_direction(face, u, v);
            evaluate_physical_sky(dir, sun_dir, sun_color, turbidity, ground_albedo)
        })
        .collect();
    bake_from_base_cube(CubeMip {
        size: CUBE_SIZE,
        texels: base_texels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_white_cubemap_projects_to_unit_l2_sh_irradiance() {
        let size = 32u32;
        let faces = vec![Vec3::ONE; (6 * size * size) as usize];
        let sh = project_cube_sh(size, &faces);
        for n in [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(-1.0, 0.5, 0.25),
        ] {
            let e = eval_sh(&sh, n);
            assert!(
                (e - Vec3::ONE).length() < 1e-3,
                "constant white SH irradiance for {n:?} was {e:?}"
            );
        }
    }

    #[test]
    fn procedural_sky_cubemap_is_finite_and_peaks_toward_sun() {
        let sun = Vec3::new(-0.42, 0.55, 0.72).normalize();
        let bytes = bake_procedural_sky(sun, Vec3::new(1.0, 0.92, 0.8), 2.5, Vec3::splat(0.18));
        let baked = BakedCube::from_packed(&bytes).unwrap();
        let up_irr = eval_sh(&baked.sh, Vec3::Y);
        let down_irr = eval_sh(&baked.sh, Vec3::NEG_Y);
        assert!(up_irr.is_finite() && up_irr.z > 0.1, "up={up_irr:?}");
        assert!(
            up_irr.length() > down_irr.length(),
            "sky hemisphere should exceed ground bounce: up={up_irr:?}, down={down_irr:?}"
        );
        let sun_rad =
            evaluate_physical_sky(sun, sun, Vec3::new(1.0, 0.92, 0.8), 2.5, Vec3::splat(0.18));
        let anti_sun =
            evaluate_physical_sky(-sun, sun, Vec3::new(1.0, 0.92, 0.8), 2.5, Vec3::splat(0.18));
        assert!(sun_rad.length() > anti_sun.length() * 5.0);
    }
}
