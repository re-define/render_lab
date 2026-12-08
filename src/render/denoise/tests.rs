use super::*;
use crate::render::pipeline::modules::RenderModuleKind;

#[test]
fn denoiser_algorithms_expose_metadata_and_motion_contracts() {
    let relax = algorithm(Denoise::Relax);
    assert_eq!(relax.meta().id, "denoise.nrd_relax");
    assert_eq!(relax.meta().module, RenderModuleKind::Denoiser);
    assert_eq!(relax.mode(), Denoise::Relax);
    assert!(Denoise::Relax.uses_temporal_history());
    assert!(Denoise::Relax.filters_indirect());

    let svgf = algorithm(Denoise::Svgf);
    assert_eq!(svgf.meta().id, "denoise.svgf");
    assert!(Denoise::Svgf.uses_temporal_history());
    assert!(!Denoise::Svgf.filters_indirect());

    let spatial = algorithm(Denoise::Spatial);
    assert_eq!(spatial.meta().id, "denoise.spatial_atrous");
    assert!(!Denoise::Spatial.uses_temporal_history());
    assert!(!Denoise::Spatial.filters_indirect());

    let off = algorithm(Denoise::Off);
    assert_eq!(off.meta().id, "denoise.passthrough");
    assert!(!Denoise::Off.uses_temporal_history());
    assert!(!Denoise::Off.filters_indirect());

    let mut shaders = Vec::new();
    relax.prewarm_shaders(&mut shaders);
    assert_eq!(shaders.len(), 11);
}

#[test]
fn settings_decode_supports_relax_svgf_spatial_and_off() -> anyhow::Result<()> {
    for (raw, expected) in [
        (serde_json::json!({}), Denoise::Relax),
        (serde_json::json!({"mode": "relax"}), Denoise::Relax),
        (serde_json::json!({"mode": "svgf"}), Denoise::Svgf),
        (serde_json::json!({"mode": "spatial"}), Denoise::Spatial),
        (serde_json::json!({"mode": "off"}), Denoise::Off),
    ] {
        assert_eq!(decode_settings(&raw)?.mode, expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4, mesh shaders, and RTX hardware"]
fn nrd_relax_reduces_direct_and_gi12_indirect_flicker_vs_svgf() -> anyhow::Result<()> {
    use crate::render::lighting::diffuse_gi::{
        DiffuseGi, DiffuseGiSettings, SETTING as GI_SETTING,
    };

    let measure = |mode: Denoise, gi: DiffuseGi| -> anyhow::Result<(f64, f64, u8, u8)> {
        let mut world = crate::experiments::solstice::scene()?;
        for e in world.entities.values_mut() {
            if e.components.contains_key(SETTING) {
                e.components.insert(
                    SETTING.into(),
                    serde_json::to_value(DenoiserSettings { mode })?,
                );
            }
            if e.components.contains_key(GI_SETTING) {
                e.components.insert(
                    GI_SETTING.into(),
                    serde_json::to_value(DiffuseGiSettings {
                        gi_revision: 0,
                        mode: gi,
                    })?,
                );
            }
            // Freeze wind to isolate pure lighting/GI denoiser temporal stability.
            if let Some(plant) = e
                .components
                .get_mut(crate::render::clusters::plant::PLANT_SETTING)
                && let Some(obj) = plant.as_object_mut()
            {
                obj.insert("wind".into(), serde_json::json!(0.0));
            }
        }
        let mut engine = crate::experiments::open(world)?;
        engine.camera = crate::experiments::solstice::camera(0.0);
        let mut prev: Option<Vec<u8>> = None;
        let mut deltas = Vec::new();
        let mut last_luma_mean = 0.0f64;
        for step in 0..24 {
            assert!(engine.tick(0.0, [320, 180])?);
            let frame = engine
                .wait_frame(std::time::Duration::from_secs(30))
                .expect("denoise benchmark GPU frame")
                .map_err(anyhow::Error::msg)?;
            if step >= 18
                && let Some(old) = &prev
            {
                let mut sum_d = 0.0f64;
                let mut gt5 = 0usize;
                let mut hist = [0usize; 256];
                let mut luma_sum = 0.0f64;
                let px_count = frame.pixels.len() / 4;
                for (a, b) in old.chunks_exact(4).zip(frame.pixels.chunks_exact(4)) {
                    let dr = (i32::from(a[2]) - i32::from(b[2])).unsigned_abs();
                    let dg = (i32::from(a[1]) - i32::from(b[1])).unsigned_abs();
                    let db = (i32::from(a[0]) - i32::from(b[0])).unsigned_abs();
                    let mx = dr.max(dg).max(db).min(255) as usize;
                    hist[mx] += 1;
                    sum_d += f64::from(dr + dg + db) / 3.0;
                    if mx > 5 {
                        gt5 += 1;
                    }
                    luma_sum += (f64::from(b[2]) + f64::from(b[1]) + f64::from(b[0])) / 3.0;
                }
                let p95 = percentile(&hist, px_count, 95);
                let p99 = percentile(&hist, px_count, 99);
                deltas.push((
                    sum_d / px_count as f64,
                    gt5 as f64 * 100.0 / px_count as f64,
                    p95,
                    p99,
                ));
                last_luma_mean = luma_sum / px_count as f64;
            }
            prev = Some(frame.pixels);
        }
        assert!(
            last_luma_mean > 15.0,
            "mode={mode:?} produced overly dark/black frame (mean_luma={last_luma_mean:.2})"
        );
        let n = deltas.len() as f64;
        let mean = deltas.iter().map(|d| d.0).sum::<f64>() / n;
        let gt5 = deltas.iter().map(|d| d.1).sum::<f64>() / n;
        let p95 = deltas.iter().map(|d| d.2).max().unwrap_or(0);
        let p99 = deltas.iter().map(|d| d.3).max().unwrap_or(0);
        Ok((mean, gt5, p95, p99))
    };

    fn percentile(hist: &[usize; 256], total: usize, pct: usize) -> u8 {
        let target = total * pct / 100;
        let mut acc = 0usize;
        for (i, &c) in hist.iter().enumerate() {
            acc += c;
            if acc >= target {
                return i as u8;
            }
        }
        255
    }

    let svgf = measure(Denoise::Svgf, DiffuseGi::Multi)?;
    let svgf_no_gi = measure(Denoise::Svgf, DiffuseGi::Direct)?;
    let relax = measure(Denoise::Relax, DiffuseGi::Multi)?;
    let relax_no_gi = measure(Denoise::Relax, DiffuseGi::Direct)?;
    eprintln!(
        "Solstice stability [320x180]:\n  SVGF  + GI  : mean={:.3}, >5={:.2}%, p95={}, p99={}\n  SVGF  - NoGI: mean={:.3}, >5={:.2}%, p95={}, p99={}\n  ReLAX + GI  : mean={:.3}, >5={:.2}%, p95={}, p99={}\n  ReLAX - NoGI: mean={:.3}, >5={:.2}%, p95={}, p99={}",
        svgf.0,
        svgf.1,
        svgf.2,
        svgf.3,
        svgf_no_gi.0,
        svgf_no_gi.1,
        svgf_no_gi.2,
        svgf_no_gi.3,
        relax.0,
        relax.1,
        relax.2,
        relax.3,
        relax_no_gi.0,
        relax_no_gi.1,
        relax_no_gi.2,
        relax_no_gi.3,
    );
    assert!(
        relax.0 < svgf.0 && relax.1 < svgf.1,
        "NRD ReLAX must reduce steady-state ReSTIR+GI-1.2 flicker vs SVGF: relax={relax:?}, svgf={svgf:?}"
    );
    assert!(
        relax.1 < svgf.1 * 0.65,
        "NRD ReLAX should cut >5/255 jump rate by >=35% vs SVGF: relax={:.2}%, svgf={:.2}%",
        relax.1,
        svgf.1
    );
    Ok(())
}
