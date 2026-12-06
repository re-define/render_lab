//! Generic authoring and inspection helpers for [`PhysicalLimbs`] constraints.
use crate::{
    animation::PhysicalLimbs,
    physics::articulation::{BendRange, LimbDrive},
};
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

const LIMB_NAMES: [&str; 3] = ["arm", "right-leg", "left-leg"];

/// Format a human-readable diagnostic summary of a [`PhysicalLimbs`] configuration.
pub fn describe_physical_limbs(layer: Option<&PhysicalLimbs>) -> String {
    let default = PhysicalLimbs::default();
    let value = layer.unwrap_or(&default);
    let mut lines = vec![format!("Physical limb weight {:.2}", value.weight)];
    for (i, name) in LIMB_NAMES.into_iter().enumerate() {
        let drive = value.drives[i];
        let range = drive.bend.map_or_else(
            || "off".into(),
            |r| format!("{}..{} deg", r.min_degrees, r.max_degrees),
        );
        let bend = value
            .limbs
            .as_ref()
            .and_then(|limbs| limbs[i].flexion_degrees())
            .map_or_else(|| "inactive".into(), |v| format!("{v:.2} deg"));
        lines.push(format!(
            "{name} · solved {bend} · limit {range} · compliance {} m/N · damping {} /s",
            drive.compliance, drive.damping
        ));
    }
    lines.join("\n")
}

/// Edit angular bend limits or compliance/damping drive parameters on one limb (`arm` / `right-leg` / `left-leg`).
pub fn edit_physical_limbs(
    layer: &mut Option<Arc<PhysicalLimbs>>,
    limb: &str,
    args: &[&str],
) -> Result<()> {
    let i = LIMB_NAMES
        .iter()
        .position(|name| *name == limb)
        .context("choose arm, right-leg or left-leg")?;
    let mut drive = layer
        .as_ref()
        .map_or_else(LimbDrive::default, |v| v.drives[i]);
    match args {
        ["limit", "off"] => drive.bend = None,
        ["limit", min, max] => {
            drive.bend = Some(BendRange {
                min_degrees: min.parse()?,
                max_degrees: max.parse()?,
            })
        }
        ["drive", compliance, damping] => {
            drive.compliance = compliance.parse()?;
            drive.damping = damping.parse()?;
        }
        _ => {
            anyhow::bail!("contact limbs LIMB limit MIN MAX | limit off | drive COMPLIANCE DAMPING")
        }
    }
    drive.validate()?;
    let current = Arc::make_mut(layer.get_or_insert_with(Default::default));
    current.drives[i] = drive;
    if !current.active() && current.is_default_profile() {
        *layer = None;
    }
    Ok(())
}

/// Toggle or blend the overall [`PhysicalLimbs`] weight (`"on"`, `"off"`, or `0.0..=1.0`).
pub fn configure_physical_limbs(layer: &mut Option<Arc<PhysicalLimbs>>, arg: &str) -> Result<()> {
    let weight = match arg {
        "off" => 0.,
        "on" => 1.,
        other => other.parse()?,
    };
    ensure!(
        (0.0..=1.0).contains(&weight),
        "limb blend weight must be in 0..=1"
    );
    if let Some(current) = layer {
        let state = Arc::make_mut(current);
        state.weight = weight;
        if weight == 0. {
            state.reset();
            if state.is_default_profile() {
                *layer = None;
            }
        }
    } else if weight > 0. {
        *layer = Some(Arc::new(PhysicalLimbs {
            weight,
            ..Default::default()
        }));
    }
    Ok(())
}
