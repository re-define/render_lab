//! UAF (`AnimNext`) `PoseGraph` (`TraitStack`) asset schema and compiler into flat `PoseProgram` IR.
use super::{
    data_interface::{MoverDataInterface, ParamValue, ParameterBag},
    traits::{BaseTrait, BlendSample1D, StackedTrait},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, ops::Range};

/// Declarative UAF `TraitStack` asset (`base` generator + ordered `StackedTrait` decorators).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoseGraph {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, ParamValue>,
    pub base: BaseTrait,
    #[serde(default)]
    pub traits: Vec<StackedTrait>,
}

#[derive(Clone, Debug)]
pub struct CompiledSample1D {
    pub frames: Range<usize>,
    pub position: f32,
    pub speed: f32,
}

#[derive(Clone, Debug)]
pub enum LayerSource {
    Clip {
        frames: Range<usize>,
        speed: f32,
    },
    BlendSpace1D {
        parameter: String,
        samples: Vec<CompiledSample1D>,
    },
}

#[derive(Clone, Debug)]
pub struct RotationLayer {
    pub source: LayerSource,
    pub channels: Vec<(usize, f32)>,
    pub weight_param: Option<String>,
    pub sync_group: Option<String>,
    window: Option<[f32; 4]>,
}

impl RotationLayer {
    pub fn envelope(&self, seconds: f64) -> f32 {
        let Some([start, full, release, end]) = self.window else {
            return 1.;
        };
        let t = seconds as f32;
        if t < start || t >= end {
            return 0.;
        }
        let weight = if t < full {
            (t - start) / (full - start)
        } else if t > release {
            (end - t) / (end - release)
        } else {
            return 1.;
        };
        weight * weight * (3. - 2. * weight)
    }

    pub fn resolve_weight(
        &self,
        seconds: f64,
        params: &ParameterBag,
        defaults: &BTreeMap<String, ParamValue>,
        mover: &MoverDataInterface,
    ) -> f32 {
        let env = self.envelope(seconds);
        if env == 0. {
            return 0.;
        }
        let param_scale = match &self.weight_param {
            None => 1.,
            Some(name) => params
                .float(name, defaults)
                .or_else(|| mover.builtin_float(name))
                .unwrap_or(1.)
                .clamp(0., 1.),
        };
        env * param_scale
    }
}

#[derive(Clone, Debug)]
pub struct AdditiveLayer {
    pub frames: Range<usize>,
    pub reference_frame: usize,
    pub speed: f32,
    pub weight: f32,
    pub weight_param: Option<String>,
    pub sync_group: Option<String>,
    /// Pre-validated `(channel_index, mask_weight)` pairs.
    pub channels: Vec<(usize, f32)>,
}

#[derive(Clone, Debug)]
pub enum Operation {
    /// Replace base channels from a clip or 1D BlendSpace (`BaseTrait::ClipPlayer` / `BlendSpace1D`).
    BaseOverride(RotationLayer),
    /// Adjacent local-space rotation overlays fused to share one sparse subtree FK refresh.
    Blend(Vec<RotationLayer>),
    /// Local-space additive delta (`ETraitMode::Additive`).
    Additive(AdditiveLayer),
    /// Dynamic UAF runtime injection slot (`AnimNextInjectionSite`).
    InjectionSite {
        slot: String,
    },
    /// C1-continuous inertialization pass.
    Inertialize,
    PhysicalLimbs,
    FootPlacement,
    HandIk,
}

#[derive(Debug)]
pub struct PoseProgram {
    pub(super) ops: Vec<Operation>,
    pub(super) defaults: BTreeMap<String, ParamValue>,
    pub(super) uses_clips: bool,
}

impl PoseProgram {
    pub fn operations(&self) -> &[Operation] {
        &self.ops
    }

    pub fn uses_clips(&self) -> bool {
        self.uses_clips
    }
}

pub(super) fn find_clip(clips: &[(Range<usize>, String)], name: &str) -> Result<Range<usize>> {
    let frames = clips
        .iter()
        .find(|(_, id)| id == name)
        .with_context(|| format!("unknown animation clip {name}"))?
        .0
        .clone();
    ensure!(!frames.is_empty(), "empty clip {name}");
    Ok(frames)
}

pub(super) fn compile_mask(
    mask: &BTreeMap<String, f32>,
    weight: f32,
    channels: &[String],
    allow_empty_as_full: bool,
) -> Result<Vec<(usize, f32)>> {
    ensure!(
        (0.0..=1.).contains(&weight),
        "invalid layer weight {weight}"
    );
    if mask.is_empty() {
        ensure!(allow_empty_as_full, "empty channel mask");
        if weight == 0. {
            return Ok(Vec::new());
        }
        return Ok((0..channels.len()).map(|i| (i, weight)).collect());
    }
    let mut bound = Vec::with_capacity(mask.len());
    for (bone, w) in mask {
        ensure!((0.0..=1.).contains(w), "invalid mask weight for {bone}");
        let i = channels
            .iter()
            .position(|c| c == bone)
            .with_context(|| format!("unknown mask channel {bone}"))?;
        if weight * w > 0. {
            bound.push((i, weight * w));
        }
    }
    Ok(bound)
}

fn validate_window(window: Option<[f32; 4]>) -> Result<()> {
    if let Some(times) = window {
        ensure!(
            times.iter().all(|v| v.is_finite() && *v >= 0.)
                && times.windows(2).all(|p| p[0] <= p[1])
                && times[0] < times[3],
            "invalid blend window"
        );
    }
    Ok(())
}

fn compile_samples_1d(
    samples: &[BlendSample1D],
    clips: &[(Range<usize>, String)],
) -> Result<Vec<CompiledSample1D>> {
    ensure!(
        !samples.is_empty(),
        "blend space requires at least one sample"
    );
    let mut compiled = Vec::with_capacity(samples.len());
    for s in samples {
        ensure!(
            s.position.is_finite() && s.speed.is_finite() && (0.0..=16.).contains(&s.speed),
            "invalid blend space sample"
        );
        compiled.push(CompiledSample1D {
            frames: find_clip(clips, &s.clip)?,
            position: s.position,
            speed: s.speed,
        });
    }
    compiled.sort_by(|a, b| a.position.total_cmp(&b.position));
    ensure!(
        compiled
            .windows(2)
            .all(|pair| (pair[1].position - pair[0].position) > 1e-6),
        "blend space has duplicate sample coordinates"
    );
    Ok(compiled)
}

impl PoseGraph {
    /// Compile a UAF `TraitStack` (`base` + `traits`) into a validated `PoseProgram` with fused blend runs.
    pub fn compile(
        &self,
        channels: &[String],
        clips: &[(Range<usize>, String)],
    ) -> Result<PoseProgram> {
        ensure!(
            self.traits.len() <= 256,
            "pose graph exceeds maximum of 256 stacked traits"
        );
        for val in self.parameters.values() {
            val.validate()?;
        }

        let mut ops: Vec<Operation> = Vec::new();
        let mut uses_clips = false;
        let mut has_inertialize = false;
        let mut has_limbs = false;
        let mut has_feet = false;
        let mut has_hand = false;

        let push_op = |ops: &mut Vec<Operation>, op: Operation| match (ops.last_mut(), op) {
            (Some(Operation::Blend(existing)), Operation::Blend(layers)) => {
                existing.extend(layers);
            }
            (_, op) => ops.push(op),
        };

        match &self.base {
            BaseTrait::InputPose => {}
            BaseTrait::ClipPlayer {
                clip,
                speed,
                sync_group,
            } => {
                ensure!(
                    speed.is_finite() && (0.0..=16.).contains(speed),
                    "invalid base clip speed"
                );
                let frames = find_clip(clips, clip)?;
                uses_clips = true;
                push_op(
                    &mut ops,
                    Operation::BaseOverride(RotationLayer {
                        source: LayerSource::Clip {
                            frames,
                            speed: *speed,
                        },
                        channels: (0..channels.len()).map(|i| (i, 1.0)).collect(),
                        weight_param: None,
                        sync_group: sync_group.clone(),
                        window: None,
                    }),
                );
            }
            BaseTrait::BlendSpace1D {
                parameter,
                samples,
                sync_group,
            } => {
                let compiled = compile_samples_1d(samples, clips)?;
                uses_clips = true;
                push_op(
                    &mut ops,
                    Operation::BaseOverride(RotationLayer {
                        source: LayerSource::BlendSpace1D {
                            parameter: parameter.clone(),
                            samples: compiled,
                        },
                        channels: (0..channels.len()).map(|i| (i, 1.0)).collect(),
                        weight_param: None,
                        sync_group: sync_group.clone(),
                        window: None,
                    }),
                );
            }
        }

        for tr in &self.traits {
            match tr {
                StackedTrait::MaskedOverlay {
                    clip,
                    speed,
                    weight,
                    weight_param,
                    sync_group,
                    window,
                    mask,
                } => {
                    ensure!(
                        speed.is_finite() && (0.0..=16.).contains(speed),
                        "invalid overlay clip speed"
                    );
                    validate_window(*window)?;
                    let frames = find_clip(clips, clip)?;
                    let bound = compile_mask(mask, *weight, channels, false)?;
                    if !bound.is_empty() {
                        uses_clips = true;
                        push_op(
                            &mut ops,
                            Operation::Blend(vec![RotationLayer {
                                source: LayerSource::Clip {
                                    frames,
                                    speed: *speed,
                                },
                                channels: bound,
                                weight_param: weight_param.clone(),
                                sync_group: sync_group.clone(),
                                window: *window,
                            }]),
                        );
                    }
                }
                StackedTrait::BlendSpaceOverlay {
                    parameter,
                    samples,
                    weight,
                    weight_param,
                    sync_group,
                    mask,
                } => {
                    let compiled = compile_samples_1d(samples, clips)?;
                    let bound = compile_mask(mask, *weight, channels, false)?;
                    if !bound.is_empty() {
                        uses_clips = true;
                        push_op(
                            &mut ops,
                            Operation::Blend(vec![RotationLayer {
                                source: LayerSource::BlendSpace1D {
                                    parameter: parameter.clone(),
                                    samples: compiled,
                                },
                                channels: bound,
                                weight_param: weight_param.clone(),
                                sync_group: sync_group.clone(),
                                window: None,
                            }]),
                        );
                    }
                }
                StackedTrait::AdditiveLayer {
                    clip,
                    reference_frame,
                    speed,
                    weight,
                    weight_param,
                    sync_group,
                    mask,
                } => {
                    ensure!(
                        speed.is_finite() && (0.0..=16.).contains(speed),
                        "invalid additive clip speed"
                    );
                    let frames = find_clip(clips, clip)?;
                    ensure!(
                        *reference_frame < frames.len(),
                        "additive reference_frame out of bounds"
                    );
                    let bound = compile_mask(mask, 1.0, channels, true)?;
                    ensure!((0.0..=1.).contains(weight), "invalid additive weight");
                    if *weight > 0. && !bound.is_empty() {
                        uses_clips = true;
                        push_op(
                            &mut ops,
                            Operation::Additive(AdditiveLayer {
                                frames,
                                reference_frame: *reference_frame,
                                speed: *speed,
                                weight: *weight,
                                weight_param: weight_param.clone(),
                                sync_group: sync_group.clone(),
                                channels: bound,
                            }),
                        );
                    }
                }
                StackedTrait::InjectionSite { slot } => {
                    ensure!(!slot.is_empty(), "empty injection slot name");
                    push_op(&mut ops, Operation::InjectionSite { slot: slot.clone() });
                }
                StackedTrait::Inertialize => {
                    ensure!(!has_inertialize, "duplicate inertialize trait");
                    has_inertialize = true;
                    push_op(&mut ops, Operation::Inertialize);
                }
                StackedTrait::PhysicalLimbs => {
                    ensure!(!has_limbs, "physical limbs have two writers");
                    has_limbs = true;
                    push_op(&mut ops, Operation::PhysicalLimbs);
                }
                StackedTrait::FootPlacement => {
                    ensure!(!has_feet, "foot placement has two writers");
                    has_feet = true;
                    push_op(&mut ops, Operation::FootPlacement);
                }
                StackedTrait::HandIk => {
                    ensure!(!has_hand, "hand IK has two writers");
                    has_hand = true;
                    push_op(&mut ops, Operation::HandIk);
                }
            }
        }

        Ok(PoseProgram {
            ops,
            defaults: self.parameters.clone(),
            uses_clips,
        })
    }
}
