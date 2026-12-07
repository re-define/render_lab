//! Main-thread audio mixer with pluggable backends, mix buses, 3D spatialization, and queued events.
mod clip;
use anyhow::{Context, Result, ensure};
pub use clip::AudioClip;
use glam::Vec3;
use rodio::{
    OutputStream, OutputStreamBuilder, Sink, Source,
    mixer::{self, Mixer, MixerSource},
};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

const AUDIO_FILE: &str = include_str!("../config/audio.json");

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MixerSettings {
    max_voices: usize,
    initial_volume: f32,
}

pub type VoiceId = u64;

/// Logical mix bus controlling relative loudness groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MixBus {
    Master,
    Sfx,
    Ambience,
    Music,
}

impl MixBus {
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "master" => Ok(Self::Master),
            "sfx" => Ok(Self::Sfx),
            "ambience" | "ambient" => Ok(Self::Ambience),
            "music" => Ok(Self::Music),
            _ => anyhow::bail!("expected mix bus master, sfx, ambience, or music"),
        }
    }
}

/// 3D listener frame synchronized with the active camera or avatar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioListener {
    pub position: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
}

impl Default for AudioListener {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
        }
    }
}

impl AudioListener {
    pub fn right(self) -> Vec3 {
        let f = self.forward.normalize_or_zero();
        let u = self.up.normalize_or_zero();
        let r = f.cross(u);
        if r.length_squared() > 1e-6 {
            r.normalize()
        } else {
            Vec3::X
        }
    }
}

/// 3D point emitter with inverse-distance rolloff and stereo panning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioEmitter {
    pub position: Vec3,
    pub min_distance: f32,
    pub max_distance: f32,
    pub bus: MixBus,
    pub gain: f32,
}

impl AudioEmitter {
    pub fn new(position: Vec3) -> Self {
        Self {
            position,
            min_distance: 1.0,
            max_distance: 48.0,
            bus: MixBus::Sfx,
            gain: 1.0,
        }
    }

    /// Compute `(attenuation_gain, stereo_pan)` relative to `listener`.
    /// `stereo_pan` lies in `[-1.0, 1.0]` (left to right).
    pub fn spatialize(self, listener: AudioListener) -> (f32, f32) {
        let offset = self.position - listener.position;
        let dist = offset.length();
        let min_d = self.min_distance.max(0.05);
        let max_d = self.max_distance.max(min_d + 0.05);
        let attenuation = if dist <= min_d {
            1.0
        } else if dist >= max_d {
            0.0
        } else {
            let linear_fade = 1.0 - (dist - min_d) / (max_d - min_d);
            let inverse = min_d / dist;
            (inverse * linear_fade).clamp(0.0, 1.0)
        };
        let pan = if dist > 1e-4 {
            offset
                .normalize_or_zero()
                .dot(listener.right())
                .clamp(-1.0, 1.0)
        } else {
            0.0
        };
        (attenuation, pan)
    }
}

/// Decoupled audio command enqueued by simulation systems and flushed on the main thread.
#[derive(Clone)]
pub enum AudioEvent {
    Play {
        clip: AudioClip,
        bus: MixBus,
        gain: f32,
    },
    PlaySpatial {
        clip: AudioClip,
        emitter: AudioEmitter,
    },
    Stop(VoiceId),
    StopAll,
    SetBusVolume {
        bus: MixBus,
        volume: f32,
    },
}

/// Thread-safe audio command queue that simulation systems can push to from worker threads.
/// Drained onto the main-thread [`Audio`] mixer during [`Audio::update`].
#[derive(Clone, Default)]
pub struct AudioCommandQueue(Arc<std::sync::Mutex<VecDeque<AudioEvent>>>);

impl AudioCommandQueue {
    pub fn push(&self, event: AudioEvent) {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(event);
    }

    pub fn drain_into(&self, dst: &mut VecDeque<AudioEvent>) {
        let mut queue = self.0.lock().unwrap_or_else(|e| e.into_inner());
        dst.append(&mut queue);
    }
}

/// Abstract audio output backend (hardware device, in-memory test mixer, or silent null device).
pub trait AudioBackend {
    fn description(&self) -> String;
    fn play_voice(
        &mut self,
        id: VoiceId,
        clip: &AudioClip,
        gain: f32,
        pan: f32,
        spatial: bool,
        paused: bool,
    ) -> Result<()>;
    fn set_voice_gain(&mut self, id: VoiceId, gain: f32);
    fn set_voice_pan(&mut self, id: VoiceId, pan: f32);
    fn set_voice_paused(&mut self, id: VoiceId, paused: bool);
    fn stop_voice(&mut self, id: VoiceId);
    fn stop_all(&mut self);
    fn is_voice_active(&self, id: VoiceId) -> bool;
    /// Prune finished voice handles from backend storage to prevent unbounded map growth.
    fn retire_finished(&mut self) {}
    fn poll_interrupted(&mut self) -> bool {
        false
    }
}

/// Live equal-power stereo panning adapter over any mono or stereo Rodio source.
struct StereoPanSource<S> {
    inner: S,
    pan: Arc<AtomicU32>,
    source_channels: u16,
    sample_rate: u32,
    pending_right: Option<f32>,
}

impl<S: Source<Item = f32>> StereoPanSource<S> {
    fn new(inner: S, pan: Arc<AtomicU32>) -> Self {
        let source_channels = inner.channels().max(1);
        let sample_rate = inner.sample_rate();
        Self {
            inner,
            pan,
            source_channels,
            sample_rate,
            pending_right: None,
        }
    }

    fn channel_gains(&self) -> (f32, f32) {
        let pan = f32::from_bits(self.pan.load(Ordering::Relaxed)).clamp(-1.0, 1.0);
        let angle = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
        (angle.cos(), angle.sin())
    }
}

impl<S: Source<Item = f32>> Iterator for StereoPanSource<S> {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(right) = self.pending_right.take() {
            return Some(right);
        }
        let (left_gain, right_gain) = self.channel_gains();
        if self.source_channels == 1 {
            let sample = self.inner.next()?;
            self.pending_right = Some(sample * right_gain);
            Some(sample * left_gain)
        } else {
            let l = self.inner.next()?;
            let r = self.inner.next().unwrap_or(l);
            self.pending_right = Some(r * right_gain);
            Some(l * left_gain)
        }
    }
}

impl<S: Source<Item = f32>> Source for StereoPanSource<S> {
    fn current_span_len(&self) -> Option<usize> {
        self.inner.current_span_len()
    }

    fn channels(&self) -> u16 {
        2
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn total_duration(&self) -> Option<Duration> {
        self.inner.total_duration()
    }
}

struct RodioVoice {
    sink: Sink,
    pan: Arc<AtomicU32>,
}

fn spawn_rodio_voice(
    mixer: &Mixer,
    clip: &AudioClip,
    gain: f32,
    pan: f32,
    spatial: bool,
    paused: bool,
) -> RodioVoice {
    let (sink, queue) = Sink::new();
    sink.set_volume(gain.max(0.0));
    if paused {
        sink.pause();
    }
    let pan_bits = Arc::new(AtomicU32::new(pan.clamp(-1.0, 1.0).to_bits()));
    if spatial || pan.abs() > 1e-4 {
        sink.append(StereoPanSource::new(clip.0.clone(), pan_bits.clone()));
    } else {
        sink.append(clip.0.clone());
    }
    mixer.add(queue);
    RodioVoice {
        sink,
        pan: pan_bits,
    }
}

/// Hardware device backend powered by Rodio.
pub struct RodioBackend {
    stream: OutputStream,
    lost: Arc<AtomicBool>,
    voices: BTreeMap<VoiceId, RodioVoice>,
}

impl RodioBackend {
    pub fn open() -> Result<Self> {
        let lost = Arc::new(AtomicBool::new(false));
        let signal = lost.clone();
        let mut stream = OutputStreamBuilder::from_default_device()
            .context("select default audio output")?
            .with_error_callback(move |_| signal.store(true, Ordering::Release))
            .open_stream_or_fallback()
            .context("open audio stream")?;
        stream.log_on_drop(false);
        Ok(Self {
            stream,
            lost,
            voices: BTreeMap::new(),
        })
    }
}

impl AudioBackend for RodioBackend {
    fn description(&self) -> String {
        format!(
            "{} Hz, {} ch",
            self.stream.config().sample_rate(),
            self.stream.config().channel_count()
        )
    }

    fn play_voice(
        &mut self,
        id: VoiceId,
        clip: &AudioClip,
        gain: f32,
        pan: f32,
        spatial: bool,
        paused: bool,
    ) -> Result<()> {
        let voice = spawn_rodio_voice(
            self.stream.mixer(),
            clip,
            gain,
            pan,
            spatial || pan.abs() > 1e-4,
            paused,
        );
        self.voices.insert(id, voice);
        Ok(())
    }

    fn set_voice_gain(&mut self, id: VoiceId, gain: f32) {
        if let Some(v) = self.voices.get(&id) {
            v.sink.set_volume(gain.max(0.0));
        }
    }

    fn set_voice_pan(&mut self, id: VoiceId, pan: f32) {
        if let Some(v) = self.voices.get(&id) {
            v.pan
                .store(pan.clamp(-1.0, 1.0).to_bits(), Ordering::Relaxed);
        }
    }

    fn set_voice_paused(&mut self, id: VoiceId, paused: bool) {
        if let Some(v) = self.voices.get(&id) {
            if paused {
                v.sink.pause();
            } else {
                v.sink.play();
            }
        }
    }

    fn stop_voice(&mut self, id: VoiceId) {
        if let Some(v) = self.voices.remove(&id) {
            v.sink.stop();
        }
    }

    fn stop_all(&mut self) {
        self.voices.clear();
    }

    fn is_voice_active(&self, id: VoiceId) -> bool {
        self.voices.get(&id).is_some_and(|v| !v.sink.empty())
    }

    fn retire_finished(&mut self) {
        self.voices.retain(|_, v| !v.sink.empty());
    }

    fn poll_interrupted(&mut self) -> bool {
        self.lost.load(Ordering::Acquire)
    }
}

/// Deterministic in-memory Rodio mixer backend suitable for tests and offline audio capture.
pub struct MemoryAudioBackend {
    mixer: Mixer,
    voices: BTreeMap<VoiceId, RodioVoice>,
    spatial_stereo: bool,
}

impl MemoryAudioBackend {
    pub fn new(channels: u16, sample_rate: u32) -> (Self, MixerSource) {
        let (mixer, output) = mixer::mixer(channels, sample_rate);
        (
            Self {
                mixer,
                voices: BTreeMap::new(),
                spatial_stereo: channels >= 2,
            },
            output,
        )
    }
}

impl AudioBackend for MemoryAudioBackend {
    fn description(&self) -> String {
        "memory".into()
    }

    fn play_voice(
        &mut self,
        id: VoiceId,
        clip: &AudioClip,
        gain: f32,
        pan: f32,
        spatial: bool,
        paused: bool,
    ) -> Result<()> {
        let voice = spawn_rodio_voice(
            &self.mixer,
            clip,
            gain,
            pan,
            self.spatial_stereo && (spatial || pan.abs() > 1e-4),
            paused,
        );
        self.voices.insert(id, voice);
        Ok(())
    }

    fn set_voice_gain(&mut self, id: VoiceId, gain: f32) {
        if let Some(v) = self.voices.get(&id) {
            v.sink.set_volume(gain.max(0.0));
        }
    }

    fn set_voice_pan(&mut self, id: VoiceId, pan: f32) {
        if let Some(v) = self.voices.get(&id) {
            v.pan
                .store(pan.clamp(-1.0, 1.0).to_bits(), Ordering::Relaxed);
        }
    }

    fn set_voice_paused(&mut self, id: VoiceId, paused: bool) {
        if let Some(v) = self.voices.get(&id) {
            if paused {
                v.sink.pause();
            } else {
                v.sink.play();
            }
        }
    }

    fn stop_voice(&mut self, id: VoiceId) {
        if let Some(v) = self.voices.remove(&id) {
            v.sink.stop();
        }
    }

    fn stop_all(&mut self) {
        self.voices.clear();
    }

    fn is_voice_active(&self, id: VoiceId) -> bool {
        self.voices.get(&id).is_some_and(|v| !v.sink.empty())
    }

    fn retire_finished(&mut self) {
        self.voices.retain(|_, v| !v.sink.empty());
    }
}

struct NullVoice {
    remaining: Duration,
    started: Option<Instant>,
    gain: f32,
    pan: f32,
}

impl NullVoice {
    fn is_active(&self) -> bool {
        match self.started {
            Some(since) => since.elapsed() < self.remaining,
            None => !self.remaining.is_zero(),
        }
    }
}

/// Silent headless backend that tracks voice lifetimes without touching OS audio devices.
#[derive(Default)]
pub struct NullAudioBackend {
    voices: BTreeMap<VoiceId, NullVoice>,
}

impl AudioBackend for NullAudioBackend {
    fn description(&self) -> String {
        "null (headless)".into()
    }

    fn play_voice(
        &mut self,
        id: VoiceId,
        clip: &AudioClip,
        gain: f32,
        pan: f32,
        _spatial: bool,
        paused: bool,
    ) -> Result<()> {
        let remaining = clip
            .0
            .total_duration()
            .unwrap_or_else(|| Duration::from_millis(250));
        self.voices.insert(
            id,
            NullVoice {
                remaining,
                started: (!paused).then(Instant::now),
                gain: gain.max(0.0),
                pan: pan.clamp(-1.0, 1.0),
            },
        );
        Ok(())
    }

    fn set_voice_gain(&mut self, id: VoiceId, gain: f32) {
        if let Some(v) = self.voices.get_mut(&id) {
            v.gain = gain.max(0.0);
        }
    }

    fn set_voice_pan(&mut self, id: VoiceId, pan: f32) {
        if let Some(v) = self.voices.get_mut(&id) {
            v.pan = pan.clamp(-1.0, 1.0);
        }
    }

    fn set_voice_paused(&mut self, id: VoiceId, paused: bool) {
        if let Some(v) = self.voices.get_mut(&id) {
            if paused {
                if let Some(since) = v.started.take() {
                    v.remaining = v.remaining.saturating_sub(since.elapsed());
                }
            } else if v.started.is_none() {
                v.started = Some(Instant::now());
            }
        }
    }

    fn stop_voice(&mut self, id: VoiceId) {
        self.voices.remove(&id);
    }

    fn stop_all(&mut self) {
        self.voices.clear();
    }

    fn is_voice_active(&self, id: VoiceId) -> bool {
        self.voices.get(&id).is_some_and(NullVoice::is_active)
    }

    fn retire_finished(&mut self) {
        self.voices.retain(|_, v| v.is_active());
    }
}

#[derive(Clone, Copy)]
pub(crate) struct VoiceState {
    bus: MixBus,
    base_gain: f32,
    emitter: Option<AudioEmitter>,
    last_gain: f32,
    last_pan: f32,
}

pub struct Audio {
    max_voices: usize,
    pub(crate) voices: BTreeMap<VoiceId, VoiceState>,
    backend: Option<Box<dyn AudioBackend>>,
    next_id: VoiceId,
    bus_volumes: BTreeMap<MixBus, f32>,
    listener: AudioListener,
    events: VecDeque<AudioEvent>,
    shared_queue: AudioCommandQueue,
    paused: bool,
    scene_cues: bool,
    last_error: Option<String>,
}

impl Default for Audio {
    fn default() -> Self {
        Self::from_settings(serde_json::from_str(AUDIO_FILE).expect("built-in audio.json"))
    }
}

impl Audio {
    /// Apply deployment settings without opening an output device.
    pub fn configured() -> Result<Self> {
        let cfg: MixerSettings = crate::config::module("audio.json", AUDIO_FILE)?;
        ensure!(
            cfg.max_voices > 0 && (0.0..=1.0).contains(&cfg.initial_volume),
            "audio.json needs positive max_voices and initial_volume in 0..=1"
        );
        Ok(Self::from_settings(cfg))
    }

    /// Create a silent headless mixer that never opens hardware audio devices.
    pub fn null() -> Self {
        Self::with_backend(Box::new(NullAudioBackend::default()))
    }

    /// Create an audio mixer backed by a custom [`AudioBackend`].
    pub fn with_backend(backend: Box<dyn AudioBackend>) -> Self {
        Self {
            backend: Some(backend),
            ..Self::default()
        }
    }

    /// Create an in-memory mixer suitable for deterministic testing or audio capture.
    pub fn in_memory(channels: u16, sample_rate: u32) -> (Self, MixerSource) {
        let (backend, output) = MemoryAudioBackend::new(channels, sample_rate);
        (Self::with_backend(Box::new(backend)), output)
    }

    fn from_settings(cfg: MixerSettings) -> Self {
        let mut bus_volumes = BTreeMap::new();
        bus_volumes.insert(MixBus::Master, cfg.initial_volume);
        bus_volumes.insert(MixBus::Sfx, 1.0);
        bus_volumes.insert(MixBus::Ambience, 1.0);
        bus_volumes.insert(MixBus::Music, 1.0);
        Self {
            max_voices: cfg.max_voices,
            voices: BTreeMap::new(),
            backend: None,
            next_id: 1,
            bus_volumes,
            listener: AudioListener::default(),
            events: VecDeque::new(),
            shared_queue: AudioCommandQueue::default(),
            paused: false,
            scene_cues: false,
            last_error: None,
        }
    }

    pub fn set_scene_cues(&mut self, enabled: bool) {
        self.scene_cues = enabled;
    }

    pub fn listener(&self) -> AudioListener {
        self.listener
    }

    /// Update the 3D listener frame and refresh attenuation and stereo panning on live 3D voices.
    pub fn set_listener(&mut self, listener: AudioListener) {
        self.listener = listener;
        self.refresh_voice_mix();
    }

    pub fn bus_volume(&self, bus: MixBus) -> f32 {
        self.bus_volumes.get(&bus).copied().unwrap_or(1.0)
    }

    pub fn set_bus_volume(&mut self, bus: MixBus, value: f32) -> Result<()> {
        ensure!(
            (0.0..=1.0).contains(&value),
            "audio bus volume must be in 0..=1"
        );
        self.bus_volumes.insert(bus, value);
        self.refresh_voice_mix();
        Ok(())
    }

    /// Obtain a cloneable `Send + Sync` command queue for simulation worker threads.
    pub fn command_queue(&self) -> AudioCommandQueue {
        self.shared_queue.clone()
    }

    /// Enqueue an asynchronous audio event to be processed during [`Audio::update`].
    pub fn enqueue_event(&mut self, event: AudioEvent) {
        self.events.push_back(event);
    }

    fn compute_voice_mix(&self, state: VoiceState) -> (f32, f32) {
        let master = self.bus_volume(MixBus::Master);
        let bus_gain = if state.bus == MixBus::Master {
            1.0
        } else {
            self.bus_volume(state.bus)
        };
        let (atten, pan) = state
            .emitter
            .map_or((1.0, 0.0), |emitter| emitter.spatialize(self.listener));
        ((master * bus_gain * state.base_gain * atten).max(0.0), pan)
    }

    fn refresh_voice_mix(&mut self) {
        if self.voices.is_empty() {
            return;
        }
        let updates: Vec<(VoiceId, f32, f32)> = self
            .voices
            .iter()
            .map(|(&id, &state)| {
                let (gain, pan) = self.compute_voice_mix(state);
                (id, gain, pan)
            })
            .collect();
        for (id, gain, pan) in updates {
            if let Some(state) = self.voices.get_mut(&id) {
                state.last_gain = gain;
                state.last_pan = pan;
            }
            if let Some(backend) = self.backend.as_deref_mut() {
                backend.set_voice_gain(id, gain);
                backend.set_voice_pan(id, pan);
            }
        }
    }

    fn ensure_backend(&mut self) -> &mut dyn AudioBackend {
        if self.backend.is_none() {
            match RodioBackend::open() {
                Ok(backend) => {
                    self.last_error = None;
                    self.backend = Some(Box::new(backend));
                }
                Err(error) => {
                    self.last_error = Some(format!("audio fallback to null device ({error:#})"));
                    self.backend = Some(Box::new(NullAudioBackend::default()));
                }
            }
        }
        self.backend.as_deref_mut().expect("backend initialized")
    }

    fn retire_finished(&mut self) {
        let interrupted = self
            .backend
            .as_deref_mut()
            .is_some_and(AudioBackend::poll_interrupted);
        if interrupted {
            self.stop_all();
            self.backend = None;
            self.last_error = Some("audio output interrupted, try audio play again".into());
        } else if let Some(backend) = self.backend.as_deref_mut() {
            backend.retire_finished();
            self.voices.retain(|&id, _| backend.is_voice_active(id));
        }
    }

    /// Retire finished voices, recover from interrupted devices, and flush queued audio events.
    pub fn update(&mut self) {
        self.retire_finished();
        self.shared_queue.drain_into(&mut self.events);
        while let Some(event) = self.events.pop_front() {
            let outcome = match event {
                AudioEvent::Play { clip, bus, gain } => {
                    self.play_internal(&clip, bus, gain, None).map(|_| ())
                }
                AudioEvent::PlaySpatial { clip, emitter } => {
                    self.play_spatial(&clip, emitter).map(|_| ())
                }
                AudioEvent::Stop(id) => self.stop(id),
                AudioEvent::StopAll => {
                    self.stop_all();
                    Ok(())
                }
                AudioEvent::SetBusVolume { bus, volume } => self.set_bus_volume(bus, volume),
            };
            if let Err(err) = outcome {
                self.last_error = Some(format!("{err:#}"));
            }
        }
    }

    pub fn play(&mut self, clip: &AudioClip) -> Result<VoiceId> {
        self.play_on_bus(clip, MixBus::Sfx)
    }

    pub fn play_on_bus(&mut self, clip: &AudioClip, bus: MixBus) -> Result<VoiceId> {
        self.play_internal(clip, bus, 1.0, None)
    }

    pub fn play_spatial(&mut self, clip: &AudioClip, emitter: AudioEmitter) -> Result<VoiceId> {
        ensure!(
            emitter.position.is_finite()
                && emitter.min_distance.is_finite()
                && emitter.max_distance.is_finite()
                && emitter.gain.is_finite()
                && emitter.gain >= 0.0,
            "invalid spatial audio emitter"
        );
        self.play_internal(clip, emitter.bus, emitter.gain, Some(emitter))
    }

    fn play_internal(
        &mut self,
        clip: &AudioClip,
        bus: MixBus,
        base_gain: f32,
        emitter: Option<AudioEmitter>,
    ) -> Result<VoiceId> {
        self.retire_finished();
        ensure!(
            self.voices.len() < self.max_voices,
            "all {} audio voices are in use",
            self.max_voices
        );
        let id = self.next_id;
        self.next_id = id.checked_add(1).context("voice ID exhausted")?;
        let mut state = VoiceState {
            bus,
            base_gain: base_gain.max(0.0),
            emitter,
            last_gain: 0.0,
            last_pan: 0.0,
        };
        let (gain, pan) = self.compute_voice_mix(state);
        state.last_gain = gain;
        state.last_pan = pan;
        let paused = self.paused;
        let spatial = emitter.is_some();
        self.ensure_backend()
            .play_voice(id, clip, gain, pan, spatial, paused)?;
        self.voices.insert(id, state);
        Ok(id)
    }

    /// Feedback for an already committed action. No side effects in unattended runs.
    pub(crate) fn scene_impact(&mut self) -> Result<Option<VoiceId>> {
        if self.scene_cues {
            self.play(AudioClip::impact()).map(Some)
        } else {
            Ok(None)
        }
    }

    pub fn set_volume(&mut self, value: f32) -> Result<()> {
        ensure!((0. ..=1.).contains(&value), "audio volume must be in 0..=1");
        self.set_bus_volume(MixBus::Master, value)
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        if let Some(backend) = self.backend.as_deref_mut() {
            for &id in self.voices.keys() {
                backend.set_voice_paused(id, paused);
            }
        }
    }

    pub fn stop(&mut self, id: VoiceId) -> Result<()> {
        self.retire_finished();
        self.voices
            .remove(&id)
            .with_context(|| format!("no active audio voice {id}"))?;
        if let Some(backend) = self.backend.as_deref_mut() {
            backend.stop_voice(id);
        }
        Ok(())
    }

    pub fn stop_all(&mut self) {
        self.voices.clear();
        if let Some(backend) = self.backend.as_deref_mut() {
            backend.stop_all();
        }
    }

    /// Active voice gain/pan snapshot for telemetry and tests.
    pub fn voice_mix(&self, id: VoiceId) -> Option<(f32, f32)> {
        self.voices.get(&id).map(|v| (v.last_gain, v.last_pan))
    }

    pub fn status(&mut self) -> String {
        self.update();
        let device = self
            .backend
            .as_deref()
            .map_or_else(|| "closed".to_owned(), AudioBackend::description);
        let ids: Vec<_> = self.voices.keys().copied().collect();
        let mut status = format!(
            "Audio {device} · voices {}/{} {ids:?} · master {:.2} (sfx {:.2}, amb {:.2}, mus {:.2}) · {} · scene cues {}",
            ids.len(),
            self.max_voices,
            self.bus_volume(MixBus::Master),
            self.bus_volume(MixBus::Sfx),
            self.bus_volume(MixBus::Ambience),
            self.bus_volume(MixBus::Music),
            if self.paused { "paused" } else { "playing" },
            if self.scene_cues { "on" } else { "off" }
        );
        if let Some(err) = &self.last_error {
            status.push_str(" · ");
            status.push_str(err);
        }
        status
    }
}

#[cfg(test)]
mod tests;
