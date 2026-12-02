//! Main-thread handles for short 2D effects. The device owns the sample clock.
mod clip;
use anyhow::{Context, Result, ensure};
pub use clip::AudioClip;
use rodio::{OutputStream, OutputStreamBuilder, Sink, mixer::Mixer};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

const AUDIO_FILE: &str = include_str!("../config/audio.json");
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MixerSettings {
    max_voices: usize,
    initial_volume: f32,
}
pub type VoiceId = u64;

enum Output {
    Device {
        stream: OutputStream,
        lost: Arc<AtomicBool>,
    },
    #[cfg(test)]
    Memory(Mixer),
}
impl Output {
    fn open() -> Result<Self> {
        let lost = Arc::new(AtomicBool::new(false));
        let signal = lost.clone();
        let mut stream = OutputStreamBuilder::from_default_device()
            .context("select default audio output")?
            .with_error_callback(move |_| signal.store(true, Ordering::Release))
            .open_stream_or_fallback()
            .context("open audio stream")?;
        stream.log_on_drop(false);
        Ok(Self::Device { stream, lost })
    }
    fn mixer(&self) -> &Mixer {
        match self {
            Self::Device { stream, .. } => stream.mixer(),
            #[cfg(test)]
            Self::Memory(mixer) => mixer,
        }
    }
}

pub struct Audio {
    max_voices: usize,
    voices: BTreeMap<VoiceId, Sink>,
    output: Option<Output>,
    next_id: VoiceId,
    volume: f32,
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
    fn from_settings(cfg: MixerSettings) -> Self {
        Self {
            max_voices: cfg.max_voices,
            voices: BTreeMap::new(),
            output: None,
            next_id: 1,
            volume: cfg.initial_volume,
            paused: false,
            scene_cues: false,
            last_error: None,
        }
    }
    pub fn set_scene_cues(&mut self, enabled: bool) {
        self.scene_cues = enabled;
    }

    /// Retire finished voices and release a disconnected device on the main thread.
    pub fn update(&mut self) {
        if matches!(&self.output,Some(Output::Device {lost,..}) if lost.load(Ordering::Acquire)) {
            self.stop_all();
            self.output = None;
            self.last_error = Some("audio output interrupted, try audio play again".into());
        } else {
            self.voices.retain(|_, sink| !sink.empty());
        }
    }
    pub fn play(&mut self, clip: &AudioClip) -> Result<VoiceId> {
        self.update();
        ensure!(
            self.voices.len() < self.max_voices,
            "all {} audio voices are in use",
            self.max_voices
        );
        let output = match &self.output {
            Some(output) => output,
            None => match Output::open() {
                Ok(output) => self.output.insert(output),
                Err(e) => {
                    self.last_error = Some(format!("{e:#}"));
                    return Err(e);
                }
            },
        };
        let id = self.next_id;
        self.next_id = id.checked_add(1).context("voice ID exhausted")?;
        // Queue the clip before connecting so the mixer sees its format on the first pull.
        let (sink, queue) = Sink::new();
        sink.set_volume(self.volume);
        if self.paused {
            sink.pause();
        }
        sink.append(clip.0.clone());
        output.mixer().add(queue);
        self.voices.insert(id, sink);
        self.last_error = None;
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
        self.volume = value;
        for sink in self.voices.values() {
            sink.set_volume(value);
        }
        Ok(())
    }
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        for sink in self.voices.values() {
            if paused { sink.pause() } else { sink.play() }
        }
    }
    pub fn stop(&mut self, id: VoiceId) -> Result<()> {
        self.update();
        self.voices
            .remove(&id)
            .with_context(|| format!("no active audio voice {id}"))?
            .stop();
        Ok(())
    }
    pub fn stop_all(&mut self) {
        // Dropping a Rodio sink requests stop and releases its queue.
        self.voices.clear();
    }
    pub fn status(&mut self) -> String {
        self.update();
        let device = match &self.output {
            Some(Output::Device { stream, .. }) => format!(
                "{} Hz, {} ch",
                stream.config().sample_rate(),
                stream.config().channel_count()
            ),
            #[cfg(test)]
            Some(Output::Memory(_)) => "memory".into(),
            None => "closed".into(),
        };
        let ids: Vec<_> = self.voices.keys().copied().collect();
        let mut status = format!(
            "Audio {device} · voices {}/{} {ids:?} · volume {:.2} · {} · scene cues {}",
            ids.len(),
            self.max_voices,
            self.volume,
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
