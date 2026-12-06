//! Parse command-line options before allocating a scene or opening the GPU.
use anyhow::{Context, Result, bail, ensure};
use std::{
    collections::BTreeSet,
    ffi::OsString,
    path::{Path, PathBuf},
};

pub struct Options {
    pub experiment: String,
    pub npcs: Option<usize>,
    pub scene: Option<PathBuf>,
    pub commands: Vec<String>,
    pub output: Output,
}

pub enum WindowMode {
    Interactive,
    Benchmark(usize),
    Tour { viewport: Option<[u32; 2]> },
}

pub enum Output {
    Window(WindowMode),
    Capture {
        path: PathBuf,
        secondary: Option<PathBuf>,
        size: [u32; 2],
        warmup: u32,
        yaw: f32,
    },
    Record {
        tour: bool,
        frame_log: Option<PathBuf>,
        paths: Vec<PathBuf>,
        secondary: Option<PathBuf>,
        size: [u32; 2],
        fps: u32,
        duration: f64,
        yaw: f32,
        events: Vec<(f64, String)>,
    },
}

const USAGE: &str = "render-lab [--list-experiments] [--experiment NAME] [--npcs COUNT] [--scene FILE] [--command COMMAND] [--capture FILE.png [--size WIDTHxHEIGHT] [--warmup FRAMES] [--secondary-capture FILE.png] | --tour [--size WIDTHxHEIGHT] | --benchmark FRAMES | --record FILE.mp4|FILE.gif [--tour] [--frame-log FILE.jsonl] [--size WIDTHxHEIGHT] [--secondary-record FILE.mp4|FILE.gif] [--secondary-yaw DEGREES] [--duration SEC] [--fps N] [--at SEC COMMAND]]";

fn image_size(value: OsString) -> Result<[u32; 2]> {
    let text = value.to_str().context("invalid image size")?;
    let (width, height) = text.split_once('x').context("--size needs WIDTHxHEIGHT")?;
    let (width, height) = (width.parse::<u32>()?, height.parse::<u32>()?);
    ensure!(
        width > 0 && height > 0 && width.checked_mul(height).is_some(),
        "invalid image dimensions"
    );
    Ok([width, height])
}

pub fn parse(args: impl Iterator<Item = OsString>) -> Result<Option<Options>> {
    parse_with_defaults(args, render_lab::recording::CaptureDefaults::load)
}

/// Pure argument parser with injectable capture defaults (performs no filesystem side effects).
pub fn parse_with_defaults(
    mut args: impl Iterator<Item = OsString>,
    load_defaults: impl FnOnce() -> Result<render_lab::recording::CaptureDefaults>,
) -> Result<Option<Options>> {
    let mut scene = None;
    let mut npcs = None;
    let mut experiment = String::new();
    let mut commands = Vec::new();
    let mut capture = None;
    let mut secondary_capture = None;
    let mut recordings = Vec::new();
    let mut tour = false;
    let mut frame_log = None;
    let mut secondary_record = None;
    let mut benchmark = None;
    let mut warmup = None;
    let mut size = None;
    let mut fps = None;
    let mut duration = None;
    let mut yaw = None;
    let mut events = Vec::<(f64, String)>::new();
    while let Some(option) = args.next() {
        let mut next = |missing| args.next().context(missing);
        match option.to_str() {
            Some("--npcs") => {
                npcs = Some(
                    next("--npcs requires a count")?
                        .to_str()
                        .context("invalid NPC count")?
                        .parse::<usize>()?,
                )
            }
            Some("--experiment") => {
                experiment = next("--experiment needs a scene name")?
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("invalid experiment name"))?
            }
            Some("--scene") => scene = Some(PathBuf::from(next("--scene needs a file")?)),
            Some("--command") => commands.push(
                next("--command needs console text")?
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("invalid command"))?,
            ),
            Some("--capture") => capture = Some(PathBuf::from(next("--capture needs a PNG path")?)),
            Some("--secondary-capture") => {
                secondary_capture = Some(PathBuf::from(next("missing secondary PNG path")?))
            }
            Some("--record") => {
                recordings.push(PathBuf::from(next("--record needs a GIF or MP4 path")?))
            }
            Some("--tour") => tour = true,
            Some("--frame-log") => {
                frame_log = Some(PathBuf::from(next("--frame-log needs a JSONL path")?))
            }
            Some("--secondary-record") => {
                secondary_record = Some(PathBuf::from(next("missing secondary recording path")?))
            }
            Some("--size") => size = Some(image_size(next("--size needs WIDTHxHEIGHT")?)?),
            Some("--warmup") => {
                warmup = Some(
                    next("--warmup needs a frame count")?
                        .to_string_lossy()
                        .parse()?,
                )
            }
            Some("--fps") => {
                fps = Some(
                    next("--fps needs a frame rate")?
                        .to_string_lossy()
                        .parse()?,
                )
            }
            Some("--duration") => {
                duration = Some(
                    next("--duration needs seconds")?
                        .to_string_lossy()
                        .parse()?,
                )
            }
            Some("--secondary-yaw") => {
                yaw = Some(
                    next("missing orbit angle in degrees")?
                        .to_string_lossy()
                        .parse()?,
                )
            }
            Some("--benchmark") => {
                let n = next("--benchmark needs a frame count")?
                    .to_string_lossy()
                    .parse()?;
                ensure!(n > 0, "positive sample count required");
                benchmark = Some(n);
            }
            Some("--at") => {
                let time = next("--at needs seconds")?.to_string_lossy().parse()?;
                let line = next("--at needs a console command")?
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("invalid command"))?;
                events.push((time, line));
            }
            Some("--list-experiments") => {
                for (name, _) in super::presets::PRESETS {
                    println!("{name}");
                }
                return Ok(None);
            }
            Some("--help") => {
                println!("{USAGE}");
                return Ok(None);
            }
            _ => bail!("unknown option {option:?}"),
        }
    }
    ensure!(
        usize::from(capture.is_some())
            + usize::from(benchmark.is_some())
            + usize::from(!recordings.is_empty())
            <= 1,
        "choose capture, benchmark or recording"
    );
    ensure!(
        warmup.is_none() || capture.is_some(),
        "--warmup requires --capture"
    );
    ensure!(
        size.is_none() || tour || capture.is_some() || !recordings.is_empty(),
        "--size requires a capture, recording, or viewport tour"
    );
    ensure!(
        secondary_capture.is_none() || capture.is_some(),
        "a secondary capture needs a distinct primary capture"
    );
    ensure!(
        secondary_record.is_none() || !recordings.is_empty(),
        "a secondary recording needs a distinct primary recording"
    );
    ensure!(
        frame_log.is_none() || !recordings.is_empty(),
        "--frame-log requires --record"
    );
    ensure!(
        !tour || (capture.is_none() && benchmark.is_none()),
        "--tour needs a window or recording"
    );
    if let (Some(log), Some(input)) = (&frame_log, &scene) {
        ensure!(
            !log.exists() || log.canonicalize()? != input.canonicalize()?,
            "frame log would overwrite the input scene"
        );
    }
    validate_outputs(
        capture
            .iter()
            .chain(&secondary_capture)
            .chain(&recordings)
            .chain(&secondary_record)
            .chain(&frame_log),
    )?;
    ensure!(
        yaw.is_none_or(f32::is_finite),
        "invalid secondary camera yaw"
    );
    ensure!(
        fps.is_none_or(|f| (1..=100).contains(&f))
            && duration.is_none_or(|d: f64| d.is_finite() && d > 0.),
        "invalid recording duration or fps"
    );
    ensure!(
        (fps.is_none() && duration.is_none()) || !recordings.is_empty(),
        "--fps and --duration require --record"
    );
    ensure!(
        events.is_empty() || !recordings.is_empty(),
        "--at requires --record"
    );
    let output = if capture.is_none() && recordings.is_empty() {
        Output::Window(if let Some(frames) = benchmark {
            WindowMode::Benchmark(frames)
        } else if tour {
            WindowMode::Tour { viewport: size }
        } else {
            WindowMode::Interactive
        })
    } else {
        let defaults = load_defaults()?;
        let size = size.unwrap_or(defaults.size);
        let yaw = yaw.unwrap_or(defaults.secondary_yaw_degrees);
        if let Some(path) = capture {
            Output::Capture {
                path,
                secondary: secondary_capture,
                size,
                yaw,
                warmup: warmup.unwrap_or(defaults.warmup_frames),
            }
        } else {
            let fps = fps.unwrap_or(defaults.fps);
            let duration = duration.unwrap_or(defaults.duration_seconds);
            ensure!(
                events
                    .iter()
                    .all(|(t, _)| t.is_finite() && *t >= 0. && *t < duration),
                "command time outside recording"
            );
            events.sort_by(|a, b| a.0.total_cmp(&b.0));
            Output::Record {
                tour,
                frame_log,
                paths: recordings,
                secondary: secondary_record,
                size,
                fps,
                duration,
                yaw,
                events,
            }
        }
    };
    Ok(Some(Options {
        npcs,
        experiment,
        scene,
        commands,
        output,
    }))
}
fn normalize_lexical(path: &Path) -> Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut normalized = PathBuf::new();
    for component in abs.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    Ok(normalized)
}

fn validate_outputs<'a>(outputs: impl Iterator<Item = &'a PathBuf>) -> Result<()> {
    let mut seen = BTreeSet::new();
    for path in outputs {
        let _file = path.file_name().context("output needs a filename")?;
        let resolved = if path.exists() {
            path.canonicalize()?
        } else {
            normalize_lexical(path)?
        };
        #[cfg(windows)]
        let resolved = PathBuf::from(resolved.to_string_lossy().to_lowercase());
        anyhow::ensure!(
            seen.insert(resolved),
            "multiple outputs resolve to {}",
            path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod capture_tests {
    use super::*;

    fn args<'a>(words: &'a [&'a str]) -> impl Iterator<Item = OsString> + 'a {
        words.iter().map(OsString::from)
    }

    #[test]
    fn live_tour_uses_the_regular_window() -> Result<()> {
        let opts = parse(args(&["--tour", "--size", "1280x720"]))?.unwrap();
        assert!(matches!(
            opts.output,
            Output::Window(WindowMode::Tour {
                viewport: Some([1280, 720])
            })
        ));
        assert!(parse(args(&["--tour", "--benchmark", "60"])).is_err());
        assert!(parse(args(&["--tour", "--frame-log", "frame.jsonl"])).is_err());
        Ok(())
    }

    #[test]
    fn offline_defaults_apply_to_cli_and_explicit_flags_take_priority() -> Result<()> {
        const CHILD: &str = "RENDER_LAB_CAPTURE_CONFIG_TEST";
        if std::env::var_os(CHILD).is_some() {
            let opts = parse(args(&["--capture", "frame.png", "--warmup", "9"]))?.unwrap();
            let Output::Capture {
                size, yaw, warmup, ..
            } = opts.output
            else {
                panic!("expected capture")
            };
            assert_eq!((size, yaw, warmup), ([320, 180], -12., 9));
            let opts = parse(args(&["--record", "frame.gif", "--fps", "15"]))?.unwrap();
            let Output::Record { fps, duration, .. } = opts.output else {
                panic!("expected recording")
            };
            assert_eq!((fps, duration), (15, 7.5));
            assert!(parse(args(&["--record", "frame.gif", "--at", "8", "pause"])).is_err());
            return Ok(());
        }

        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("capture.json"),
            r#"{"size":[320,180],"secondary_yaw_degrees":-12,"warmup_frames":3,"fps":24,"duration_seconds":7.5}"#,
        )?;
        let result = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "cli::capture_tests::offline_defaults_apply_to_cli_and_explicit_flags_take_priority"])
            .env("RENDER_LAB_CONFIG_DIR", dir.path())
            .env(CHILD, "1")
            .output()?;
        ensure!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stdout)
        );
        Ok(())
    }

    #[test]
    fn recording_events_remain_stable_and_output_modes_are_exclusive() -> Result<()> {
        let parsed = parse(args(&[
            "--record",
            "check.mp4",
            "--at",
            "2",
            "last",
            "--at",
            "1",
            "first",
            "--at",
            "1",
            "second",
        ]))?
        .unwrap();
        let Output::Record {
            events, size, fps, ..
        } = parsed.output
        else {
            panic!("expected recording")
        };
        assert_eq!(
            events,
            [
                (1., "first".to_owned()),
                (1., "second".to_owned()),
                (2., "last".to_owned())
            ]
        );
        assert_eq!((size, fps), ([800, 500], 30));
        assert!(parse(args(&["--record", "test.mp4", "--benchmark", "2"])).is_err());
        assert!(parse(args(&["--secondary-capture", "side.png"])).is_err());
        Ok(())
    }

    #[test]
    fn output_aliases_cannot_overwrite_another_view() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let first = dir.path().join("frame.png");
        let second = dir.path().join("nested/../frame.png");
        assert!(validate_outputs([&first, &second].into_iter()).is_err());
        #[cfg(windows)]
        assert!(validate_outputs([&first, &dir.path().join("FRAME.png")].into_iter()).is_err());
        Ok(())
    }

    #[test]
    fn cli_parsing_has_no_fs_side_effects_and_rejects_conflicting_flags() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let nested_parent = dir.path().join("does_not_exist_yet");
        let capture_path = nested_parent.join("shot.png");
        let parsed =
            parse_with_defaults(args(&["--capture", capture_path.to_str().unwrap()]), || {
                Ok(render_lab::recording::CaptureDefaults {
                    size: [640, 360],
                    warmup_frames: 2,
                    fps: 30,
                    duration_seconds: 5.0,
                    secondary_yaw_degrees: 0.0,
                })
            })?
            .unwrap();
        assert!(matches!(parsed.output, Output::Capture { .. }));
        assert!(
            !nested_parent.exists(),
            "CLI parsing must not create output directories on disk"
        );
        assert!(parse(args(&["--capture", "a.png", "--fps", "60"])).is_err());
        assert!(parse(args(&["--capture", "a.png", "--duration", "5"])).is_err());
        Ok(())
    }
}
