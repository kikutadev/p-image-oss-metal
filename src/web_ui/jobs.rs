//! Generation requests and the lifetime of a single UI-owned inference process.
use crate::gallery::Gallery;
use anyhow::{Context, Result, ensure};
use p_image_oss_metal::model::Model;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    io::{BufRead, BufReader, Read},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Operation {
    Generate,
    Edit,
    Refine,
}
impl Operation {
    fn name(self) -> &'static str {
        match self {
            Self::Generate => "generate",
            Self::Edit => "edit",
            Self::Refine => "refine",
        }
    }
}

#[derive(Deserialize)]
pub(super) struct GenerationRequest {
    operation: Operation,
    prompt: String,
    model: Model,
    profile: String,
    preset: Option<String>,
    #[serde(default)]
    checked_attention: bool,
    vae_overlap: Option<usize>,
    vae_batch: Option<usize>,
    vae_precision: Option<String>,
    attention_staging: Option<String>,
    resident_blocks: Option<usize>,
    q4_preparation: Option<String>,
    #[serde(default)]
    reuse_step: Option<usize>,
    #[serde(default)]
    reuse_max_rel_l2: Option<f64>,
    input: Option<String>,
    #[serde(default)]
    refs: Vec<String>,
    size: Option<String>,
    seed: Option<String>,
    scale: Option<f64>,
    steps: Option<u8>,
    reference_area: Option<u64>,
    vision_area: Option<u64>,
    #[serde(default)]
    experimental_16mp: bool,
}
impl GenerationRequest {
    fn arguments(self, gallery: &Gallery, native: bool) -> Result<Vec<String>> {
        let op = self.operation;
        ensure!(
            !self.prompt.trim().is_empty() && self.prompt.len() <= 16384,
            "enter a prompt (up to 16 KiB)"
        );
        ensure!(
            matches!(self.profile.as_str(), "balanced" | "fast"),
            "invalid profile"
        );
        if let Some(id) = &self.preset {
            ensure!(native, "presets require Metal");
            let defs: Vec<Value> =
                serde_json::from_str(include_str!("../../assets/native-presets.json"))?;
            let def = defs
                .iter()
                .find(|p| p["id"] == id.as_str())
                .context("unknown preset")?;
            ensure!(
                def["operations"]
                    .as_array()
                    .is_some_and(|a| a.iter().any(|x| x == op.name())),
                "preset unavailable for this operation"
            );
            ensure!(
                def["settings"]["model"] == self.model.name()
                    && def["settings"]["profile"] == self.profile
                    && !self.checked_attention
                    && self.vae_overlap.is_none()
                    && self.vae_batch.is_none()
                    && self.vae_precision.is_none()
                    && self.attention_staging.is_none()
                    && self.q4_preparation.is_none()
                    && self.resident_blocks.is_none()
                    && self.reuse_step.is_none()
                    && self.reuse_max_rel_l2.is_none(),
                "preset conflicts with individual performance options"
            );
        }
        if native {
            ensure!(
                op != Operation::Edit
                    && (op == Operation::Refine) == self.input.is_some()
                    && self.refs.is_empty()
                    && self.reference_area.is_none()
                    && self.vision_area.is_none(),
                "Metal supports text-to-image and saved-latent refinement; no image references"
            );
            ensure!(
                self.model != Model::Q4G128,
                "Metal supports BF16 and G64 Q4"
            );
        } else {
            ensure!(
                !self.checked_attention
                    && self.reuse_step.is_none()
                    && self.reuse_max_rel_l2.is_none()
                    && self.vae_overlap.is_none()
                    && self.vae_batch.is_none()
                    && self.vae_precision.is_none()
                    && self.attention_staging.is_none()
                    && self.q4_preparation.is_none()
                    && self.resident_blocks.is_none(),
                "native options require Metal"
            );
        }
        let mut args = vec![op.name().to_owned()];
        if op != Operation::Generate {
            let id = self.input.as_deref().context("select an image")?;
            if native {
                // Resolve only registered IDs inside the child; no raw client path.

                gallery.native_latent(id)?;
                args.push(id.to_owned());
            } else {
                args.push(
                    gallery
                        .image(id)?
                        .into_os_string()
                        .into_string()
                        .map_err(|_| anyhow::anyhow!("invalid image path"))?,
                );
            }
        }
        args.push(self.prompt);
        if let Some(id) = self.preset {
            args.extend(["--preset".into(), id, "--json".into()]);
        } else {
            args.extend([
                "--model".into(),
                self.model.name().into(),
                "--profile".into(),
                self.profile.clone(),
                "--json".into(),
            ]);
        }
        if let Some(size) = self.size.filter(|s| !s.is_empty()) {
            // The CLI remains the authority for all canvas and model constraints.
            ensure!(
                size.len() <= 12 && size.bytes().all(|b| b.is_ascii_digit() || b == b'x'),
                "invalid size"
            );
            args.extend(["--size".into(), size]);
        } else if op == Operation::Refine {
            let scale = self.scale.unwrap_or(2.);
            ensure!((0.5..=4.).contains(&scale), "invalid scale");
            args.extend(["--scale".into(), scale.to_string()]);
        }
        ensure!(
            op != Operation::Generate || self.refs.is_empty(),
            "references require edit or refine"
        );
        ensure!(
            self.refs.len() + usize::from(op == Operation::Edit) <= 8,
            "at most eight references"
        );
        for id in self.refs {
            args.extend([
                "--ref".into(),
                gallery
                    .image(&id)?
                    .into_os_string()
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("invalid reference path"))?,
            ]);
        }
        if let Some(seed) = self.seed.filter(|s| !s.is_empty()) {
            args.extend(["--seed".into(), seed.parse::<u64>()?.to_string()]);
        }
        if let Some(steps) = self.steps {
            ensure!(
                op == Operation::Refine && (1..=7).contains(&steps),
                "refinement steps must be 1–7"
            );
            args.extend(["--steps".into(), steps.to_string()]);
        }
        for (flag, area) in [
            ("--reference-area", self.reference_area),
            ("--vision-area", self.vision_area),
        ] {
            if let Some(area) = area {
                ensure!(
                    op != Operation::Generate && (65536..=8 * 1024 * 1024).contains(&area),
                    "invalid reference pixel budget"
                );
                args.extend([flag.into(), area.to_string()]);
            }
        }
        if self.experimental_16mp {
            args.push("--experimental-16mp".into());
        }
        if native {
            args.push("--save-latent".into());
        }
        ensure!(
            op == Operation::Generate || self.reuse_step.is_none(),
            "residual reuse requires generation"
        );
        if let Some(v) = self.vae_overlap {
            ensure!(
                matches!(v, 32 | 48 | 64),
                "VAE overlap must be 32, 48 or 64"
            );
            args.extend(["--vae-overlap".into(), v.to_string()]);
        }
        if let Some(v) = self.vae_batch {
            ensure!((1..=32).contains(&v), "VAE batch must be 1..32");
            args.extend(["--vae-batch".into(), v.to_string()]);
        }
        if let Some(v) = self.vae_precision {
            ensure!(
                matches!(v.as_str(), "auto" | "bf16" | "half8" | "half32"),
                "invalid VAE precision"
            );
            args.extend(["--vae-precision".into(), v]);
        }
        if let Some(v) = self.attention_staging {
            ensure!(
                matches!(v.as_str(), "auto" | "wide" | "standard"),
                "invalid attention staging"
            );
            args.extend(["--attention-staging".into(), v]);
        }
        if let Some(v) = self.q4_preparation {
            ensure!(
                matches!(v.as_str(), "direct" | "fused" | "tiled" | "fragment"),
                "invalid Q4 preparation"
            );
            ensure!(
                v == "direct" || self.model == Model::Q4 && self.profile == "fast",
                "fused/tiled/fragment Q4 preparation requires Q4 fast profile"
            );
            args.extend(["--q4-preparation".into(), v]);
        }
        if let Some(v) = self.resident_blocks {
            ensure!(
                v <= 16
                    && (v == 0
                        || (self.reuse_step.is_none()
                            && (op == Operation::Generate || self.steps.unwrap_or(1) > 1))),
                "resident weights require multiple steps without residual reuse (0..16)"
            );
            args.extend(["--resident-blocks".into(), v.to_string()]);
        }
        if self.checked_attention {
            args.push("--checked-attention".into());
        }
        if let Some(step) = self.reuse_step {
            args.extend(["--reuse-step".into(), step.to_string()]);
        }
        if let Some(max) = self.reuse_max_rel_l2 {
            args.extend(["--reuse-max-rel-l2".into(), max.to_string()]);
        }
        Ok(args)
    }
}

#[derive(Deserialize)]
pub(super) struct SetupRequest {
    model: Model,
    #[serde(default)]
    verify: bool,
    #[serde(default)]
    accept_license: bool,
}

pub(super) fn models(native: bool) -> Result<Value> {
    let layout = p_image_oss_metal::model::ModelLayout::new(p_image_oss_metal::model::model_dir()?);
    Ok(serde_json::json!(
        Model::ALL
            .into_iter()
            .filter(|m| !native || *m != Model::Q4G128)
            .map(|model| serde_json::json!({
                "model":model.name(),"installed":layout.installed(model).is_ok()
            }))
            .collect::<Vec<_>>()
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum State {
    Idle,
    Running,
    Done,
    Error,
    Cancelled,
}

#[derive(Clone, Serialize)]
pub(super) struct Snapshot {
    state: State,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    kind: &'static str,
}
struct Active {
    snapshot: Snapshot,
    cancel: bool,
}

#[derive(Clone)]
pub(super) struct Job(Arc<Mutex<Active>>, bool);
impl Job {
    pub(super) fn new(native: bool) -> Self {
        Self(
            Arc::new(Mutex::new(Active {
                snapshot: Snapshot {
                    state: State::Idle,
                    message: String::new(),
                    result: None,
                    kind: "render",
                },
                cancel: false,
            })),
            native,
        )
    }
    pub(super) fn snapshot(&self) -> Snapshot {
        self.0.lock().unwrap().snapshot.clone()
    }
    pub(super) fn cancel(&self) {
        let mut active = self.0.lock().unwrap();
        if active.snapshot.state == State::Running && active.snapshot.kind == "render" {
            active.cancel = true;
            active.snapshot.message = "Cancelling…".into();
        }
    }
    pub(super) fn launch(&self, request: GenerationRequest, gallery: &Gallery) -> Result<()> {
        self.launch_args(request.arguments(gallery, self.1)?, "render")
    }
    pub(super) fn setup(&self, request: SetupRequest) -> Result<()> {
        let mode = if request.verify {
            "--verify-only"
        } else {
            ensure!(
                request.accept_license,
                "accept the model license before downloading"
            );
            "--accept-license"
        };
        self.launch_args(
            vec![
                "setup".into(),
                "--model".into(),
                request.model.name().into(),
                mode.into(),
            ],
            "model",
        )
    }
    fn launch_args(&self, args: Vec<String>, kind: &'static str) -> Result<()> {
        let mut active = self.0.lock().unwrap();
        ensure!(
            active.snapshot.state != State::Running,
            "another task is already running"
        );
        let child = Command::new(std::env::current_exe()?)
            .args(args)
            .env("P_IMAGE_SOURCE", "gui")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        active.cancel = false;
        active.snapshot = Snapshot {
            state: State::Running,
            message: if kind == "render" {
                "Starting generation…"
            } else {
                "Preparing model…"
            }
            .into(),
            result: None,
            kind,
        };
        drop(active);
        let job = self.clone();
        thread::spawn(move || job.run(child, kind));
        Ok(())
    }
    fn run(&self, mut child: Child, kind: &'static str) {
        let out = child.stdout.take().expect("piped stdout");
        let read = thread::spawn(move || {
            let mut s = String::new();
            BufReader::new(out).read_to_string(&mut s).map(|_| s)
        });
        let stderr = child.stderr.take().expect("piped stderr");
        let progress_job = self.clone();
        let progress = thread::spawn(move || {
            let mut lines = std::collections::VecDeque::new();
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                let line: String = line.chars().take(1000).collect();
                if line.trim().is_empty() {
                    continue;
                }
                if lines.len() == 8 {
                    lines.pop_front();
                }
                lines.push_back(line.clone());
                let mut active = progress_job.0.lock().unwrap();
                if !active.cancel {
                    active.snapshot.message = line;
                }
            }
            lines.into_iter().collect::<Vec<_>>().join("\n")
        });
        let mut cancelled = false;
        let status = loop {
            // Completion wins over a cancellation sent after the child exited.
            match child.try_wait() {
                Ok(Some(s)) => break Ok(s),
                Ok(None) => {}
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err(e);
                }
            }
            if self.0.lock().unwrap().cancel {
                cancelled = true;
                let _ = child.kill();
                break child.wait();
            }
            thread::sleep(Duration::from_millis(100));
        };
        let stdout = read.join().ok().and_then(Result::ok).unwrap_or_default();
        let stderr = progress.join().unwrap_or_default();
        let mut result = serde_json::from_str::<Value>(&stdout).ok();
        // CLI callers need the local output path, but HTTP clients use media IDs.
        if let Some(object) = result.as_mut().and_then(Value::as_object_mut) {
            object.remove("output");
        }
        let (state, message) = if cancelled {
            (State::Cancelled, "Generation cancelled".into())
        } else if status.is_ok_and(|s| s.success()) {
            if kind == "model" {
                (State::Done, "Model operation completed".into())
            } else if result
                .as_ref()
                .and_then(|r| r["gallery_id"].as_str())
                .is_some()
            {
                (State::Done, "Saved to gallery".into())
            } else {
                (State::Error, "Image generation finished, but gallery registration failed. Check CLI output and gallery permissions.".into())
            }
        } else {
            (
                State::Error,
                if stderr.is_empty() {
                    "Generation failed".into()
                } else {
                    stderr
                },
            )
        };
        self.0.lock().unwrap().snapshot = Snapshot {
            state,
            message,
            result,
            kind,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generation_request_validation_and_state() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let gallery = Gallery::at(dir.path())?;
        let request = |extra: &str| -> Result<GenerationRequest> {
            Ok(serde_json::from_str(&format!(
                r#"{{"operation":"generate","prompt":"tree","model":"q4","profile":"fast"{extra}}}"#
            ))?)
        };
        assert!(
            request(r#","seed":"18446744073709551615""#)?
                .arguments(&gallery, false)?
                .contains(&u64::MAX.to_string())
        );
        assert!(
            request(r#","refs":["bad"]"#)?
                .arguments(&gallery, false)
                .is_err()
        );
        assert!(
            request(r#","seed":"no""#)?
                .arguments(&gallery, false)
                .is_err()
        );
        assert!(
            request(r#","steps":2"#)?
                .arguments(&gallery, false)
                .is_err()
        );
        assert!(
            request(r#","experimental_16mp":true"#)?
                .arguments(&gallery, false)?
                .contains(&"--experimental-16mp".to_owned())
        );
        let job = Job::new(false);
        assert!(
            job.setup(SetupRequest {
                model: Model::Q4,
                verify: false,
                accept_license: false
            })
            .is_err()
        );
        assert!(
            request(r#","checked_attention":true"#)?
                .arguments(&gallery, false)
                .is_err()
        );
        let speed = request(r#","preset":"q4-fast""#)?.arguments(&gallery, true)?;
        assert!(speed.windows(2).any(|x| x == ["--preset", "q4-fast"]));
        assert!(!speed.contains(&"--profile".into()));
        assert!(
            request(r#","preset":"q4-low-memory""#)?
                .arguments(&gallery, true)
                .is_err()
        );
        let compact: GenerationRequest = serde_json::from_str(
            r#"{"operation":"generate","prompt":"tree","model":"q4","profile":"balanced","preset":"q4-low-memory"}"#,
        )?;
        let preset = compact.arguments(&gallery, true)?;
        assert!(
            preset
                .windows(2)
                .any(|x| x == ["--preset", "q4-low-memory"])
        );
        assert!(!preset.contains(&"--model".into()));
        assert!(
            request(r#","preset":"bf16""#)?
                .arguments(&gallery, true)
                .is_err()
        );
        assert!(
            request(r#","preset":"q4-fast","vae_batch":4"#)?
                .arguments(&gallery, true)
                .is_err()
        );
        assert!(
            request(r#","preset":"q4-fast""#)?
                .arguments(&gallery, false)
                .is_err()
        );
        let fused = request(r#","q4_preparation":"fused""#)?.arguments(&gallery, true)?;
        assert!(fused.windows(2).any(|x| x == ["--q4-preparation", "fused"]));
        let fragment = request(r#","q4_preparation":"fragment""#)?.arguments(&gallery, true)?;
        assert!(
            fragment
                .windows(2)
                .any(|x| x == ["--q4-preparation", "fragment"])
        );
        assert!(
            request(r#","q4_preparation":"bad""#)?
                .arguments(&gallery, true)
                .is_err()
        );
        assert!(
            request(r#","preset":"q4-fast","q4_preparation":"fused""#)?
                .arguments(&gallery, true)
                .is_err()
        );
        let native = request(r#","checked_attention":true"#)?.arguments(&gallery, true)?;
        assert!(native.contains(&"--checked-attention".to_owned()));
        let options = request(r#","vae_overlap":32,"vae_batch":8"#)?.arguments(&gallery, true)?;
        assert!(options.windows(2).any(|v| v == ["--vae-overlap", "32"]));
        assert!(options.windows(2).any(|v| v == ["--vae-batch", "8"]));
        let precision = request(r#","vae_precision":"half8""#)?.arguments(&gallery, true)?;
        assert!(
            precision
                .windows(2)
                .any(|v| v == ["--vae-precision", "half8"])
        );
        assert!(
            request(r#","vae_precision":"bad""#)?
                .arguments(&gallery, true)
                .is_err()
        );
        let args = request(r#","attention_staging":"wide","resident_blocks":4"#)?
            .arguments(&gallery, true)?;
        assert!(
            args.windows(2)
                .any(|v| v == ["--attention-staging", "wide"])
        );
        assert!(args.windows(2).any(|v| v == ["--resident-blocks", "4"]));
        assert!(
            request(r#","resident_blocks":4,"reuse_step":3"#)?
                .arguments(&gallery, true)
                .is_err()
        );
        assert!(
            request(r#","resident_blocks":17"#)?
                .arguments(&gallery, true)
                .is_err()
        );

        assert!(
            request(r#","vae_overlap":16"#)?
                .arguments(&gallery, true)
                .is_err()
        );
        assert!(
            request(r#","vae_batch":33"#)?
                .arguments(&gallery, true)
                .is_err()
        );
        assert!(
            request(r#","vae_overlap":32"#)?
                .arguments(&gallery, false)
                .is_err()
        );
        assert!(native.contains(&"--save-latent".to_owned()));
        assert!(
            request(r#","reuse_step":3,"reuse_max_rel_l2":0.08"#)?
                .arguments(&gallery, true)?
                .contains(&"--reuse-step".to_owned())
        );

        {
            let png = gallery.default_output(42);
            image::RgbImage::new(64, 64).save(&png)?;
            std::fs::write(
                crate::gallery::latent_sidecar(&png),
                vec![0; 64 * 64 * 24 / 64],
            )?;
            let id = gallery.register(
                &png,
                crate::gallery::Source::Cli,
                serde_json::json!({"engine":"metal","has_latent":true,"width":64,"height":64}),
                None,
            )?;
            let request: GenerationRequest = serde_json::from_value(
                serde_json::json!({"operation":"refine","prompt":"tree","model":"bf16","profile":"fast","input":id,"steps":1,"scale":1.0}),
            )?;
            let args = request.arguments(&gallery, true)?;
            assert_eq!(&args[..3], &["refine", &id, "tree"]);
            assert!(args.contains(&"--save-latent".to_owned()));
        }

        assert!(
            request(r#","refs":["bad"]"#)?
                .arguments(&gallery, true)
                .is_err()
        );
        job.cancel();
        assert_eq!(job.snapshot().state, State::Idle);
        Ok(())
    }
}
