//! Explicit independent render requests sharing the conditioning and execution context.
use super::*;
use anyhow::Context;
use serde::Deserialize;
use std::{collections::BTreeSet, fs::File, io::Read};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    prompt: String,
    width: u32,
    height: u32,
    seed: u64,
    output: String,
    latent_output: Option<String>,
    refinement: Option<Refinement>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Refinement {
    input: String,
    steps: usize,
}

impl Entry {
    fn parse(&self, root: &str, checkpoint: &str) -> Result<RenderRequest> {
        let mut args = vec![
            if self.refinement.is_some() {
                "refine-latent"
            } else {
                "render"
            }
            .into(),
            root.into(),
            checkpoint.into(),
            self.prompt.clone(),
            self.width.to_string(),
            self.height.to_string(),
            self.seed.to_string(),
            self.output.clone(),
        ];
        if let Some(refine) = &self.refinement {
            args.extend([refine.input.clone(), refine.steps.to_string()]);
        }
        if let Some(latent) = &self.latent_output {
            args.push(latent.clone());
        }
        RenderRequest::parse(&args)
    }
}

fn parse_manifest(path: &Path) -> Result<Vec<Entry>> {
    let file = File::open(path)?;
    let m = file.metadata()?;
    ensure!(
        m.is_file() && m.len() <= 65536,
        "expected a manifest file of at most 64 KiB"
    );
    let mut raw = Vec::new();
    file.take(65537).read_to_end(&mut raw)?;
    ensure!(raw.len() <= 65536, "manifest exceeds 64 KiB");
    let entries: Vec<Entry> = serde_json::from_slice(&raw)?;
    ensure!(
        (1..=8).contains(&entries.len()),
        "expected 1–8 render requests"
    );
    Ok(entries)
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 4,
        "usage: p-image-oss-metal render-batch ROOT CHECKPOINT MANIFEST.json"
    );
    let entries = parse_manifest(Path::new(&args[3]))?;
    run_entries(&args[1], &args[2], entries, &[])
}

/// Public batch accepts explicit output paths, never registers temporary
/// artifacts in the standalone gallery, and shares the CLI preset parser.
pub(crate) fn generate(args: &[String]) -> Result<()> {
    let manifest = args.first().context("missing batch manifest")?;
    let mut flags = Vec::new();
    let mut seen = BTreeSet::new();
    let mut loras = Vec::new();
    let mut iter = args[1..].iter();
    while let Some(flag) = iter.next() {
        if flag == "--lora" {
            native_options::push_lora(
                &mut loras,
                iter.next().context("missing LoRA path")?,
                iter.next().context("missing LoRA strength")?,
            )?;
            continue;
        }
        ensure!(
            matches!(flag.as_str(), "--preset" | "--model-dir"),
            "unsupported batch option {flag}"
        );
        ensure!(seen.insert(flag.as_str()), "duplicate batch option {flag}");
        let value = iter.next().context("missing batch option value")?;
        if flag == "--preset" {
            ensure!(
                matches!(value.as_str(), "bf16" | "q4-fast" | "q4-low-memory"),
                "unsupported batch preset"
            );
        }
        flags.push(flag.clone());
        flags.push(value.clone());
    }
    ensure!(
        flags.iter().any(|v| v == "--preset"),
        "batch requires an explicit preset"
    );
    let entries = parse_manifest(Path::new(manifest))?;
    let mut common = None;
    for entry in &entries {
        ensure!(
            entry.refinement.is_none(),
            "generate-batch does not accept refinement"
        );
        let mut argv = vec![
            entry.prompt.clone(),
            "--size".into(),
            format!("{}x{}", entry.width, entry.height),
            "--seed".into(),
            entry.seed.to_string(),
            "-o".into(),
            entry.output.clone(),
        ];
        if let Some(p) = &entry.latent_output {
            argv.extend(["--latent-output".into(), p.clone()]);
        }
        argv.extend(flags.iter().cloned());
        let parsed = native_options::parse(&argv, false)?;
        let key = (parsed.args[1].clone(), parsed.args[2].clone(), parsed.env);
        if let Some(existing) = &common {
            ensure!(existing == &key, "batch settings differ");
        } else {
            common = Some(key);
        }
    }
    let (root, checkpoint, env) = common.context("empty batch")?;
    crate::apply_render_env(env);
    run_entries(&root, &checkpoint, entries, &loras)
}

fn run_entries(
    root: &str,
    checkpoint: &str,
    entries: Vec<Entry>,
    loras: &[(std::path::PathBuf, f32)],
) -> Result<()> {
    let start = std::time::Instant::now();
    let requests = entries
        .iter()
        .map(|e| e.parse(root, checkpoint))
        .collect::<Result<Vec<_>>>()?;
    let mut paths = BTreeSet::new();
    for r in &requests {
        for p in std::iter::once(&r.output).chain(r.latent_output.as_ref()) {
            ensure!(paths.insert(p), "duplicate batch output");
        }
    }
    let prompts = entries
        .iter()
        .map(|e| e.prompt.as_str())
        .collect::<Vec<_>>();
    let root = Path::new(root);
    let ids = Runtime::tokenize_text_batch(root, &prompts)?;
    for (r, ids) in requests.iter().zip(&ids) {
        r.validate_tokens(ids.len())?;
    }
    let tokens = ids.iter().map(Vec::len).sum::<usize>();
    let mut progress = RequestProgress::new(requests.len(), start);
    let mut checkpoint = Checkpoint::open(Path::new(checkpoint))?;
    p_image_oss_metal::lora::attach(&mut checkpoint, loras)?;
    objc::rc::autoreleasepool(|| -> Result<()> {
        let gpu = Runtime::new()?;
        let sequences = ids.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let condition_start = std::time::Instant::now();
        let cond = objc::rc::autoreleasepool(|| gpu.condition_packed(root, &sequences, |_| {}))?;
        let condition_seconds = condition_start.elapsed().as_secs_f64();
        ensure!(cond.len() == tokens * 5120, "unexpected conditioning shape");
        let mut offset = 0;
        for (i, (r, ids)) in requests.iter().zip(&ids).enumerate() {
            let end = offset + ids.len() * 5120;
            let (rgb, mut metrics) = objc::rc::autoreleasepool(|| {
                let (video, metrics) = denoise_render(
                    &gpu,
                    &checkpoint,
                    r,
                    &cond[offset..end],
                    r.load_initial()?,
                    0.,
                )?;
                decode_render(&gpu, root, r, video, metrics)
            })
            .with_context(|| format!("render request {i}"))?;
            metrics["batch_request_index"] = i.into();
            metrics["loras"] = native_options::lora_metadata(loras);
            metrics["shared_condition_seconds"] = condition_seconds.into();
            finish_render(r, rgb, metrics, start, None)?;
            progress.complete(i);
            offset = end;
        }
        report_allocation(&gpu, Some((requests.len(), tokens)));
        Ok(())
    })
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mailbox {
    index: usize,
    payload: Entry,
}

fn next_request(dir: &Path, index: usize, idle_ms: u64) -> Result<Option<Entry>> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(idle_ms + 2000);
    let path = dir.join("session-request.json");
    loop {
        match File::open(&path) {
            Ok(file) => {
                ensure!(file.metadata()?.is_file(), "invalid session mailbox");
                let mut raw = Vec::new();
                file.take(65537).read_to_end(&mut raw)?;
                std::fs::remove_file(&path)?;
                ensure!(raw.len() <= 65536, "session mailbox exceeds 64 KiB");
                let item: Mailbox = serde_json::from_slice(&raw)?;
                ensure!(item.index == index, "unexpected session index");
                return Ok(Some(item.payload));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        if dir.join("session-close.json").exists() || std::time::Instant::now() >= deadline {
            return Ok(None);
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

/// A session owns one tokenizer, mapped checkpoint and Metal runtime. The
/// broker holds the whole-job lease; no GPU state remains after worker exit.
pub(crate) fn session(args: &[String]) -> Result<()> {
    ensure!(args.len() == 3, "usage: render-session ROOT CHECKPOINT");
    let start = std::time::Instant::now();
    let dir = std::path::PathBuf::from(
        std::env::var_os("AI_RUNTIME_SESSION_DIR").context("resident broker session required")?,
    );
    let capacity: usize = std::env::var("AI_RUNTIME_SESSION_CAPACITY")?.parse()?;
    let idle_ms: u64 = std::env::var("AI_RUNTIME_SESSION_IDLE_MS")?.parse()?;
    ensure!(
        (1..=128).contains(&capacity) && (1000..=30000).contains(&idle_ms),
        "invalid session limits"
    );
    let root = Path::new(&args[1]);
    let mut progress = RequestProgress::new(capacity, start);
    let Some(first) = next_request(&dir, 0, idle_ms)? else {
        anyhow::bail!("missing initial session request")
    };
    // Validate input before allocating the Metal execution context.
    let first_request = first.parse(&args[1], &args[2])?;
    let tokenizer = Runtime::text_tokenizer(root)?;
    let first_ids = Runtime::tokenize_with(&tokenizer, &[&first.prompt])?.remove(0);
    first_request.validate_tokens(first_ids.len())?;
    objc::rc::autoreleasepool(|| -> Result<()> {
        let gpu = Runtime::new()?;
        let checkpoint = Checkpoint::open(Path::new(&args[2]))?;
        let mut current = Some((first_request, first_ids));
        let mut tokens = 0usize;
        let mut count = 0usize;
        for index in 0..capacity {
            let (request, ids) = match current.take() {
                Some(first) => first,
                None => {
                    let Some(entry) = next_request(&dir, index, idle_ms)? else {
                        break;
                    };
                    let req = entry.parse(&args[1], &args[2])?;
                    let ids = Runtime::tokenize_with(&tokenizer, &[&entry.prompt])?.remove(0);
                    req.validate_tokens(ids.len())?;
                    (req, ids)
                }
            };
            let request_start = std::time::Instant::now();
            let (rgb, mut metrics) = objc::rc::autoreleasepool(|| {
                let initial = request.load_initial()?;
                let condition_start = std::time::Instant::now();
                let cond = gpu.condition_text(root, &ids, |_| {})?;
                let (video, metrics) = denoise_render(
                    &gpu,
                    &checkpoint,
                    &request,
                    &cond,
                    initial,
                    condition_start.elapsed().as_secs_f64(),
                )?;
                drop(cond);
                decode_render(&gpu, root, &request, video, metrics)
            })
            .with_context(|| format!("session request {index}"))?;
            metrics["session_request_index"] = index.into();
            finish_render(&request, rgb, metrics, request_start, None)?;
            count += 1;
            tokens += ids.len();
            progress.complete(index);
        }
        if count > 0 {
            report_allocation(&gpu, Some((count, tokens)));
        }
        Ok(())
    })
}
