//! Low-level rendering, conditioning, latent resizing and VAE decoding.
use super::{gallery, native_options, resident_blocks};
use anyhow::{Context, Result, ensure};
use p_image_oss_metal::{
    checkpoint::Checkpoint,
    native_metal::{DenoiseInput, Runtime},
};
mod io;
mod predict;
pub(super) use predict::serve as predict_server;
use std::path::Path;

/// Bounded phase observations at completed GPU boundaries. Allocation
/// counters are not additive with unified-memory physical footprint.
#[derive(Default, serde::Serialize)]
struct PhaseMemory {
    samples: u32,
    missing_footprint_samples: u32,
    max_sampled_footprint_bytes: Option<u64>,
    max_sampled_metal_bytes: u64,
    start: Option<serde_json::Value>,
    end: Option<serde_json::Value>,
}
impl PhaseMemory {
    fn sample(&mut self, gpu: &Runtime) {
        let mut row = native_options::memory_metrics();
        let metal = gpu.allocated_bytes();
        row["metal_allocated_bytes"] = metal.into();
        let footprint = row["current_footprint_bytes"].as_u64();
        self.samples += 1;
        self.missing_footprint_samples += u32::from(footprint.is_none());
        self.max_sampled_footprint_bytes = self.max_sampled_footprint_bytes.max(footprint);
        self.max_sampled_metal_bytes = self.max_sampled_metal_bytes.max(metal);
        if self.start.is_none() {
            self.start = Some(row.clone());
        }
        self.end = Some(row);
    }
}

pub(super) fn resize_latent(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 7,
        "usage: p-image-oss-metal resize-latent INPUT_F32 SOURCE_WIDTH SOURCE_HEIGHT WIDTH HEIGHT OUTPUT_F32"
    );
    let (sw, sh, dw, dh) = (
        args[2].parse()?,
        args[3].parse()?,
        args[4].parse()?,
        args[5].parse()?,
    );
    let (iw, ih) = io::geometry(sw, sh)?;
    let (ow, oh) = io::geometry(dw, dh)?;
    let output = io::new_output(Path::new(&args[6]))?;
    let src = io::read_latent(Path::new(&args[1]), sw, sh)?;
    let start = std::time::Instant::now();
    let out = if (iw, ih) == (ow, oh) {
        src
    } else {
        p_image_oss_metal::resample::resize_patchified(&src, ih, iw, oh, ow)?
    };
    io::publish(io::stage_f32(&output, &out)?, &output)?;
    println!(
        "{}",
        serde_json::json!({"elements":out.len(),"seconds":start.elapsed().as_secs_f64()})
    );
    Ok(())
}

// Optional completion report. No dependency on the broker library or
// changes to generated output. Reporting failure does not fail inference.
fn report_allocation(gpu: &Runtime, work: Option<(usize, usize)>) {
    let Some(path) = std::env::var_os("AI_RUNTIME_METAL_REPORT") else {
        return;
    };
    let path = Path::new(&path);
    let result = (|| -> Result<()> {
        use std::io::Write;
        let (peak, samples) = gpu.allocation_observation();
        let mut f = tempfile::NamedTempFile::new_in(
            path.parent().context("invalid allocation report path")?,
        )?;
        let mut report = serde_json::json!({"version":1,"pid":std::process::id(),"peak_allocated_bytes":peak,"allocation_samples":samples});
        if let Some(timing) = gpu.command_timing() {
            report["command_timing"] = serde_json::to_value(timing)?;
        }
        if let Some((requests, tokens)) = work {
            report["work"] =
                serde_json::json!({"completed_requests":requests,"input_tokens":tokens});
        }
        serde_json::to_writer(&mut f, &report)?;
        f.flush()?;
        f.persist_noclobber(path)?;
        Ok(())
    })();
    if let Err(e) = result {
        eprintln!("Metal allocation report: {e}");
    }
}

/// Request-level completion contract, independent from GPU allocation
/// reporting. Publish atomically so the broker never sees a partial frame.
struct RequestProgress {
    path: Option<std::path::PathBuf>,
    start: std::time::Instant,
    total: usize,
    completed: Vec<serde_json::Value>,
}
impl RequestProgress {
    fn new(total: usize, start: std::time::Instant) -> Self {
        let progress = Self {
            path: std::env::var_os("AI_RUNTIME_REQUEST_REPORT").map(Into::into),
            start,
            total,
            completed: Vec::new(),
        };
        progress.publish();
        progress
    }
    fn complete(&mut self, index: usize) {
        if self.path.is_none() {
            return;
        }
        self.completed.push(
            serde_json::json!({"index":index,"elapsed_us":self.start.elapsed().as_micros() as u64}),
        );
        self.publish();
    }
    fn publish(&self) {
        let Some(path) = &self.path else { return };
        let result = (|| -> Result<()> {
            use std::io::Write;
            let mut f = tempfile::NamedTempFile::new_in(
                path.parent().context("invalid request report path")?,
            )?;
            serde_json::to_writer(
                &mut f,
                &serde_json::json!({
                    "version":1,"pid":std::process::id(),"total_requests":self.total,"completed":self.completed
                }),
            )?;
            f.flush()?;
            f.persist(path)?;
            Ok(())
        })();
        if let Err(e) = result {
            eprintln!("request progress: {e}");
        }
    }
}

pub(super) fn condition(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 4,
        "usage: p-image-oss-metal condition ROOT PROMPT OUTPUT_F32"
    );
    let root = Path::new(&args[1]);
    let output = io::new_output(Path::new(&args[3]))?;
    objc::rc::autoreleasepool(|| {
        let start = std::time::Instant::now();
        let ids = Runtime::tokenize_text(root, &args[2])?;
        let gpu = Runtime::new()?;
        let cond = gpu.condition_text(root, &ids, |_| {})?;
        io::publish(io::stage_f32(&output, &cond)?, &output)?;
        report_allocation(&gpu, Some((1, ids.len())));
        println!(
            "{}",
            serde_json::json!({"tokens":ids.len(),"condition_seconds":start.elapsed().as_secs_f64(),"ids":ids,"command_timing":gpu.command_timing()})
        );
        Ok(())
    })
}

/// Explicit batch: a single concatenated output, with token lengths in JSON.
pub(super) fn condition_batch(args: &[String]) -> Result<()> {
    ensure!(
        (4..=11).contains(&args.len()),
        "usage: p-image-oss-metal condition-batch ROOT OUTPUT_F32 PROMPT [PROMPT ...]"
    );
    let root = Path::new(&args[1]);
    let output = io::new_output(Path::new(&args[2]))?;
    objc::rc::autoreleasepool(|| {
        let start = std::time::Instant::now();
        let prompts = args[3..].iter().map(String::as_str).collect::<Vec<_>>();
        let ids = Runtime::tokenize_text_batch(root, &prompts)?;
        let gpu = Runtime::new()?;
        let sequences = ids.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let cond = gpu.condition_packed(root, &sequences, |_| {})?;
        io::publish(io::stage_f32(&output, &cond)?, &output)?;
        report_allocation(&gpu, Some((ids.len(), ids.iter().map(Vec::len).sum())));
        println!(
            "{}",
            serde_json::json!({"token_lengths":ids.iter().map(Vec::len).collect::<Vec<_>>(),"condition_seconds":start.elapsed().as_secs_f64(),"command_timing":gpu.command_timing()})
        );
        Ok(())
    })
}

struct RenderRequest {
    w: u32,
    h: u32,
    seed: u64,
    output: std::path::PathBuf,
    latent_output: Option<std::path::PathBuf>,
    initial: Option<(std::path::PathBuf, u32, u32)>,
    sigmas: Vec<f64>,
}
impl RenderRequest {
    fn parse(args: &[String]) -> Result<Self> {
        let upscale = args[0] == "upscale-latent";
        let refine = args[0] != "render";
        let latent_output_index = if upscale {
            12
        } else if refine {
            10
        } else {
            8
        };
        ensure!(
            args.len() == latent_output_index || args.len() == latent_output_index + 1,
            "usage: p-image-oss-metal render ROOT CHECKPOINT PROMPT WIDTH HEIGHT SEED PNG [LATENT_F32] or refine-latent ROOT CHECKPOINT PROMPT WIDTH HEIGHT SEED PNG CLEAN_F32 STEPS [LATENT_F32]; upscale-latent uses the same arguments followed by SOURCE_WIDTH SOURCE_HEIGHT before optional LATENT_F32"
        );
        let (w, h) = (args[4].parse::<u32>()?, args[5].parse::<u32>()?);
        let seed = args[6].parse::<u64>()?;
        ensure!(
            (64..=8192).contains(&w)
                && (64..=8192).contains(&h)
                && w.is_multiple_of(32)
                && h.is_multiple_of(32),
            "invalid image geometry"
        );
        let output = io::new_output(Path::new(&args[7]))?;
        let latent_output = args
            .get(latent_output_index)
            .map(|p| io::new_output(Path::new(p)))
            .transpose()?;
        ensure!(
            latent_output.as_ref() != Some(&output),
            "latent output must be a distinct new file"
        );
        let initial = if refine {
            let steps = args[9].parse::<usize>()?;
            ensure!((1..=7).contains(&steps), "refinement requires 1..=7 steps");
            let (sw, sh) = if upscale {
                (args[10].parse::<u32>()?, args[11].parse::<u32>()?)
            } else {
                (w, h)
            };
            let path = Path::new(&args[8]);
            let (lw, lh) = io::geometry(sw as usize, sh as usize)?;
            let metadata = std::fs::metadata(path)?;
            ensure!(
                metadata.is_file() && metadata.len() == (24 * lw * lh * 4) as u64,
                "invalid latent input length"
            );
            Some(((path.to_path_buf(), sw, sh), steps))
        } else {
            None
        };
        use p_image_oss_metal::native_metal::{SIGMAS, validate_sigmas};
        let steps = initial.as_ref().map_or(8, |(_, steps)| *steps);
        let first_step = 8 - steps;
        let sigmas = match std::env::var("P_IMAGE_REFINE_SIGMAS") {
            Ok(raw) => {
                ensure!(refine, "custom sigma schedule requires refinement");
                let sigmas = raw
                    .split(',')
                    .map(str::parse::<f64>)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                validate_sigmas(&sigmas)?;
                ensure!(
                    sigmas.len() == steps + 1 && sigmas[0] < 1.,
                    "schedule must match requested steps and start below 1"
                );
                sigmas
            }
            Err(std::env::VarError::NotPresent) => SIGMAS[first_step..].to_vec(),
            Err(e) => return Err(e.into()),
        };
        Ok(Self {
            w,
            h,
            seed,
            output,
            latent_output,
            initial: initial.map(|(path, _)| path),
            sigmas,
        })
    }
    fn validate_tokens(&self, count: usize) -> Result<()> {
        ensure!(
            count + 4 + self.h as usize * self.w as usize / 1024 <= 16640,
            "too many tokens"
        );
        Ok(())
    }
    fn load_initial(&self) -> Result<Option<Vec<f32>>> {
        let Some((path, sw, sh)) = &self.initial else {
            return Ok(None);
        };
        let clean = io::read_latent(path, *sw as usize, *sh as usize)?;
        if (*sw, *sh) == (self.w, self.h) {
            Ok(Some(clean))
        } else {
            Ok(Some(p_image_oss_metal::resample::resize_patchified(
                &clean,
                *sh as usize / 16,
                *sw as usize / 16,
                self.h as usize / 16,
                self.w as usize / 16,
            )?))
        }
    }
}

/// The same numerical path serves single requests and shared-model batches.
/// A completed denoise owns only its result and metrics, not the checkpoint.
fn denoise_render(
    gpu: &Runtime,
    cp: &Checkpoint,
    request: &RenderRequest,
    cond: &[f32],
    initial: Option<Vec<f32>>,
    condition_elapsed: f64,
) -> Result<(Vec<f32>, serde_json::Value)> {
    use p_image_oss_metal::native_metal::mix_refinement;
    let RenderRequest {
        w,
        h,
        seed,
        sigmas,
        latent_output,
        ..
    } = request;
    let (w, h, seed) = (*w, *h, *seed);
    let steps = sigmas.len() - 1;
    let tokens = cond.len() / 5120;
    ensure!(
        tokens > 0 && cond.len() == tokens * 5120,
        "invalid conditioning shape"
    );
    let t = std::time::Instant::now();
    let text = {
        let bf16 = cond
            .iter()
            .copied()
            .map(p_image_oss_metal::native_metal::bf16)
            .collect::<Vec<_>>();
        gpu.refine_text(cp, &bf16)?
    };
    let condition_seconds = condition_elapsed + t.elapsed().as_secs_f64();
    let after_condition = native_options::memory_metrics();
    let t = std::time::Instant::now();
    let (mut video, audio) = gpu.initial_noise(h / 16, w / 16, seed)?;
    if let Some(clean) = initial {
        mix_refinement(&mut video, &clean, sigmas[0])?;
    }
    let mut denoise_memory = PhaseMemory::default();
    denoise_memory.sample(gpu);
    let result = gpu.denoise_text(
        cp,
        DenoiseInput {
            text: &text,
            video: &video,
            audio: &audio,
            height: h / 16,
            width: w / 16,
            resident_blocks: resident_blocks()?,
            sigmas,
        },
        |i, s| {
            denoise_memory.sample(gpu);
            eprintln!("denoise {i}/{steps}: {s:.3}s");
        },
    )?;
    let denoise_seconds = t.elapsed().as_secs_f64();
    let after_denoise = native_options::memory_metrics();
    denoise_memory.sample(gpu);
    drop(text);
    drop(video);
    drop(audio);
    // The completed latent is useful even when the VAE fails.
    if let Some(path) = latent_output {
        io::publish(io::stage_f32(path, &result.video)?, path)?;
    }
    let mut metrics = serde_json::json!({"width":w,"height":h,"seed":seed,"tokens":tokens,"steps":steps,"sigmas":sigmas,"condition_seconds":condition_seconds,"denoise_seconds":denoise_seconds,"steps_seconds":result.steps_seconds,"evaluated_layers":result.evaluated_layers,"residual_reuse_step":result.residual_reuse_step,"residual_reuse_requested":result.residual_reuse_requested,"residual_head_relative_l2":result.residual_head_relative_l2,"resident_blocks":result.resident_blocks,"q4_prefetch":result.q4_prefetch,"q4_cpu_mode":result.q4_cpu_mode,"prepare_seconds":result.prepare_seconds});
    // These are cumulative lifetime peaks, not independent phase peaks.
    metrics["memory_high_water_by_stage"] =
        serde_json::json!({"condition":after_condition,"denoise":after_denoise});
    metrics["phase_memory"] = serde_json::json!({"denoise":denoise_memory});
    Ok((result.video, metrics))
}

fn decode_render(
    gpu: &Runtime,
    root: &Path,
    request: &RenderRequest,
    video: Vec<f32>,
    mut metrics: serde_json::Value,
) -> Result<(image::RgbImage, serde_json::Value)> {
    let (w, h) = (request.w, request.h);
    let vae = root.join("vae");
    let mut vae_memory = PhaseMemory::default();
    vae_memory.sample(gpu);
    let decoded = gpu.decode_image(
        &vae.join("diffusion_pytorch_model.safetensors"),
        &vae.join("config.json"),
        &video,
        h as usize / 16,
        w as usize / 16,
        |i| {
            vae_memory.sample(gpu);
            if i % 12 == 0 {
                eprintln!("VAE {i}/36")
            }
        },
    )?;
    let decode_seconds = decoded.seconds;
    let after_decode = native_options::memory_metrics();
    vae_memory.sample(gpu);
    metrics["decode_seconds"] = decode_seconds.into();
    metrics["vae_tiles"] = decoded.tiles.into();
    metrics["vae_overlap"] = decoded.overlap.into();
    metrics["vae_batch"] = decoded.batch.into();
    metrics["vae_precision"] = serde_json::json!(decoded.precision);
    metrics["memory_high_water_by_stage"]["decode"] = after_decode;
    metrics["phase_memory"]["vae"] = serde_json::to_value(vae_memory)?;
    Ok((decoded.rgb, metrics))
}

fn finish_render(
    request: &RenderRequest,
    rgb: image::RgbImage,
    mut metrics: serde_json::Value,
    start: std::time::Instant,
    publication: Option<serde_json::Value>,
) -> Result<()> {
    let output = &request.output;
    // Inference command buffers and per-request resources have completed.
    let encode_start_memory = native_options::memory_metrics();
    let encode_start = std::time::Instant::now();
    let png = io::stage(output, |w| Ok(rgb.write_to(w, image::ImageFormat::Png)?))?;
    io::publish(png, output)?;
    drop(rgb);
    metrics["encode_seconds"] = encode_start.elapsed().as_secs_f64().into();
    metrics["encode_start_memory"] = encode_start_memory;
    metrics["request_seconds"] = start.elapsed().as_secs_f64().into();
    let memory = native_options::memory_metrics();
    metrics
        .as_object_mut()
        .unwrap()
        .extend(memory.as_object().unwrap().clone());
    if let Some(mut metadata) = publication {
        metadata["metrics"] = metrics.clone();
        let id = gallery::Gallery::open()?.register(
            output,
            gallery::Source::current(),
            metadata,
            None,
        )?;
        metrics["gallery_id"] = serde_json::json!(id);
        metrics["output"] = serde_json::json!(output);
    }
    println!("{metrics}");
    Ok(())
}

pub(super) fn render(
    args: &[String],
    publication: Option<serde_json::Value>,
    loras: &[(std::path::PathBuf, f32)],
) -> Result<()> {
    let start = std::time::Instant::now();
    let request = RenderRequest::parse(args)?;
    let initial = request.load_initial()?;
    let mut progress = RequestProgress::new(1, start);
    let root = Path::new(&args[1]);
    let checkpoint = Path::new(&args[2]);
    let (rgb, metrics) = objc::rc::autoreleasepool(|| -> Result<_> {
        let ids = Runtime::tokenize_text(root, &args[3])?;
        request.validate_tokens(ids.len())?;
        let t = std::time::Instant::now();
        let mut cp = Checkpoint::open(checkpoint)?;
        p_image_oss_metal::lora::attach(&mut cp, loras)?;
        let gpu = Runtime::new()?;
        let cond = gpu.condition_text(root, &ids, |i| {
            if i % 12 == 0 {
                eprintln!("text layer {i}/36");
            }
        })?;
        let (video, metrics) = denoise_render(
            &gpu,
            &cp,
            &request,
            &cond,
            initial,
            t.elapsed().as_secs_f64(),
        )?;
        // Keep the single-image memory lifetime: no checkpoint mapping or
        // conditioning buffer is needed by VAE.
        drop(cp);
        drop(cond);
        let result = decode_render(&gpu, root, &request, video, metrics)?;
        report_allocation(&gpu, Some((1, ids.len())));
        Ok(result)
    })?;
    finish_render(&request, rgb, metrics, start, publication)?;
    progress.complete(0);
    Ok(())
}

mod batch;
pub(super) use batch::{
    generate as generate_batch, run as render_batch, session as render_session,
};

pub(super) fn decode(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 7,
        "usage: p-image-oss-metal decode WEIGHTS CONFIG VIDEO_F32 WIDTH HEIGHT PNG"
    );
    let (w, h) = (args[4].parse::<usize>()?, args[5].parse::<usize>()?);
    io::geometry(w, h)?;
    let output = io::new_output(Path::new(&args[6]))?;
    let format = image::ImageFormat::from_path(&output)?;
    let v = io::read_latent(Path::new(&args[3]), w, h)?;
    let (rgb, mut metrics) = objc::rc::autoreleasepool(|| -> Result<_> {
        let gpu = Runtime::new()?;
        let mut vae_memory = PhaseMemory::default();
        vae_memory.sample(&gpu);
        let result = gpu.decode_image(
            Path::new(&args[1]),
            Path::new(&args[2]),
            &v,
            h / 16,
            w / 16,
            |i| {
                vae_memory.sample(&gpu);
                if i % 6 == 0 {
                    eprintln!("decoder layer {i}/36");
                }
            },
        )?;
        vae_memory.sample(&gpu);
        let metrics = serde_json::json!({"width":w,"height":h,"layers":36,"decode_seconds":result.seconds,"vae_tiles":result.tiles,"vae_overlap":result.overlap,"vae_batch":result.batch,"vae_precision":result.precision,"phase_memory":{"vae":vae_memory}});
        report_allocation(&gpu, None);
        Ok((result.rgb, metrics))
    })?;
    drop(v);
    let encode_start_memory = native_options::memory_metrics();
    let encode_start = std::time::Instant::now();
    io::publish(
        io::stage(&output, |w| Ok(rgb.write_to(w, format)?))?,
        &output,
    )?;
    drop(rgb);
    metrics["encode_seconds"] = encode_start.elapsed().as_secs_f64().into();
    metrics["encode_start_memory"] = encode_start_memory;
    metrics.as_object_mut().unwrap().extend(
        native_options::memory_metrics()
            .as_object()
            .unwrap()
            .clone(),
    );
    println!("{metrics}");
    Ok(())
}

/// Bounded image groups share one runtime and one layer stream per group.
pub(super) fn decode_batch(args: &[String]) -> Result<()> {
    let raw = args[0] == "decode-batch-f32";
    ensure!(
        args.len() >= 7 && (args.len() - 5).is_multiple_of(2) && args.len() <= 21,
        "usage: decode-batch|decode-batch-f32 WEIGHTS CONFIG WIDTH HEIGHT LATENT OUTPUT [LATENT OUTPUT ...]"
    );
    let (w, h) = (args[3].parse::<usize>()?, args[4].parse::<usize>()?);
    let (lh, lw) = {
        let (lw, lh) = io::geometry(w, h)?;
        (lh, lw)
    };
    let count = (args.len() - 5) / 2;
    ensure!(
        w * h <= 2912 * 2912 && w * h * count <= 16 * 1024 * 1024,
        "decode batch exceeds pixel limit"
    );
    let mut inputs = Vec::with_capacity(count);
    let mut outputs = Vec::with_capacity(count);
    let mut unique = std::collections::HashSet::new();
    for pair in args[5..].as_chunks::<2>().0 {
        let output = io::new_output(Path::new(&pair[1]))?;
        ensure!(unique.insert(output.clone()), "duplicate decode output");
        let format = if raw {
            None
        } else {
            Some(image::ImageFormat::from_path(&output)?)
        };
        inputs.push(io::read_latent(Path::new(&pair[0]), w, h)?);
        outputs.push((output, format));
    }
    let group = (2 * 1024 * 1024 / (w * h)).max(1);
    let gpu = Runtime::new()?;
    let mut done = 0;
    for chunk in inputs.chunks(group) {
        objc::rc::autoreleasepool(|| -> Result<()> {
            let refs = chunk.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let on_layer = |i| {
                if i % 6 == 0 {
                    eprintln!("decoder layer {i}/36");
                }
            };
            if raw {
                let decoded = gpu.decode_images_f32(
                    Path::new(&args[1]),
                    Path::new(&args[2]),
                    &refs,
                    lh,
                    lw,
                    on_layer,
                )?;
                for image in decoded {
                    let (out, _) = &outputs[done];
                    io::publish(io::stage_f32(out, image.rgb.as_raw())?, out)?;
                    done += 1;
                    eprintln!("decoded {done}/{count}");
                }
            } else {
                let decoded = gpu.decode_images(
                    Path::new(&args[1]),
                    Path::new(&args[2]),
                    &refs,
                    lh,
                    lw,
                    on_layer,
                )?;
                for image in decoded {
                    let (out, format) = &outputs[done];
                    io::publish(
                        io::stage(out, |f| Ok(image.rgb.write_to(f, format.unwrap())?))?,
                        out,
                    )?;
                    done += 1;
                    eprintln!("decoded {done}/{count}");
                }
            }
            Ok(())
        })?;
    }
    report_allocation(&gpu, None);
    println!(
        "{}",
        serde_json::json!({"decoded":done,"groups":count.div_ceil(group)})
    );
    Ok(())
}
