//! Independent text-to-image Metal renderer and migration diagnostics.
use anyhow::{Result, ensure};
use p_image_oss_metal::{
    checkpoint::Checkpoint,
    native_metal::{BlockInput, DenoiseInput, Runtime, TILES},
};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

#[path = "../gallery.rs"]
#[allow(dead_code)] // image-based recipe helpers are currently MLX-only
mod gallery;
mod native_options;
#[path = "../web_ui/mod.rs"]
mod web_ui;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>();
    let mut publication = None;
    match args.first().map(String::as_str) {
        None | Some("--help" | "-h") => {
            println!("{}", native_options::HELP);
            return Ok(());
        }
        Some("--version") => {
            println!("p-image-oss-metal {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("setup") => return p_image_oss_metal::setup::command(&args[1..]),
        Some("ui") => return web_ui::run(&args[1..], true),
        Some("gallery") => return gallery::command(&args[1..]),
        Some("presets") => {
            ensure!(
                args.len() == 1 || args.len() == 2 && args[1] == "--json",
                "usage: p-image-oss-metal presets [--json]"
            );
            if args.len() == 2 {
                print!("{}", native_options::PRESETS);
            } else {
                let defs: Vec<serde_json::Value> = serde_json::from_str(native_options::PRESETS)?;
                for p in defs {
                    println!(
                        "{} — {} ({:.1} GiB checkpoint)",
                        p["id"].as_str().unwrap(),
                        p["label"].as_str().unwrap(),
                        p["checkpoint_gib"].as_f64().unwrap()
                    );
                    println!("  {}", p["description"].as_str().unwrap());
                }
                println!("Use generate PROMPT --preset ID; see benchmarks for measurements.");
            }
            return Ok(());
        }
        Some("benchmarks") => {
            ensure!(
                args.len() == 1 || args.len() == 2 && args[1] == "--json",
                "usage: p-image-oss-metal benchmarks [--json]"
            );
            if args.len() == 2 {
                print!("{}", web_ui::BENCHMARKS);
            } else {
                let data: serde_json::Value = serde_json::from_str(web_ui::BENCHMARKS)?;
                println!("{}", data["machine"].as_str().unwrap_or_default());
                for g in data["groups"].as_array().unwrap() {
                    println!(
                        "\n{} — {}",
                        g["title"].as_str().unwrap(),
                        g["scope"].as_str().unwrap()
                    );
                    for r in g["rows"].as_array().unwrap() {
                        let format = |key: &str, div: f64| {
                            r[key]
                                .as_f64()
                                .map(|x| format!("{:.3}", x / div))
                                .unwrap_or_else(|| "—".into())
                        };
                        println!(
                            "{:<30} {:>9} s | {:>6} GiB footprint | {:>6} GiB RSS | SSIM {:>6} | n={}",
                            r["label"].as_str().unwrap(),
                            format("seconds", 1.),
                            format("footprint_bytes", 1073741824.),
                            format("rss_bytes", 1073741824.),
                            format("ssim", 1.),
                            r["samples"]
                        );
                        if !r["seconds_min"].is_null() && r["seconds_min"] != r["seconds_max"] {
                            println!(
                                "  Observed time range: {}–{} s",
                                format("seconds_min", 1.),
                                format("seconds_max", 1.)
                            );
                        }
                        if !r["additional_bytes"].is_null() {
                            println!(
                                "  Cache capacity: {} GiB; setup {} s",
                                format("additional_bytes", 1073741824.),
                                format("setup_seconds", 1.)
                            );
                        }
                        println!("  {} | {}", r["note"].as_str().unwrap(), r["settings"]);
                    }
                }
            }
            return Ok(());
        }
        Some("status") => {
            ensure!(
                args.len() == 1,
                "status takes no arguments; set P_IMAGE_MODEL_DIR"
            );
            let layout =
                p_image_oss_metal::model::ModelLayout::new(p_image_oss_metal::model::model_dir()?);
            println!("{}",serde_json::json!([p_image_oss_metal::model::Model::Q4,p_image_oss_metal::model::Model::Bf16].map(|m|serde_json::json!({"model":m.name(),"installed":layout.installed(m).is_ok()}))));
            return Ok(());
        }
        Some("generate" | "refine") => {
            if args.get(1).is_some_and(|v| v == "--help" || v == "-h") {
                println!("{}", native_options::HELP);
                return Ok(());
            }
            let request = native_options::parse(&args[1..], args[0] == "refine")?;
            // This process has not started any inference or HTTP threads.
            // Apply only the validated public configuration before runtime creation.
            unsafe {
                for key in [
                    "P_IMAGE_RESIDUAL_REUSE_STEP",
                    "P_IMAGE_RESIDUAL_REUSE_MAX_REL_L2",
                    "P_IMAGE_REFINE_SIGMAS",
                    "P_IMAGE_Q4_DIRECT",
                    "P_IMAGE_Q4_PREFETCH",
                    "P_IMAGE_WIDE_ATTENTION",
                    "P_IMAGE_REUSE_ACTIVATIONS",
                    "P_IMAGE_SPLIT_BLOCK",
                    "P_IMAGE_SPLIT_PROJECTIONS",
                ] {
                    std::env::remove_var(key);
                }
                for (key, value) in request.env {
                    std::env::set_var(key, value);
                }
            }
            publication = Some(request.metadata);
            args = request.args;
        }
        _ => {}
    }
    if args.first().is_some_and(|a| a == "resize-latent") {
        ensure!(
            args.len() == 7,
            "usage: p-image-oss-metal resize-latent INPUT_F32 SOURCE_WIDTH SOURCE_HEIGHT WIDTH HEIGHT OUTPUT_F32"
        );
        let size = |i: usize| -> Result<usize> {
            let n = args[i].parse::<usize>()?;
            ensure!(
                (32..=8192).contains(&n) && n.is_multiple_of(32),
                "invalid latent geometry"
            );
            Ok(n / 16)
        };
        let (iw, ih, ow, oh) = (size(2)?, size(3)?, size(4)?, size(5)?);
        ensure!(
            std::fs::metadata(&args[1])?.len() == (24 * ih * iw * 4) as u64,
            "invalid latent input length"
        );
        let raw = std::fs::read(&args[1])?;
        ensure!(raw.len() == 24 * ih * iw * 4, "latent length changed");
        let src = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect::<Vec<_>>();
        let start = std::time::Instant::now();
        let out = p_image_oss_metal::resample::resize_patchified(&src, ih, iw, oh, ow)?;
        let mut f = BufWriter::new(
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&args[6])?,
        );
        for x in &out {
            f.write_all(&x.to_le_bytes())?;
        }
        f.flush()?;
        println!(
            "{}",
            serde_json::json!({"elements":out.len(),"seconds":start.elapsed().as_secs_f64()})
        );
        return Ok(());
    }
    if args.first().is_some_and(|a| a == "condition") {
        ensure!(
            args.len() == 4,
            "usage: p-image-oss-metal condition ROOT PROMPT OUTPUT_F32"
        );
        let root = Path::new(&args[1]);
        return objc::rc::autoreleasepool(|| {
            let start = std::time::Instant::now();
            let gpu = Runtime::new()?;
            let ids = Runtime::tokenize_text(root, &args[2])?;
            let cond = gpu.condition_text(root, &ids, |_| {})?;
            let mut f = BufWriter::new(
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&args[3])?,
            );
            for v in cond {
                f.write_all(&v.to_le_bytes())?;
            }
            f.flush()?;
            println!(
                "{}",
                serde_json::json!({"tokens":ids.len(),"condition_seconds":start.elapsed().as_secs_f64(),"ids":ids})
            );
            Ok(())
        });
    }
    if args
        .first()
        .is_some_and(|a| matches!(a.as_str(), "render" | "refine-latent" | "upscale-latent"))
    {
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
        let root = Path::new(&args[1]);
        let checkpoint = Path::new(&args[2]);
        let (w, h) = (args[4].parse::<u32>()?, args[5].parse::<u32>()?);
        let seed = args[6].parse::<u64>()?;
        ensure!(
            (64..=8192).contains(&w)
                && (64..=8192).contains(&h)
                && w.is_multiple_of(32)
                && h.is_multiple_of(32),
            "invalid image geometry"
        );
        ensure!(!Path::new(&args[7]).exists(), "output already exists");
        if let Some(p) = args.get(latent_output_index) {
            ensure!(
                p != &args[7] && !Path::new(p).exists(),
                "latent output must be a distinct new file"
            );
        }
        let initial = if refine {
            let steps = args[9].parse::<usize>()?;
            ensure!((1..=7).contains(&steps), "refinement requires 1..=7 steps");
            let (sw, sh) = if upscale {
                (args[10].parse::<u32>()?, args[11].parse::<u32>()?)
            } else {
                (w, h)
            };
            ensure!(
                [sw, sh]
                    .iter()
                    .all(|v| (32..=8192).contains(v) && v.is_multiple_of(32)),
                "invalid source geometry"
            );
            let expected = sw as usize * sh as usize / 256 * 24 * 4;
            ensure!(
                std::fs::metadata(&args[8])?.len() == expected as u64,
                "initial latent geometry mismatch"
            );
            let raw = std::fs::read(&args[8])?;
            ensure!(raw.len() == expected, "initial latent length changed");
            let clean = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x))
                .collect::<Vec<_>>();
            ensure!(
                clean.iter().all(|x| x.is_finite()),
                "nonfinite initial latent"
            );
            let clean = p_image_oss_metal::resample::resize_patchified(
                &clean,
                sh as usize / 16,
                sw as usize / 16,
                h as usize / 16,
                w as usize / 16,
            )?;
            Some((clean, steps))
        } else {
            None
        };
        use p_image_oss_metal::native_metal::{SIGMAS, mix_refinement, validate_sigmas};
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
        return objc::rc::autoreleasepool(|| {
            let start = std::time::Instant::now();
            let gpu = Runtime::new()?;
            let ids = Runtime::tokenize_text(root, &args[3])?;
            ensure!(
                ids.len() + 4 + (h as usize * w as usize / 1024) <= 16640,
                "too many tokens"
            );
            let t = std::time::Instant::now();
            let cp = Checkpoint::open(checkpoint)?;
            let cond = gpu.condition_text(root, &ids, |i| {
                if i % 12 == 0 {
                    eprintln!("text layer {i}/36")
                }
            })?;
            let cond = cond
                .into_iter()
                .map(p_image_oss_metal::native_metal::bf16)
                .collect::<Vec<_>>();
            let text = gpu.refine_text(&cp, &cond)?;
            drop(cond);
            let condition_seconds = t.elapsed().as_secs_f64();
            let after_condition = native_options::memory_metrics();
            let t = std::time::Instant::now();
            let (mut video, audio) = gpu.initial_noise(h / 16, w / 16, seed)?;
            if let Some((clean, _)) = initial {
                mix_refinement(&mut video, &clean, sigmas[0])?;
            }
            let result = gpu.denoise_text(
                &cp,
                DenoiseInput {
                    text: &text,
                    video: &video,
                    audio: &audio,
                    height: h / 16,
                    width: w / 16,
                    resident_blocks: resident_blocks()?,
                    sigmas: &sigmas,
                },
                |i, s| eprintln!("denoise {i}/{steps}: {s:.3}s"),
            )?;
            let denoise_seconds = t.elapsed().as_secs_f64();
            let after_denoise = native_options::memory_metrics();
            drop(cp);
            drop(text);
            drop(video);
            drop(audio);
            if let Some(p) = args.get(latent_output_index) {
                let mut f = BufWriter::new(
                    std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(p)?,
                );
                for &x in &result.video {
                    f.write_all(&x.to_le_bytes())?;
                }
                f.flush()?;
            }
            let vae = root.join("vae");
            let decoded = gpu.decode_image(
                &vae.join("diffusion_pytorch_model.safetensors"),
                &vae.join("config.json"),
                &result.video,
                h as usize / 16,
                w as usize / 16,
                |i| {
                    if i % 12 == 0 {
                        eprintln!("VAE {i}/36")
                    }
                },
            )?;
            let decode_seconds = decoded.seconds;
            let after_decode = native_options::memory_metrics();
            let file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&args[7])?;
            let mut writer = BufWriter::new(file);
            decoded.rgb.write_to(&mut writer, image::ImageFormat::Png)?;
            writer.flush()?;
            let mut metrics = serde_json::json!({"width":w,"height":h,"seed":seed,"tokens":ids.len(),"steps":steps,"sigmas":sigmas,"condition_seconds":condition_seconds,"denoise_seconds":denoise_seconds,"decode_seconds":decode_seconds,"vae_tiles":decoded.tiles,"vae_overlap":decoded.overlap,"vae_batch":decoded.batch,"vae_precision":decoded.precision,"request_seconds":start.elapsed().as_secs_f64(),"steps_seconds":result.steps_seconds,"evaluated_layers":result.evaluated_layers,"residual_reuse_step":result.residual_reuse_step,"residual_reuse_requested":result.residual_reuse_requested,"residual_head_relative_l2":result.residual_head_relative_l2,"resident_blocks":result.resident_blocks,"q4_prefetch":result.q4_prefetch,"q4_cpu_mode":result.q4_cpu_mode,"prepare_seconds":result.prepare_seconds});
            // These are cumulative lifetime peaks, not independent phase peaks.
            metrics["memory_high_water_by_stage"] = serde_json::json!({"condition":after_condition,"denoise":after_denoise,"decode":after_decode});
            let memory = native_options::memory_metrics();
            metrics
                .as_object_mut()
                .unwrap()
                .extend(memory.as_object().unwrap().clone());
            if let Some(mut metadata) = publication {
                metadata["metrics"] = metrics.clone();
                let id = gallery::Gallery::open()?.register(
                    Path::new(&args[7]),
                    gallery::Source::current(),
                    metadata,
                    None,
                )?;
                metrics["gallery_id"] = serde_json::json!(id);
                metrics["output"] = serde_json::json!(args[7]);
            }
            println!("{metrics}");
            Ok(())
        });
    }
    if args.first().is_some_and(|a| a == "decode") {
        ensure!(
            args.len() == 7,
            "usage: p-image-oss-metal decode WEIGHTS CONFIG VIDEO_F32 WIDTH HEIGHT PNG"
        );
        let (w, h) = (args[4].parse::<usize>()?, args[5].parse::<usize>()?);
        ensure!(
            w.is_multiple_of(32) && h.is_multiple_of(32),
            "expected 32 pixel alignment"
        );
        let raw = std::fs::read(&args[3])?;
        ensure!(raw.len().is_multiple_of(4), "invalid latent bytes");
        let v = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect::<Vec<_>>();
        return objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let result = gpu.decode_image(
                Path::new(&args[1]),
                Path::new(&args[2]),
                &v,
                h / 16,
                w / 16,
                |i| {
                    if i % 6 == 0 {
                        eprintln!("decoder layer {i}/36");
                    }
                },
            )?;
            result.rgb.save(&args[6])?;
            println!(
                "{}",
                serde_json::json!({"width":w,"height":h,"layers":36,"decode_seconds":result.seconds,"vae_tiles":result.tiles,"vae_overlap":result.overlap,"vae_batch":result.batch,"vae_precision":result.precision})
            );
            Ok(())
        });
    }
    ensure!(
        matches!(args.len(), 3..=6)
            && match args.get(3).map(String::as_str) {
                None => args.len() == 3,
                Some("mlp") => args.len() == 4,
                Some("denoise" | "prepare") => args.len() == 6,
                Some(
                    "block"
                    | "stack"
                    | "tiles"
                    | "stage-tiles"
                    | "half-tiles"
                    | "ping-tiles"
                    | "direct-tiles"
                    | "ping-profile"
                    | "packed-profile"
                    | "q4-fused-profile"
                    | "half-range"
                    | "half-prepared"
                    | "half-shapes"
                    | "group-tiles"
                    | "attention-registers"
                    | "attention-mixed",
                ) => args.len() == 5,
                _ => false,
            },
        "usage: p-image-oss-metal CHECKPOINT ROWS OUTPUT_DIRECTORY [mlp | block INPUT_DIRECTORY | stack INPUT_DIRECTORY | tiles INPUT_DIRECTORY | denoise INPUT_DIRECTORY LATENT_WIDTH | prepare INPUT_DIRECTORY LATENT_WIDTH]"
    );
    let rows = args[1].parse::<u32>()?;
    let out = Path::new(&args[2]);
    std::fs::create_dir(out)?;
    objc::rc::autoreleasepool(|| {
        let cp = Checkpoint::open(Path::new(&args[0]))?;
        let gpu = Runtime::new()?;
        eprintln!("Native Metal device: {}", gpu.device_name());
        if args.get(3).is_some_and(|a| a == "prepare") {
            let input = Path::new(&args[4]);
            let width = args[5].parse::<u32>()?;
            let raw = std::fs::read(input.join("cond.bf16"))?;
            ensure!(raw.len().is_multiple_of(2), "invalid connector data");
            let cond = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|x| u16::from_le_bytes(*x))
                .collect::<Vec<_>>();
            let start = std::time::Instant::now();
            let text = gpu.refine_text(&cp, &cond)?;
            let refine_seconds = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let (video, audio) = gpu.initial_noise(rows, width, 42)?;
            let noise_seconds = start.elapsed().as_secs_f64();
            write_words(&out.join("text.bf16"), &text)?;
            for (name, data) in [("video.f32", video), ("audio.f32", audio)] {
                let mut f = BufWriter::new(File::create(out.join(name))?);
                for x in data {
                    f.write_all(&x.to_le_bytes())?;
                }
                f.flush()?;
            }
            println!(
                "{}",
                serde_json::json!({"text_tokens":text.len()/5376,"refine_seconds":refine_seconds,"noise_seconds":noise_seconds,"seed":42})
            );
            return Ok(());
        }
        if args.get(3).is_some_and(|a| a == "denoise") {
            // ROWS is the latent height in this diagnostic mode.
            let input = Path::new(&args[4]);
            let width = args[5].parse::<u32>()?;
            let read_f32 = |name: &str| -> Result<Vec<f32>> {
                let raw = std::fs::read(input.join(name))?;
                ensure!(raw.len().is_multiple_of(4), "invalid F32 data");
                Ok(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| f32::from_le_bytes(*x))
                    .collect())
            };
            let raw = std::fs::read(input.join("text.bf16"))?;
            ensure!(raw.len().is_multiple_of(2), "invalid text data");
            let text = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|x| u16::from_le_bytes(*x))
                .collect::<Vec<_>>();
            let video = read_f32("video.f32")?;
            let audio = read_f32("audio.f32")?;
            let t = std::time::Instant::now();
            let result = gpu.denoise_text(
                &cp,
                DenoiseInput {
                    text: &text,
                    video: &video,
                    audio: &audio,
                    height: rows,
                    width,
                    resident_blocks: resident_blocks()?,
                    sigmas: &p_image_oss_metal::native_metal::SIGMAS,
                },
                |step, seconds| eprintln!("native step {step}/8: {seconds:.3}s"),
            )?;
            let elapsed = t.elapsed().as_secs_f64();
            for (name, data) in [("video.f32", result.video), ("audio.f32", result.audio)] {
                let mut f = BufWriter::new(File::create(out.join(name))?);
                for x in data {
                    f.write_all(&x.to_le_bytes())?;
                }
                f.flush()?;
            }
            println!(
                "{}",
                serde_json::json!({"width":width*16,"height":rows*16,"steps":8,"blocks":400,
                "prepare_seconds":result.prepare_seconds,"resident_blocks":result.resident_blocks,"q4_prefetch":result.q4_prefetch,"q4_cpu_mode":result.q4_cpu_mode,"steps_seconds":result.steps_seconds,"denoise_seconds":elapsed})
            );
            return Ok(());
        }
        if args.get(3).is_some_and(|a| {
            matches!(
                a.as_str(),
                "block"
                    | "stack"
                    | "tiles"
                    | "stage-tiles"
                    | "half-tiles"
                    | "ping-tiles"
                    | "direct-tiles"
                    | "ping-profile"
                    | "packed-profile"
                    | "q4-fused-profile"
                    | "half-range"
                    | "half-prepared"
                    | "half-shapes"
                    | "group-tiles"
                    | "attention-registers"
                    | "attention-mixed"
            )
        }) {
            let input = Path::new(&args[4]);
            let words = |name: &str| -> Result<Vec<u16>> {
                let bytes = std::fs::read(input.join(format!("{name}.bf16")))?;
                ensure!(bytes.len() % 2 == 0, "invalid BF16 file");
                Ok(bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|x| u16::from_le_bytes(*x))
                    .collect())
            };
            let x = words("x")?;
            let cos = words("cos")?;
            let sin = words("sin")?;
            let mods = (0..6)
                .map(|i| words(&format!("mod-{i}")))
                .collect::<Result<Vec<_>>>()?;
            let raw = std::fs::read(input.join("rows.u32"))?;
            ensure!(raw.len() % 4 == 0, "invalid rows");
            let indices = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| u32::from_le_bytes(*x))
                .collect::<Vec<_>>();
            let start = std::time::Instant::now();
            let mut b = gpu.core_block(
                &cp,
                0,
                BlockInput {
                    tokens: rows,
                    x: &x,
                    rows: &indices,
                    cos: &cos,
                    sin: &sin,
                    modulation: std::array::from_fn(|i| mods[i].as_slice()),
                },
            )?;
            let prepare_ms = start.elapsed().as_secs_f64() * 1000.0;
            drop(x);
            drop(cos);
            drop(sin);
            drop(mods);
            drop(indices);
            drop(raw);
            if args[3] == "q4-fused-profile" {
                #[cfg(feature = "native-gemm-tuning")]
                {
                    println!("{}", gpu.benchmark_q4_fused(&cp, &mut b)?);
                    return Ok(());
                }
                #[cfg(not(feature = "native-gemm-tuning"))]
                anyhow::bail!("q4-fused-profile requires native-gemm-tuning");
            }
            if args[3] == "packed-profile" {
                #[cfg(feature = "native-gemm-tuning")]
                {
                    println!("{}", gpu.benchmark_packed_projection(&mut b)?);
                    return Ok(());
                }
                #[cfg(not(feature = "native-gemm-tuning"))]
                anyhow::bail!("packed-profile requires native-gemm-tuning");
            }
            if args[3] == "ping-profile" {
                #[cfg(feature = "native-gemm-tuning")]
                {
                    println!("{}", gpu.benchmark_projection_ping(&mut b)?);
                    return Ok(());
                }
                #[cfg(not(feature = "native-gemm-tuning"))]
                anyhow::bail!("ping-profile requires native-gemm-tuning");
            }
            if args[3] == "group-tiles" {
                #[cfg(feature = "native-gemm-tuning")]
                {
                    println!("{}", gpu.benchmark_group_tiles(&mut b)?);
                    return Ok(());
                }
                #[cfg(not(feature = "native-gemm-tuning"))]
                anyhow::bail!("group-tiles requires native-gemm-tuning");
            }
            if args[3] == "half-shapes" {
                #[cfg(feature = "native-gemm-tuning")]
                {
                    println!("{}", gpu.benchmark_half_shapes(&mut b)?);
                    return Ok(());
                }
                #[cfg(not(feature = "native-gemm-tuning"))]
                anyhow::bail!("half-shapes requires native-gemm-tuning");
            }
            if args[3] == "half-prepared" {
                #[cfg(feature = "native-gemm-tuning")]
                {
                    gpu.run_core_block(&mut b)?;
                    let reference = b.trace().output.to_vec();
                    let w = gpu.half_workspace(&b)?;
                    let mut stats = Vec::new();
                    for variant in [0, 2, 6, 7, 8] {
                        gpu.run_core_block_half(&mut b, &w, variant)?;
                        let mut changed = 0;
                        let mut nonfinite = 0;
                        let mut se = 0f64;
                        let mut norm = 0f64;
                        let mut max = 0f64;
                        for (&a, &b) in b.trace().output.iter().zip(&reference) {
                            let x = p_image_oss_metal::native_metal::from_bf16(a) as f64;
                            let y = p_image_oss_metal::native_metal::from_bf16(b) as f64;
                            changed += usize::from(a != b);
                            if !x.is_finite() || !y.is_finite() {
                                nonfinite += 1;
                                continue;
                            }
                            se += (x - y) * (x - y);
                            norm += y * y;
                            max = max.max((x - y).abs());
                        }
                        let mut base = Vec::new();
                        let mut half = Vec::new();
                        for i in 0..3 {
                            if i % 2 == 0 {
                                base.push(gpu.run_core_block(&mut b)?);
                                half.push(gpu.run_core_block_half(&mut b, &w, variant)?);
                            } else {
                                half.push(gpu.run_core_block_half(&mut b, &w, variant)?);
                                base.push(gpu.run_core_block(&mut b)?);
                            }
                        }
                        stats.push(serde_json::json!({"k_tile":([8,16,32][variant%3]),"mode":(if variant<3 {"prepared"}else if variant<6 {"inline"}else{"native-load"} ),"elements":reference.len(),"changed":changed,"nonfinite":nonfinite,"relative_l2":(se/norm).sqrt(),"max_abs":max,"baseline_ms":base,"half_ms":half}));
                    }
                    println!("{}", serde_json::json!({"tokens":rows,"trials":stats}));
                    return Ok(());
                }
                #[cfg(not(feature = "native-gemm-tuning"))]
                anyhow::bail!("half-prepared requires native-gemm-tuning");
            }
            if args[3] == "half-range" {
                #[cfg(feature = "native-gemm-tuning")]
                {
                    println!("{}", gpu.half_range(&mut b)?);
                    return Ok(());
                }
                #[cfg(not(feature = "native-gemm-tuning"))]
                anyhow::bail!("half-range requires native-gemm-tuning");
            }
            if args[3] == "attention-mixed" {
                #[cfg(feature = "native-gemm-tuning")]
                {
                    println!("{}", gpu.benchmark_attention_mixed(&mut b)?);
                    return Ok(());
                }
                #[cfg(not(feature = "native-gemm-tuning"))]
                anyhow::bail!("attention-mixed requires native-gemm-tuning");
            }
            if args[3] == "attention-registers" {
                #[cfg(feature = "native-gemm-tuning")]
                {
                    println!("{}", gpu.benchmark_attention_registers(&mut b)?);
                    return Ok(());
                }
                #[cfg(not(feature = "native-gemm-tuning"))]
                anyhow::bail!("attention-registers requires native-gemm-tuning");
            }
            if matches!(
                args[3].as_str(),
                "tiles"
                    | "stage-tiles"
                    | "half-tiles"
                    | "ping-tiles"
                    | "direct-tiles"
                    | "ping-profile"
                    | "packed-profile"
                    | "q4-fused-profile"
            ) {
                let tiles = (0..TILES.len())
                    .filter(|&i| {
                        args[3] == "tiles"
                            || i == 4
                            || (args[3] == "stage-tiles"
                                && (TILES[i].3.contains("_pad") || TILES[i].3.contains("_float")))
                            || (args[3] == "half-tiles" && TILES[i].3.contains("gemm_half"))
                            || (args[3] == "ping-tiles" && TILES[i].3.contains("gemm_ping"))
                            || (args[3] == "direct-tiles" && TILES[i].3.contains("gemm_direct"))
                    })
                    .collect::<Vec<_>>();
                ensure!(
                    args[3] == "tiles" || tiles.len() > 1,
                    "stage-tiles requires native-gemm-tuning"
                );
                gpu.run_core_block_variant(&mut b, true, tiles[0])?;
                let t = b.trace();
                let reference = [
                    t.h1,
                    t.attention,
                    t.residual1,
                    t.h2,
                    t.gate_value,
                    t.hidden,
                    t.mlp,
                    t.output,
                ]
                .map(|v| v.to_vec());
                let mut times = vec![Vec::new(); tiles.len()];
                let mut exact = vec![false; tiles.len()];
                let mut errors = Vec::new();
                for (i, e) in exact.iter_mut().enumerate() {
                    gpu.run_core_block_variant(&mut b, true, tiles[i])?;
                    let t = b.trace();
                    let actual = [
                        t.h1,
                        t.attention,
                        t.residual1,
                        t.h2,
                        t.gate_value,
                        t.hidden,
                        t.mlp,
                        t.output,
                    ];
                    *e = actual
                        .iter()
                        .zip(&reference)
                        .all(|(a, b)| *a == b.as_slice());
                    let mut stats = Vec::new();
                    for (a, b) in actual.iter().zip(&reference) {
                        let mut se = 0.;
                        let mut norm = 0.;
                        let mut max = 0f64;
                        let mut changed = 0usize;
                        let mut nonfinite = 0usize;
                        for (&a, &b) in a.iter().zip(b) {
                            let x = p_image_oss_metal::native_metal::from_bf16(a) as f64;
                            let y = p_image_oss_metal::native_metal::from_bf16(b) as f64;
                            changed += usize::from(a != b);
                            if !x.is_finite() || !y.is_finite() {
                                nonfinite += 1;
                                continue;
                            }
                            let d = x - y;
                            se += d * d;
                            norm += y * y;
                            max = max.max(d.abs());
                        }
                        stats.push(serde_json::json!({"elements":a.len(),"changed":changed,"nonfinite":nonfinite,"relative_l2":(se/norm.max(f64::MIN_POSITIVE)).sqrt(),"max_abs":max}));
                    }
                    errors.push(stats);
                }
                drop(reference);
                for round in 0..3 {
                    for i in 0..tiles.len() {
                        let i = if round % 2 == 0 {
                            i
                        } else {
                            tiles.len() - 1 - i
                        };
                        times[i].push(gpu.run_core_block_variant(&mut b, true, tiles[i])?);
                    }
                }
                for t in &mut times {
                    t.sort_by(f64::total_cmp);
                }
                println!(
                    "{}",
                    serde_json::json!({"tokens":rows,"tiles":tiles.iter().map(|&i|TILES[i]).collect::<Vec<_>>(),"exact":exact,"stage_errors":errors,
                    "median_ms":times.iter().map(|t|t[1]).collect::<Vec<_>>(),"times":times})
                );
                return Ok(());
            }
            if args[3] == "stack" {
                ensure!(cp.block_count() == 50, "expected 50 core blocks");
                let mut compute_ms = 0.0;
                let start = std::time::Instant::now();
                let mut block_ms = Vec::new();
                for i in 0..50 {
                    if i > 0 {
                        let tables = (0..6)
                            .map(|j| words(&format!("mod-{i}-{j}")))
                            .collect::<Result<Vec<_>>>()?;
                        gpu.advance_core_block(
                            &cp,
                            i,
                            &mut b,
                            std::array::from_fn(|j| tables[j].as_slice()),
                        )?;
                    }
                    let t = gpu.run_core_block(&mut b)?;
                    compute_ms += t;
                    block_ms.push(t);
                    if matches!(i, 0 | 9 | 24 | 49) {
                        write_words(&out.join(format!("stack-{}.bf16", i + 1)), b.trace().output)?;
                        eprintln!("core block {}/50", i + 1);
                    }
                }
                println!(
                    "{}",
                    serde_json::json!({"tokens":rows,"blocks":50,"compute_ms":compute_ms,
                    "stack_ms_including_load_and_checkpoints":start.elapsed().as_secs_f64()*1000.0+prepare_ms,
                    "block_ms":block_ms,"first_prepare_ms":prepare_ms})
                );
                return Ok(());
            }
            let warmup_ms = gpu.run_core_block(&mut b)?;
            let mut times = Vec::new();
            for _ in 0..3 {
                times.push(gpu.run_core_block(&mut b)?);
            }
            times.sort_by(f64::total_cmp);
            let trace = b.trace();
            for (name, data) in [
                ("h1", trace.h1),
                ("attention", trace.attention),
                ("residual1", trace.residual1),
                ("h2", trace.h2),
                ("mlp", trace.mlp),
                ("output", trace.output),
            ] {
                write_words(&out.join(format!("{name}.bf16")), data)?;
            }
            println!(
                "{}",
                serde_json::json!({"tokens":rows,"prepare_ms":prepare_ms,"warmup_ms":warmup_ms,"median_ms":times[1],"times":times})
            );
            return Ok(());
        }
        if args.get(3).is_some_and(|a| a == "mlp") {
            let mut p = gpu.mlp(&cp, 0, rows)?;
            let mut times = Vec::new();
            gpu.run_mlp(&mut p, 0, 0)?;
            for _ in 0..7 {
                times.push(gpu.run_mlp(&mut p, 0, 0)?);
            }
            times.sort_by(f64::total_cmp);
            for (name, data) in [("mlp", p.output()), ("swiglu", p.activation())] {
                write_words(&out.join(format!("{name}.bf16")), data)?;
            }
            println!(
                "{}",
                serde_json::json!({"projection":"mlp","expand_ms":p.expand_ms,"median_ms":times[3],"times":times})
            );
            return Ok(());
        }
        for name in ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"] {
            let mut p = gpu.projection(&cp, &format!("blocks.0.{name}"), rows)?;
            let mut times = std::array::from_fn::<_, { TILES.len() }, _>(|_| Vec::new());
            let mut errors = [0f64; TILES.len()];
            for (i, error) in errors.iter_mut().enumerate() {
                gpu.run(&mut p, i)?;
                *error = p.cpu_sample_error();
            }
            for round in 0..5 {
                for i in 0..TILES.len() {
                    let i = if round % 2 == 0 {
                        i
                    } else {
                        TILES.len() - 1 - i
                    };
                    times[i].push(gpu.run(&mut p, i)?);
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            let best = (0..TILES.len())
                .min_by(|&a, &b| times[a][2].total_cmp(&times[b][2]))
                .unwrap();
            gpu.run(&mut p, best)?;
            write_words(&out.join(format!("{name}.bf16")), p.output())?;
            println!(
                "{}",
                serde_json::json!({"projection":name,"shape":p.shape(),"expand_ms":p.expand_ms,
            "tiles":TILES,"median_ms":times.iter().map(|t|t[2]).collect::<Vec<_>>(),"times":&times[..],"cpu_sample_max_abs":&errors[..],"best":best})
            );
        }
        Ok(())
    })
}

fn write_words(path: &Path, data: &[u16]) -> Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    for chunk in data.chunks(16384) {
        let bytes = chunk
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        f.write_all(&bytes)?;
    }
    f.flush()?;
    Ok(())
}

fn resident_blocks() -> Result<usize> {
    match std::env::var("P_IMAGE_RESIDENT_BLOCKS") {
        Ok(v) => {
            let n = v.parse::<usize>()?;
            ensure!(n <= 16, "P_IMAGE_RESIDENT_BLOCKS must be 0..16");
            Ok(n)
        }
        Err(std::env::VarError::NotPresent) => Ok(0),
        Err(e) => Err(e.into()),
    }
}
