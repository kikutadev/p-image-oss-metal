//! Low-level rendering, conditioning, latent resizing and VAE decoding.
use super::{gallery, native_options, resident_blocks};
use anyhow::{Result, ensure};
use p_image_oss_metal::{
    checkpoint::Checkpoint,
    native_metal::{DenoiseInput, Runtime},
};
use std::{
    io::{BufWriter, Write},
    path::Path,
};

pub(super) fn resize_latent(args: &[String]) -> Result<()> {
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
    Ok(())
}

pub(super) fn condition(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 4,
        "usage: p-image-oss-metal condition ROOT PROMPT OUTPUT_F32"
    );
    let root = Path::new(&args[1]);
    objc::rc::autoreleasepool(|| {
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
    })
}

pub(super) fn render(args: &[String], publication: Option<serde_json::Value>) -> Result<()> {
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
    objc::rc::autoreleasepool(|| {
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
    })
}

pub(super) fn decode(args: &[String]) -> Result<()> {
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
    objc::rc::autoreleasepool(|| {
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
    })
}
