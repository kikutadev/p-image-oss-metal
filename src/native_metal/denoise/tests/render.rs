//! Full-render and shortened-schedule qualification.
use super::*;

// Full prompt-to-PNG qualification, deliberately test-only. The CLI
// preset and public environment variables remain unchanged.
#[test]
#[ignore = "requires installed Q4 weights and full high-resolution render"]
fn q4_fragment_full_render() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        use std::io::{BufWriter, Write};
        use std::path::PathBuf;
        let root = PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let checkpoint = PathBuf::from(std::env::var("P_IMAGE_TEST_CHECKPOINT")?);
        let output = PathBuf::from(std::env::var("P_IMAGE_TEST_OUTPUT")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let route = std::env::var("P_IMAGE_TEST_FULL_FRAGMENT")?;
        let large = std::env::var("P_IMAGE_TEST_FULL_8MP").as_deref() == Ok("1");
        let (w, h, seed) = if large {
            (3456, 2304, 173)
        } else {
            (1664, 2432, 42)
        };
        ensure!(
            matches!(
                route.as_str(),
                "baseline" | "fused" | "wide-n" | "fused-wide-n" | "native"
            ),
            "unknown fragment route"
        );
        std::fs::create_dir(&output)?;
        let start = Instant::now();
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 5;
        if route != "native" {
            gpu.set_fragment_gate_for_test(None);
        }
        if !matches!(route.as_str(), "wide-n" | "native") {
            let opts = CompileOptions::new();
            opts.set_language_version(MTLLanguageVersion::V3_1);
            opts.set_fast_math_enabled(false);
            let lib = gpu
                .device
                .new_library_with_source(
                    concat!("#define NATIVE_GEMM_TUNING 1\n", projection_source!()),
                    &opts,
                )
                .map_err(anyhow::Error::msg)?;
            let f = lib
                .get_function("gemm_fragment_packed")
                .map_err(anyhow::Error::msg)?;
            let baseline = gpu
                .device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(anyhow::Error::msg)?;
            if route != "fused-wide-n" {
                gpu.set_fragment_reuse_for_test(baseline, 128);
            }
            if matches!(route.as_str(), "fused" | "fused-wide-n") {
                let name = "gemm_fragment_gate";
                let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
                let pipeline = gpu
                    .device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)?;
                gpu.set_fragment_gate_for_test(Some(pipeline));
            }
        }
        let t = Instant::now();
        let cp = Checkpoint::open(&checkpoint)?;
        ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
        let ids = Runtime::tokenize_text(&root, &prompt)?;
        let cond = gpu
            .condition_text(&root, &ids, |_| {})?
            .into_iter()
            .map(bf16)
            .collect::<Vec<_>>();
        let text = gpu.refine_text(&cp, &cond)?;
        drop(cond);
        let condition_seconds = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let (video, audio) = gpu.initial_noise(h / 16, w / 16, seed)?;
        let omitted = match std::env::var("P_IMAGE_TEST_OMIT_STEP") {
            Ok(value) => value
                .split(',')
                .map(str::parse::<usize>)
                .collect::<std::result::Result<Vec<_>, _>>()?,
            Err(std::env::VarError::NotPresent) => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        ensure!(
            omitted.is_empty() || std::env::var_os("P_IMAGE_RESIDUAL_REUSE_STEP").is_none(),
            "do not combine shortened schedule and residual reuse"
        );
        let sigmas = shortened_schedule(&omitted)?;
        let steps = sigmas.len() - 1;
        let result = gpu.denoise_text(
            &cp,
            DenoiseInput {
                text: &text,
                video: &video,
                audio: &audio,
                height: h / 16,
                width: w / 16,
                resident_blocks: 0,
                sigmas: &sigmas,
            },
            |i, s| eprintln!("denoise {i}/{steps}: {s:.3}s"),
        )?;
        let denoise_seconds = t.elapsed().as_secs_f64();
        let skipped = if result.residual_reuse_step.is_some() {
            30
        } else {
            0
        };
        ensure!(
            result.evaluated_layers == steps * 50 - skipped,
            "unexpected evaluated layer count"
        );
        drop(cp);
        drop(text);
        drop(video);
        drop(audio);
        let mut writer = BufWriter::new(std::fs::File::create(output.join("latent.f32"))?);
        for v in &result.video {
            writer.write_all(&v.to_le_bytes())?;
        }
        writer.flush()?;
        drop(writer);
        let vae = root.join("vae");
        let decoded = gpu.decode_image(
            &vae.join("diffusion_pytorch_model.safetensors"),
            &vae.join("config.json"),
            &result.video,
            h as usize / 16,
            w as usize / 16,
            |i| {
                if i % 12 == 0 {
                    eprintln!("VAE {i}/36");
                }
            },
        )?;
        let mut writer = BufWriter::new(std::fs::File::create(output.join("output.png"))?);
        decoded.rgb.write_to(&mut writer, image::ImageFormat::Png)?;
        writer.flush()?;
        println!(
            "{}",
            serde_json::json!({"route":route,"width":w,"height":h,"seed":seed,"tokens":ids.len(),"steps":steps,"sigmas":sigmas,"omitted_steps":omitted,"evaluated_layers":result.evaluated_layers,"residual_reuse_step":result.residual_reuse_step,"residual_reuse_requested":result.residual_reuse_requested,"residual_head_relative_l2":result.residual_head_relative_l2,"condition_seconds":condition_seconds,"denoise_seconds":denoise_seconds,"decode_seconds":decoded.seconds,"request_seconds":start.elapsed().as_secs_f64(),"steps_seconds":result.steps_seconds,"prepare_seconds":result.prepare_seconds,"vae_tiles":decoded.tiles,"vae_overlap":decoded.overlap,"vae_batch":decoded.batch,"vae_precision":decoded.precision})
        );
        Ok(())
    })
}

// One-based original schedule indices, never remove the first/last step.
// Non-adjacent omissions preserve an exact model evaluation between skips.
fn shortened_schedule(omitted: &[usize]) -> Result<Vec<f64>> {
    ensure!(
        omitted.len() <= 2
            && omitted.iter().all(|s| (2..=7).contains(s))
            && omitted.windows(2).all(|w| w[1] > w[0] + 1),
        "omit at most two sorted, non-adjacent interior steps"
    );
    let sigmas = SIGMAS
        .iter()
        .enumerate()
        .filter_map(|(i, &sigma)| (!omitted.contains(&(i + 1))).then_some(sigma))
        .collect::<Vec<_>>();
    validate_sigmas(&sigmas)?;
    Ok(sigmas)
}

#[test]
fn shortened_schedule_preserves_endpoints_and_exact_anchors() -> Result<()> {
    assert_eq!(shortened_schedule(&[])?, SIGMAS);
    assert_eq!(
        shortened_schedule(&[4, 6])?,
        vec![
            SIGMAS[0], SIGMAS[1], SIGMAS[2], SIGMAS[4], SIGMAS[6], SIGMAS[7], 0.
        ]
    );
    for bad in [
        &[0][..],
        &[1],
        &[8],
        &[9],
        &[4, 4],
        &[5, 4],
        &[4, 5],
        &[2, 4, 6],
    ] {
        assert!(shortened_schedule(bad).is_err());
    }
    Ok(())
}
