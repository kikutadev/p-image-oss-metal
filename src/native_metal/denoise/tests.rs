//! Scheduler regression tests and opt-in actual-weight research.
use super::*;

#[test]
fn head_distance_is_zero_for_equal_and_detects_changes() -> Result<()> {
    let a = vec![bf16(1.0); 195];
    assert_eq!(head_distance(&a, &a)?, 0.);
    let b = vec![bf16(1.25); 195];
    assert_eq!(head_distance(&a, &b)?, 0.25);
    assert!(head_distance(&a, &b[..2]).is_err());
    Ok(())
}
#[test]
fn middle_residual_preserves_fp32_difference_and_bf16_boundary() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        let a = (0..1027)
            .map(|i| bf16((i % 63 - 31) as f32 * 0.125))
            .collect::<Vec<_>>();
        let b = (0..1027)
            .map(|i| bf16((i % 37 - 18) as f32 * 0.03125))
            .collect::<Vec<_>>();
        let x = (0..1027)
            .map(|i| bf16((i % 101 - 50) as f32 * 0.0625))
            .collect::<Vec<_>>();
        let expected = x
            .iter()
            .zip(&a)
            .zip(&b)
            .map(|((&x, &a), &b)| bf16(from_bf16(x) + (from_bf16(b) - from_bf16(a))))
            .collect::<Vec<_>>();
        let aa = gpu.upload(words_as_bytes(&a))?;
        let bb = gpu.upload(words_as_bytes(&b))?;
        let xx = gpu.upload(words_as_bytes(&x))?;
        let n = x.len() as u32;
        gpu.dispatch(
            &gpu.denoiser.apply_delta,
            &[&xx, &aa, &bb],
            Shape { m: n, n: 0, k: 0 },
            groups(n.div_ceil(128)),
            128,
        )?;
        assert_eq!(read_words(&xx), expected);
        Ok(())
    })
}
struct NativeFixture {
    tokens: u32,
    x: Vec<u16>,
    rows: Vec<u32>,
    cos: Vec<u16>,
    sin: Vec<u16>,
}
fn native_fixture(
    gpu: &Runtime,
    cp: &Checkpoint,
    root: &std::path::Path,
    prompt: &str,
    width: u32,
    height: u32,
    seed: u64,
) -> Result<NativeFixture> {
    let ids = Runtime::tokenize_text(root, prompt)?;
    let cond = gpu
        .condition_text(root, &ids, |_| {})?
        .into_iter()
        .map(bf16)
        .collect::<Vec<_>>();
    let text = gpu.refine_text(cp, &cond)?;
    drop(cond);
    let (h, w) = (height / 16, width / 16);
    let (rows, cos, sin) = rotary(ids.len(), h, w);
    let tokens = rows.len() as u32;

    let (video, audio) = gpu.initial_noise(h, w, seed)?;
    let (vp, ap) = (
        gpu.head(cp, "video_patch_proj", H, 96)?,
        gpu.head(cp, "audio_patch_proj", H, 32)?,
    );
    let x = gpu.buffer(tokens as usize * H * 2)?;
    let video = gpu.upload(fbytes(&video))?;
    let audio = gpu.upload(fbytes(&audio))?;
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), x.contents().cast::<u16>(), text.len());
    }
    gpu.submit(|cb| {
        for (sample, head, m, n, k) in [
            (&audio, &ap, 4, 32, ids.len() as u32),
            (&video, &vp, h * w / 4, 96, ids.len() as u32 + 4),
        ] {
            Runtime::encode(
                cb,
                &gpu.denoiser.patch,
                &[sample, &head.w, &head.b, &x],
                Shape { m, n, k },
                groups((m * H as u32).div_ceil(4)),
                128,
            );
        }
    })?;
    let x = read_words(&x).to_vec();
    Ok(NativeFixture {
        tokens,
        x,
        rows,
        cos,
        sin,
    })
}

// Full prompt-to-PNG qualification, deliberately test-only. The CLI
// preset and public environment variables remain unchanged.
#[cfg(not(feature = "native-gemm-tuning"))]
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
#[cfg(not(feature = "native-gemm-tuning"))]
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

#[cfg(not(feature = "native-gemm-tuning"))]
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

// Exercise the all-cached scheduler at a bounded real-model prefix; no
// streaming weight set is available, so a refill would fail this test.
#[cfg(not(feature = "native-gemm-tuning"))]
#[test]
#[ignore = "requires actual Q4 checkpoint"]
fn q4_all_cached_prefix_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 5;
        let NativeFixture {
            tokens,
            x,
            rows,
            cos,
            sin,
        } = native_fixture(&gpu, &cp, &root, &prompt, 1664, 2432, 42)?;
        let embeddings = time_embedding(&cp, &SIGMAS)?;
        let layers = 8;
        let run = |count: usize| -> Result<(Vec<Vec<u16>>, Vec<f64>, f64)> {
            let start = Instant::now();
            let mods = modulation(&cp, 0, &embeddings[0])?;
            let mut b = gpu.core_block_render(
                &cp,
                BlockInput {
                    tokens,
                    x: &x,
                    rows: &rows,
                    cos: &cos,
                    sin: &sin,
                    modulation: std::array::from_fn(|i| mods[i].as_slice()),
                },
            )?;
            gpu.reserve_cached_workspace(&mut b)?;
            if count > 0 && gpu.device.recommended_working_set_size() <= 32 * (1u64 << 30) {
                ensure!(
                    gpu.cache_core_weights(&cp, &b, 50, 50).is_err(),
                    "oversized full cache should be rejected"
                );
            }
            let resident = gpu.cache_core_weights(&cp, &b, count, layers)?;
            let mut spare = if count == 0 {
                Some(gpu.spare_cpu_weights(&b)?)
            } else {
                None
            };
            let setup = start.elapsed().as_secs_f64();
            let mut outputs = Vec::new();
            let mut times = Vec::new();
            for (i, emb) in embeddings.iter().take(2).enumerate() {
                let start = Instant::now();
                if i > 0 {
                    let mods = modulation(&cp, 0, emb)?;
                    let mods = std::array::from_fn(|i| mods[i].as_slice());
                    if let Some(first) = resident.first() {
                        gpu.select_cached_core(&mut b, first, mods)?;
                    } else {
                        gpu.restart_core_block(&cp, &mut b, mods)?;
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            x.as_ptr(),
                            b.x.contents().cast::<u16>(),
                            x.len(),
                        );
                    }
                }
                gpu.run_denoise_layers(
                    &cp, &mut b, &resident, &mut None, &mut spare, &mut None, emb, layers,
                )?;
                times.push(start.elapsed().as_secs_f64());
                outputs.push(read_words(&b.output).to_vec());
            }
            Ok((outputs, times, setup))
        };
        let (a, at, asetup) = run(0)?;
        let (b, bt, bsetup) = run(layers)?;
        ensure!(a == b, "cached path changed output");
        println!(
            "{}",
            serde_json::json!({"layers":layers,"passes":2,"tokens":tokens,"exact_words":a.iter().map(Vec::len).sum::<usize>(),"stream_seconds":at,"cached_seconds":bt,"stream_setup":asetup,"cached_setup":bsetup,"recommended_bytes":gpu.device.recommended_working_set_size()})
        );
        Ok(())
    })
}

// Production gate selection, with an optional separate-route control.
#[cfg(not(feature = "native-gemm-tuning"))]
#[test]
#[ignore = "requires actual 8MP Q4 checkpoint"]
fn q4_native_gate_stack_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 5;
        let baseline = std::env::var("P_IMAGE_TEST_GATE_BASELINE").as_deref() == Ok("1");
        if baseline {
            gpu.set_fragment_gate_for_test(None);
        }
        let NativeFixture {
            tokens,
            x,
            rows,
            cos,
            sin,
        } = native_fixture(&gpu, &cp, &root, &prompt, 3456, 2304, 173)?;
        let emb = time_embedding(&cp, &SIGMAS)?;
        let mods = modulation(&cp, 0, &emb[0])?;
        let mut b = gpu.core_block_render(
            &cp,
            BlockInput {
                tokens,
                x: &x,
                rows: &rows,
                cos: &cos,
                sin: &sin,
                modulation: std::array::from_fn(|i| mods[i].as_slice()),
            },
        )?;
        let compact = b.gate_compact_for_test();
        ensure!(compact != baseline, "expected native M1 Max gate selection");
        let mut spare = Some(gpu.spare_cpu_weights(&b)?);
        let start = Instant::now();
        gpu.run_denoise_layers(
            &cp,
            &mut b,
            &[],
            &mut None,
            &mut spare,
            &mut None,
            &emb[0],
            8,
        )?;
        let seconds = start.elapsed().as_secs_f64();
        let hash = read_words(&b.output)
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .fold(0xcbf29ce484222325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
        println!(
            "{}",
            serde_json::json!({"tokens":tokens,"layers":8,"compact_gate":compact,"seconds":seconds,"output_hash":format!("{hash:016x}")})
        );
        Ok(())
    })
}

// Dedicated real attention comparison: no unrelated GEMM pipeline sweeps.
#[cfg(not(feature = "native-gemm-tuning"))]
#[test]
#[ignore = "requires actual Q4 checkpoint and high-resolution conditioning"]
fn q4_attention_stage_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 5;
        let (width, height) = if std::env::var("P_IMAGE_TEST_TILED_4MP").as_deref() == Ok("1") {
            (1664, 2432)
        } else {
            (3456, 2304)
        };
        let NativeFixture {
            tokens,
            x,
            rows,
            cos,
            sin,
        } = native_fixture(&gpu, &cp, &root, &prompt, width, height, 173)?;
        let emb = time_embedding(&cp, &SIGMAS)?;
        let mods = modulation(&cp, 0, &emb[0])?;
        let mut b = gpu.core_block(
            &cp,
            0,
            BlockInput {
                tokens,
                x: &x,
                rows: &rows,
                cos: &cos,
                sin: &sin,
                modulation: std::array::from_fn(|i| mods[i].as_slice()),
            },
        )?;
        gpu.split_projections = true;
        gpu.run_core_block(&mut b)?;
        let opts = CompileOptions::new();
        opts.set_language_version(MTLLanguageVersion::V3_1);
        opts.set_fast_math_enabled(false);
        let l = gpu
            .device
            .new_library_with_source(
                concat!(
                    "#define NATIVE_GEMM_TUNING 1\n",
                    projection_source!(),
                    "\n",
                    block_source!()
                ),
                &opts,
            )
            .map_err(anyhow::Error::msg)?;
        if std::env::var("P_IMAGE_TEST_ATTENTION_DROP").as_deref() == Ok("1") {
            let specs = [
                ("attention_drop8", 8),
                ("attention_drop12", 12),
                ("attention_drop16", 16),
            ];
            let pipelines = specs
                .iter()
                .map(|(name, _)| {
                    let f = l.get_function(name).map_err(anyhow::Error::msg)?;
                    gpu.device
                        .new_compute_pipeline_state_with_function(&f)
                        .map_err(anyhow::Error::msg)
                })
                .collect::<Result<Vec<_>>>()?;
            let candidates = specs
                .iter()
                .zip(&pipelines)
                .map(|((name, bits), p)| (*name, p, *bits))
                .collect::<Vec<_>>();
            return gpu.benchmark_attention_drop(&b, &candidates);
        }
        let wider = std::env::var("P_IMAGE_TEST_ATTENTION_WIDER").as_deref() == Ok("1");
        let specs = if wider {
            [
                ("attention_float_stage8_skip", 8),
                ("attention_float_stage12_skip", 12),
                ("attention_float_stage16_skip", 16),
            ]
        } else {
            [
                ("attention_float_stage8_skip", 8),
                ("attention_reuse_stage8", 8),
                ("attention_reuse_stage4", 4),
            ]
        };
        let pipelines = specs
            .iter()
            .map(|(n, _)| {
                let f = l.get_function(n).map_err(anyhow::Error::msg)?;
                gpu.device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)
            })
            .collect::<Result<Vec<_>>>()?;
        let trials = specs
            .iter()
            .zip(&pipelines)
            .map(|((n, g), p)| (*n, p, *g))
            .collect::<Vec<_>>();
        gpu.benchmark_attention_staging(&b, &trials)
    })
}

// Uses the same production kernels and activation reuse as public generation.
// No tuning-only build, fixture from another runtime, or reduced image size.
#[cfg(not(feature = "native-gemm-tuning"))]
#[test]
#[ignore = "requires installed Q4 components and real high-resolution prompt"]
fn q4_wide_attention_native_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 3;
        let width = 3456;
        let height = 2304;
        let NativeFixture {
            tokens,
            x,
            rows,
            cos,
            sin,
        } = native_fixture(&gpu, &cp, &root, &prompt, width, height, 173)?;
        ensure!(tokens >= 7863, "expected real high-resolution input");
        let emb = time_embedding(&cp, &SIGMAS)?;
        // Compile only the previously implemented candidate in a separate
        // diagnostic library. The renderer itself remains the ordinary
        // production build, with unchanged activation reuse and recovery.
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
            .get_function("gemm_half_shape_wideload8_ping")
            .map_err(anyhow::Error::msg)?;
        let candidate = gpu
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(anyhow::Error::msg)?;
        let baseline = gpu.replace_prepared_gemm_for_test(candidate.clone());
        let mut expected = None;
        // A/B/C/D/D/C/B/A. Separate each candidate and their combination.
        for (wide, wide_gemm) in [
            (false, false),
            (true, false),
            (false, true),
            (true, true),
            (true, true),
            (false, true),
            (true, false),
            (false, false),
        ] {
            gpu.wide_attention = Some(wide);
            gpu.replace_prepared_gemm_for_test(if wide_gemm {
                candidate.clone()
            } else {
                baseline.clone()
            });
            let (elapsed, output) = objc::rc::autoreleasepool(|| -> Result<_> {
                let mods = modulation(&cp, 0, &emb[0])?;
                let mut b = gpu.core_block_render(
                    &cp,
                    BlockInput {
                        tokens,
                        x: &x,
                        rows: &rows,
                        cos: &cos,
                        sin: &sin,
                        modulation: std::array::from_fn(|i| mods[i].as_slice()),
                    },
                )?;
                let mut spare = Some(gpu.spare_cpu_weights(&b)?);
                let start = Instant::now();
                gpu.run_denoise_layers(
                    &cp,
                    &mut b,
                    &[],
                    &mut None,
                    &mut spare,
                    &mut None,
                    &emb[0],
                    4,
                )?;
                Ok((
                    start.elapsed().as_secs_f64(),
                    read_words(&b.output).to_vec(),
                ))
            })?;
            if let Some(ref a) = expected {
                assert_eq!(a, &output, "wide {wide}, wide_gemm {wide_gemm}");
            } else {
                expected = Some(output);
            }
            println!(
                "{}",
                serde_json::json!({"wide":wide,"wide_gemm":wide_gemm,"width":width,"height":height,"tokens":tokens,"layers":4,"seconds":elapsed,"exact_elements":tokens as usize*H})
            );
        }
        Ok(())
    })
}

#[cfg(not(feature = "native-gemm-tuning"))]
#[test]
#[ignore = "requires actual 8MP Q4 model and prompt"]
fn q4_tiled_staging_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 4;
        gpu.set_fragment_gate_for_test(None);
        let small = std::env::var("P_IMAGE_TEST_TILED_4MP").as_deref() == Ok("1");
        let (width, height) = if small { (1664, 2432) } else { (3456, 2304) };
        let NativeFixture {
            tokens,
            x,
            rows,
            cos,
            sin,
        } = native_fixture(&gpu, &cp, &root, &prompt, width, height, 173)?;
        ensure!(
            tokens >= if small { 3952 } else { 7863 },
            "expected high-resolution prompt"
        );
        let emb = time_embedding(&cp, &SIGMAS)?;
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
        let names = [
            "gemm_half_tile_both8",
            "gemm_tile8_stage8_ping",
            "gemm_tile8_stage16",
            "gemm_tile8_stage16_ping",
            "gemm_tile8_stage32",
            "gemm_tile8_rect128_64_g8",
            "gemm_tile8_rect64_128_g8",
            "gemm_tile8_rect128_64_g4",
            "gemm_tile8_rect64_128_g4",
            "gemm_tile8_direct_a",
            "gemm_tile8_direct_b",
            "gemm_tile8_direct_ab",
            "gemm_tile8_native",
            "gemm_tile8_stripe8",
            "gemm_tile8_stripe16",
            "gemm_tile8_pad0",
            "gemm_tile8_pad16",
            "gemm_tile8_pad24",
            "gemm_pair_a",
            "gemm_pair_b",
            "gemm_pair_store",
            "gemm_pair_all",
            "gemm_pair_all_pad0",
            "gemm_tile8_g8_m",
            "gemm_tile8_g8_n",
            "gemm_tile8_g4_m",
            "gemm_tile8_g4_n",
            "gemm_tile8_g16",
            "gemm_lookahead_before",
            "gemm_lookahead_after",
            "gemm_lookahead_fragments",
            "gemm_lookahead_pad0",
            "gemm_fragment_packed",
            "gemm_fragment_packed_wide_m",
            "gemm_fragment_packed_wide_n",
            "gemm_fragment_packed_walk",
            "gemm_fragment_packed_pair",
        ];
        let pipelines = names
            .iter()
            .map(|name| {
                let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
                gpu.device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)
            })
            .collect::<Result<Vec<_>>>()?;
        if std::env::var("P_IMAGE_TEST_PAIR_PROJECTIONS").as_deref() == Ok("1") {
            let current_gate =
                std::env::var("P_IMAGE_TEST_GATE_FRAGMENT").as_deref() == Ok("current");
            let fragment_gate_mode =
                std::env::var("P_IMAGE_TEST_GATE_FRAGMENT").unwrap_or_default();
            let fragment_gate = matches!(fragment_gate_mode.as_str(), "1" | "split-m" | "current");
            let split_m = fragment_gate_mode == "split-m";
            let wide_pipeline =
                std::env::var("P_IMAGE_TEST_FRAGMENT_TARGETS").as_deref() == Ok("wide-pipeline");
            let specialized =
                std::env::var("P_IMAGE_TEST_FRAGMENT_TARGETS").as_deref() == Ok("specialized");
            let targets = wide_pipeline
                || specialized
                || std::env::var("P_IMAGE_TEST_FRAGMENT_TARGETS").as_deref() == Ok("1");
            if fragment_gate || targets {
                gpu.q4_direct = 5;
                if !wide_pipeline && !specialized && !current_gate {
                    gpu.set_fragment_reuse_for_test(pipelines[32].clone(), 128);
                }
            }
            let mods = modulation(&cp, 0, &emb[0])?;
            let mut b = gpu.core_block(
                &cp,
                0,
                BlockInput {
                    tokens,
                    x: &x,
                    rows: &rows,
                    cos: &cos,
                    sin: &sin,
                    modulation: std::array::from_fn(|i| mods[i].as_slice()),
                },
            )?;
            gpu.split_projections = true;
            gpu.run_core_block(&mut b)?;
            let focused = std::env::var("P_IMAGE_TEST_PAIR_FOCUS").as_deref() == Ok("1");
            let groups = std::env::var("P_IMAGE_TEST_TILED_GROUPS").as_deref() == Ok("1");
            let lookahead = std::env::var("P_IMAGE_TEST_LOOKAHEAD").as_deref() == Ok("1");
            let fragments = std::env::var("P_IMAGE_TEST_FRAGMENT_PACK").as_deref() == Ok("1");
            let reuse = std::env::var("P_IMAGE_TEST_FRAGMENT_REUSE").as_deref() == Ok("1");
            let indices: &[usize] = if fragments && reuse {
                &[32, 33, 34, 35, 36]
            } else if fragments {
                &[0, 30, 32]
            } else if lookahead && focused {
                &[0, 1, 30]
            } else if lookahead {
                &[0, 1, 28, 29, 30, 31]
            } else if groups && focused {
                &[0, 25, 26]
            } else if groups {
                &[0, 23, 24, 25, 26, 27]
            } else if focused {
                &[0, 18, 20, 22]
            } else {
                &[0, 18, 19, 20, 21, 22]
            };
            let trials = indices
                .iter()
                .map(|&i| {
                    (
                        names[i],
                        &pipelines[i],
                        match i {
                            23 | 24 => 256,
                            33 | 34 => 64,
                            27 => 512,
                            _ => 128,
                        },
                    )
                })
                .collect::<Vec<_>>();
            let m = std::env::var("P_IMAGE_TEST_PAIR_ROWS")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1024);
            if fragment_gate || std::env::var("P_IMAGE_TEST_GATE_TILED").as_deref() == Ok("1") {
                let f = lib
                    .get_function(if split_m {
                        "gemm_fragment_gate_split_m"
                    } else if fragment_gate {
                        "gemm_fragment_gate"
                    } else {
                        "gemm_gate_tiled_half"
                    })
                    .map_err(anyhow::Error::msg)?;
                let pipeline = gpu
                    .device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)?;
                return gpu.benchmark_fused_tiled_gate(&b, &pipeline, m, fragment_gate, split_m);
            }
            if targets {
                let specs: &[(&str, u64)] = if specialized {
                    &[
                        ("gemm_fragment_packed_wide_n", 64),
                        ("gemm_fragment_wide_n_specialized", 64),
                    ]
                } else if wide_pipeline {
                    &[
                        ("gemm_fragment_packed_wide_n", 64),
                        ("gemm_fragment_packed_wide_n_pair", 64),
                        ("gemm_fragment_packed_wide_n_walk", 64),
                        ("gemm_fragment_packed_wide_n_prefetch", 64),
                    ]
                } else {
                    &[
                        ("gemm_fragment_packed", 128),
                        ("gemm_fragment_packed_wide_n", 64),
                        ("gemm_fragment_packed_stripe1", 128),
                        ("gemm_fragment_packed_stripe8", 128),
                        ("gemm_fragment_packed_stripe16", 128),
                    ]
                };
                let candidates = specs
                    .iter()
                    .map(|(name, _)| {
                        let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
                        gpu.device
                            .new_compute_pipeline_state_with_function(&f)
                            .map_err(anyhow::Error::msg)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let trials = specs
                    .iter()
                    .zip(&candidates)
                    .map(|((name, threads), p)| (*name, p, *threads))
                    .collect::<Vec<_>>();
                return gpu.benchmark_paired_projections(&b, &trials, m, None);
            }
            let packers = if fragments {
                Some(["fragment_pack_a", "fragment_pack_b"].map(|name| {
                    let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
                    gpu.device
                        .new_compute_pipeline_state_with_function(&f)
                        .map_err(anyhow::Error::msg)
                }))
            } else {
                None
            };
            let packers = match packers {
                Some([a, b]) => Some((a?, b?)),
                None => None,
            };
            return gpu.benchmark_paired_projections(
                &b,
                &trials,
                m,
                packers.as_ref().map(|(a, b)| (a, b)),
            );
        }
        let mut expected = None;
        let focused = std::env::var("P_IMAGE_TEST_TILED_FOCUSED").as_deref() == Ok("1");
        let rect = std::env::var("P_IMAGE_TEST_TILED_RECT").as_deref() == Ok("1");
        let access = std::env::var("P_IMAGE_TEST_TILED_ACCESS").as_deref() == Ok("1");
        let stripe = std::env::var("P_IMAGE_TEST_TILED_STRIPE").as_deref() == Ok("1");
        let pad = std::env::var("P_IMAGE_TEST_TILED_PAD").as_deref() == Ok("1");
        let profile = std::env::var("P_IMAGE_TEST_PHASE_PROFILE").as_deref() == Ok("1");
        let attn = std::env::var("P_IMAGE_TEST_ATTENTION_STAGE").as_deref() == Ok("1");
        let attn_names = [
            "attention_register8_pad8",
            "attention_float_stage8",
            "attention_float_stage4",
            "attention_float_stage8_pad0",
            "attention_float_stage8_skip",
            "attention_skip_rescale",
            "attention_float_native8",
            "attention_float_tile8",
            "attention_float_tile_native8",
        ];
        let attn_pipelines = if attn || profile {
            let l = gpu
                .device
                .new_library_with_source(
                    concat!(
                        "#define NATIVE_GEMM_TUNING 1\n",
                        projection_source!(),
                        "\n",
                        block_source!()
                    ),
                    &opts,
                )
                .map_err(anyhow::Error::msg)?;
            attn_names
                .iter()
                .map(|n| {
                    let f = l.get_function(n).map_err(anyhow::Error::msg)?;
                    gpu.device
                        .new_compute_pipeline_state_with_function(&f)
                        .map_err(anyhow::Error::msg)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let checked_variant =
            std::env::var("P_IMAGE_TEST_Q4_CHECKED_VARIANT").as_deref() == Ok("1");
        let checked_profile =
            std::env::var("P_IMAGE_TEST_Q4_CHECKED_PROFILE").as_deref() == Ok("1");
        let checked_split = std::env::var("P_IMAGE_TEST_Q4_CHECKED_SPLIT").as_deref() == Ok("1");
        let checked_pipelines = if checked_variant || checked_split {
            let lib = gpu
                .device
                .new_library_with_source(
                    concat!(
                        "#define NATIVE_GEMM_TUNING 1\n",
                        projection_source!(),
                        "\n",
                        block_source!()
                    ),
                    &opts,
                )
                .map_err(anyhow::Error::msg)?;
            [
                "attention_checked_qk",
                "attention_checked_qk_float_v",
                "attention_checked_half_split",
                "attention_checked_half_float_v_split",
                "attention_checked_fallback_split",
            ]
            .iter()
            .map(|name| {
                let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
                gpu.device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)
            })
            .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let attn_focus = std::env::var("P_IMAGE_TEST_ATTENTION_FOCUS").as_deref() == Ok("1");
        let attn_tile = std::env::var("P_IMAGE_TEST_ATTENTION_TILE").as_deref() == Ok("1");
        let checked = std::env::var("P_IMAGE_TEST_Q4_CHECKED").as_deref() == Ok("1");
        let attention_full = std::env::var("P_IMAGE_TEST_ATTENTION_FULL").as_deref() == Ok("1");
        let single_attention = std::env::var("P_IMAGE_TEST_ATTENTION_ROUTE").ok();
        ensure!(
            single_attention.is_none() || (attn && attention_full),
            "single attention route requires full 50-layer mode"
        );
        let layers = if attention_full {
            50
        } else if checked {
            std::env::var("P_IMAGE_TEST_CHECKED_LAYERS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8)
        } else if attn_focus {
            8
        } else {
            2
        };
        let pair = std::env::var("P_IMAGE_TEST_PAIR").as_deref() == Ok("1");
        let query_reuse = std::env::var("P_IMAGE_TEST_QUERY_REUSE").as_deref() == Ok("1");
        let lane_attention =
            query_reuse || std::env::var("P_IMAGE_TEST_LANE_ATTENTION").as_deref() == Ok("1");
        let direct_lane = std::env::var("P_IMAGE_TEST_DIRECT_LANE").as_deref() == Ok("1");
        let global_lane = std::env::var("P_IMAGE_TEST_GLOBAL_LANE").as_deref() == Ok("1");
        let lane_pipelines = if lane_attention {
            let l = gpu
                .device
                .new_library_with_source(
                    concat!(
                        "#define NATIVE_GEMM_TUNING 1\n",
                        projection_source!(),
                        "\n",
                        block_source!()
                    ),
                    &opts,
                )
                .map_err(anyhow::Error::msg)?;
            [
                "attention_float_stage8_skip",
                "attention_lane8",
                "attention_lane4",
                "attention_global_lane8",
                "attention_global_lane4",
                "attention_pack_lane",
                "attention_direct_lane8",
                "attention_direct_lane4",
                "attention_query_pair4",
                "attention_query_pair8",
            ]
            .iter()
            .map(|n| {
                let f = l.get_function(n).map_err(anyhow::Error::msg)?;
                gpu.device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)
            })
            .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let gate_stack = std::env::var("P_IMAGE_TEST_FRAGMENT_GATE_STACK").ok();
        ensure!(
            gate_stack.as_deref().is_none_or(|s| matches!(
                s,
                "baseline" | "fused" | "fused-split" | "pair" | "qualification" | "current-pair"
            )),
            "unknown fragment gate route"
        );
        let gate_pipeline = if gate_stack.is_some() {
            let f = lib
                .get_function("gemm_fragment_gate")
                .map_err(anyhow::Error::msg)?;
            Some(
                gpu.device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)?,
            )
        } else {
            None
        };
        let fragment_reuse_stack = gate_stack.is_some()
            || std::env::var("P_IMAGE_TEST_FRAGMENT_REUSE_STACK").as_deref() == Ok("1");
        let fragment_phase = std::env::var("P_IMAGE_TEST_FRAGMENT_PHASE").as_deref() == Ok("1");
        let fragment_stack = lane_attention
            || fragment_reuse_stack
            || std::env::var("P_IMAGE_TEST_FRAGMENT_STACK").as_deref() == Ok("1");
        let fragment_cpu = std::env::var("P_IMAGE_TEST_FRAGMENT_CPU").as_deref() == Ok("1");
        let fragment_pipelines = if fragment_stack {
            let [a, b] = ["half_pack64_fragments", "fragment_pack_b"].map(|name| {
                let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
                gpu.device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)
            });
            Some([pipelines[32].clone(), a?, b?])
        } else {
            None
        };
        let lookahead_stack = std::env::var("P_IMAGE_TEST_LOOKAHEAD_STACK").as_deref() == Ok("1");
        let targeted = std::env::var("P_IMAGE_TEST_LOOKAHEAD_TARGETED").as_deref() == Ok("1");
        let lookahead_single = std::env::var("P_IMAGE_TEST_LOOKAHEAD_ROUTE").ok();
        ensure!(
            lookahead_single.is_none() || lookahead_stack,
            "single lookahead route requires stack mode"
        );
        let layers = if fragment_stack {
            std::env::var("P_IMAGE_TEST_FRAGMENT_LAYERS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8)
        } else if lookahead_stack {
            std::env::var("P_IMAGE_TEST_LOOKAHEAD_LAYERS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8)
        } else {
            layers
        };

        let order: &[usize] = if let Some(route) = gate_stack.as_deref() {
            match route {
                "baseline" => &[32],
                "fused" | "fused-split" => &[34],
                "qualification" => &[32, 33, 34],
                _ => &[32, 34, 34, 32],
            }
        } else if query_reuse {
            &[0, 8, 9, 9, 8, 0]
        } else if lane_attention && direct_lane {
            &[0, 3, 6, 7, 7, 6, 3, 0]
        } else if lane_attention && global_lane {
            &[0, 3, 4, 4, 3, 0]
        } else if lane_attention {
            &[0, 1, 2, 2, 1, 0]
        } else if fragment_reuse_stack {
            &[32, 34, 34, 32]
        } else if fragment_stack && layers == 50 {
            &[0, 32]
        } else if fragment_stack {
            &[0, 32, 32, 0]
        } else if let Some(route) = lookahead_single.as_deref() {
            match route {
                "standard" => &[0],
                "lookahead" => &[30],
                _ => anyhow::bail!("unknown lookahead route"),
            }
        } else if lookahead_stack {
            &[0, 30, 30, 0]
        } else if let Some(route) = single_attention.as_deref() {
            match route {
                "standard" => &[0],
                "float_stage" => &[4],
                _ => anyhow::bail!("unknown single attention route"),
            }
        } else if checked && checked_split {
            &[0, 1, 3, 4, 4, 3, 1, 0]
        } else if checked && checked_variant {
            &[0, 1, 2, 2, 1, 0]
        } else if checked {
            &[0, 1, 1, 0]
        } else if pair {
            &[0, 18, 19, 20, 21, 22, 22, 21, 20, 19, 18, 0]
        } else if attn && attention_full {
            &[0, 4, 4, 0]
        } else if attn && attn_tile {
            &[4, 6, 7, 8, 8, 7, 6, 4]
        } else if attn && attn_focus {
            &[0, 4, 5, 5, 4, 0]
        } else if attn {
            &[0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0]
        } else if profile {
            &[0, 1, 1, 0]
        } else if pad {
            &[0, 15, 16, 17, 17, 16, 15, 0]
        } else if stripe {
            &[0, 14, 14, 0, 14, 0]
        } else if access {
            &[0, 9, 10, 11, 12, 13, 14, 14, 13, 12, 11, 10, 9, 0]
        } else if rect {
            &[0, 5, 6, 7, 8, 8, 7, 6, 5, 0]
        } else if focused {
            &[37, 0, 2, 2, 0, 37]
        } else {
            &[0, 1, 2, 3, 4, 4, 3, 2, 1, 0]
        };
        for &trial in order {
            let index = trial;
            if profile {
                gpu.set_phase_profile_for_test(attn || index == 1);
                if !attn {
                    gpu.replace_attention_for_test(attn_pipelines[0].clone(), 8);
                }
            }
            if attn {
                gpu.replace_attention_for_test(
                    attn_pipelines[index].clone(),
                    if index == 2 { 4 } else { 8 },
                );
            }
            if checked {
                gpu.half_qk = if trial != 0 { 2 } else { 0 };
                gpu.set_phase_profile_for_test(checked_profile);
                if (checked_variant || checked_split) && trial != 0 {
                    gpu.replace_checked_attention_for_test(
                        checked_pipelines[trial - 1].clone(),
                        if trial >= 3 {
                            Some(checked_pipelines[4].clone())
                        } else {
                            None
                        },
                    );
                }
            }
            let index = if attn || profile || checked { 0 } else { index };
            gpu.q4_direct = if lane_attention
                || fragment_reuse_stack
                || (fragment_stack && fragment_cpu && index == 32)
            {
                5
            } else if index == names.len() {
                3
            } else {
                4
            };
            let route = if gate_stack.is_some() {
                match trial {
                    32 if gate_stack.as_deref() == Some("current-pair") => "wide_n_baseline",
                    32 => "fragment_gate_baseline",
                    33 => "fragment_wide_n",
                    _ if gate_stack.as_deref() == Some("current-pair") => "wide_n_fused",
                    _ => "fragment_gate_fused",
                }
            } else if lane_attention {
                [
                    "float_stage",
                    "lane8",
                    "lane4",
                    "global_lane8",
                    "global_lane4",
                    "pack_unused",
                    "direct_lane8",
                    "direct_lane4",
                    "query_pair4",
                    "query_pair8",
                ][trial]
            } else if checked {
                match trial {
                    1 => "checked_qk",
                    2 => "checked_qk_float_v",
                    3 => "checked_half_split",
                    4 => "checked_half_float_v_split",
                    _ => "float_stage",
                }
            } else if attn {
                attn_names[trial]
            } else if profile {
                if trial == 1 { "profile" } else { "normal" }
            } else if index == names.len() {
                "row_major"
            } else {
                if fragment_stack && fragment_cpu && index == 32 {
                    "gemm_fragment_cpu"
                } else if targeted && lookahead_stack && index == 30 {
                    "gemm_lookahead_targeted"
                } else {
                    names[index]
                }
            };
            if index != names.len() {
                if lane_attention {
                    gpu.replace_attention_for_test(
                        lane_pipelines[trial].clone(),
                        if trial == 2 || trial == 4 || trial == 7 || trial == 8 {
                            4
                        } else {
                            8
                        },
                    );
                    if trial >= 8 {
                        gpu.set_attention_queries_for_test(if trial == 8 { 64 } else { 128 });
                    }
                    gpu.set_attention_lane_pack_for_test(if (3..8).contains(&trial) {
                        Some(lane_pipelines[5].clone())
                    } else {
                        None
                    });
                    gpu.set_phase_profile_for_test(fragment_phase);
                } else if gate_stack.is_some() {
                    let wide = trial == 33 || gate_stack.as_deref() == Some("current-pair");
                    gpu.set_fragment_reuse_for_test(
                        pipelines[if wide { 34 } else { 32 }].clone(),
                        if wide { 64 } else { 128 },
                    );
                    gpu.set_fragment_gate_for_test(if trial == 34 {
                        gate_pipeline.clone()
                    } else {
                        None
                    });
                    gpu.split_projections = gate_stack.as_deref() == Some("fused-split");
                    gpu.set_phase_profile_for_test(fragment_phase);
                } else if fragment_reuse_stack {
                    gpu.set_fragment_reuse_for_test(
                        pipelines[index].clone(),
                        if index == 34 { 64 } else { 128 },
                    );
                    gpu.set_phase_profile_for_test(fragment_phase);
                } else if fragment_stack {
                    gpu.replace_tiled_gemm_for_test(pipelines[0].clone());
                    gpu.set_fragment_pipelines_for_test(if index == 32 && !fragment_cpu {
                        fragment_pipelines.clone()
                    } else {
                        None
                    });
                } else if targeted && lookahead_stack {
                    gpu.replace_tiled_gemm_for_test(pipelines[0].clone());
                    gpu.set_targeted_tiled_for_test(if index == 30 {
                        Some(pipelines[30].clone())
                    } else {
                        None
                    });
                } else {
                    gpu.replace_tiled_gemm_for_test(pipelines[index].clone());
                }
                gpu.set_tiled_geometry_for_test(match index {
                    5 => (128, 64, 256),
                    6 => (64, 128, 256),
                    7 => (128, 64, 128),
                    8 => (64, 128, 128),
                    _ => (64, 64, 128),
                });
            }
            let (seconds, output) = objc::rc::autoreleasepool(|| -> Result<_> {
                let mods = modulation(&cp, 0, &emb[0])?;
                let mut b = gpu.core_block_render(
                    &cp,
                    BlockInput {
                        tokens,
                        x: &x,
                        rows: &rows,
                        cos: &cos,
                        sin: &sin,
                        modulation: std::array::from_fn(|i| mods[i].as_slice()),
                    },
                )?;
                let mut spare = Some(gpu.spare_cpu_weights(&b)?);
                let start = Instant::now();
                gpu.run_denoise_layers(
                    &cp,
                    &mut b,
                    &[],
                    &mut None,
                    &mut spare,
                    &mut None,
                    &emb[0],
                    layers,
                )?;
                Ok((
                    start.elapsed().as_secs_f64(),
                    read_words(&b.output).to_vec(),
                ))
            })?;
            // Single-route runs can be compared across process lifetimes.
            // Hash the full output in fixed little-endian word order.
            let output_hash = output
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .fold(0xcbf29ce484222325u64, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
                });
            if let Some(ref a) = expected {
                assert_eq!(a, &output, "{route}");
            } else {
                expected = Some(output);
            }
            println!(
                "{}",
                serde_json::json!({"route":route,"width":width,"height":height,"tokens":tokens,"layers":layers,"seconds":seconds,"exact_words":if single_attention.is_some() || lookahead_single.is_some() || gate_stack.as_deref().is_some_and(|x| !matches!(x,"pair"|"qualification"|"current-pair")){None}else{Some(tokens as usize*H)},"output_hash":format!("{output_hash:016x}")})
            );
        }
        Ok(())
    })
}

#[cfg(not(feature = "native-gemm-tuning"))]
#[test]
#[ignore = "requires installed Q4 and reference 4MP prompt"]
fn q4_half_tile_layout_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 3;
        let NativeFixture {
            tokens,
            x,
            rows,
            cos,
            sin,
        } = native_fixture(&gpu, &cp, &root, &prompt, 1664, 2432, 42)?;
        ensure!(tokens == 4039, "expected reference 4MP prompt");
        let emb = time_embedding(&cp, &SIGMAS)?;
        let mods = modulation(&cp, 0, &emb[0])?;
        let mut b = gpu.core_block(
            &cp,
            0,
            BlockInput {
                tokens,
                x: &x,
                rows: &rows,
                cos: &cos,
                sin: &sin,
                modulation: std::array::from_fn(|i| mods[i].as_slice()),
            },
        )?;
        gpu.benchmark_half_tile_layout(&mut b)
    })
}

#[cfg(not(feature = "native-gemm-tuning"))]
#[test]
#[ignore = "requires installed Q4 checkpoint; run each cache count in a separate process"]
fn q4_resident_native_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
        let count: usize = std::env::var("P_IMAGE_TEST_RESIDENT")?.parse()?;
        ensure!(matches!(count, 0 | 4 | 8 | 16), "expected 0/4/8/16");
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 3;
        if std::env::var("P_IMAGE_TEST_TILE_LAYOUT").as_deref() == Ok("1") {
            gpu.q4_direct = 4;
        }
        let NativeFixture {
            tokens,
            x,
            rows,
            cos,
            sin,
        } = native_fixture(&gpu, &cp, &root, &prompt, 1664, 2432, 42)?;
        ensure!(tokens == 4039, "expected reference 4MP prompt");
        let emb = time_embedding(&cp, &SIGMAS)?;
        let start = Instant::now();
        let mods = modulation(&cp, 0, &emb[0])?;
        let mut b = gpu.core_block_render(
            &cp,
            BlockInput {
                tokens,
                x: &x,
                rows: &rows,
                cos: &cos,
                sin: &sin,
                modulation: std::array::from_fn(|i| mods[i].as_slice()),
            },
        )?;
        let resident = gpu.cache_core_weights(&cp, &b, count, 20)?;
        let mut streaming = (!resident.is_empty()).then(|| gpu.retain_streaming_weights(&b));
        let mut spare = Some(gpu.spare_cpu_weights(&b)?);
        let setup = start.elapsed().as_secs_f64();
        let mut times = Vec::new();
        let mut hashes = Vec::new();
        for (step, embedding) in emb.iter().take(2).enumerate() {
            let start = Instant::now();
            if step > 0 {
                let mods = modulation(&cp, 0, embedding)?;
                if let Some(first) = resident.first() {
                    gpu.select_cached_core(
                        &mut b,
                        first,
                        std::array::from_fn(|i| mods[i].as_slice()),
                    )?;
                } else {
                    gpu.restart_core_block(
                        &cp,
                        &mut b,
                        std::array::from_fn(|i| mods[i].as_slice()),
                    )?;
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        x.as_ptr(),
                        b.x.contents().cast::<u16>(),
                        x.len(),
                    );
                }
            }
            gpu.run_denoise_layers(
                &cp,
                &mut b,
                &resident,
                &mut streaming,
                &mut spare,
                &mut None,
                embedding,
                20,
            )?;
            times.push(start.elapsed().as_secs_f64());
            let mut hash = 0xcbf29ce484222325u64;
            for &v in read_words(&b.output) {
                for byte in v.to_le_bytes() {
                    hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                }
            }
            hashes.push(format!("{hash:016x}"));
        }
        println!(
            "{}",
            serde_json::json!({"resident_blocks":count,"tile_layout":gpu.q4_direct==4,"tokens":tokens,"layers":20,"setup_seconds":setup,"pass_seconds":times,"output_hashes":hashes,"words_per_pass":tokens as usize*H,"extra_cache_bytes":count as u64*770725376})
        );
        Ok(())
    })
}

#[cfg(feature = "native-gemm-tuning")]
#[test]
#[ignore = "requires installed Q4 checkpoint and real 4MP prompt"]
fn q4_prepared_routes_real_4mp() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 1;
        let NativeFixture {
            tokens,
            x,
            rows,
            cos,
            sin,
        } = native_fixture(&gpu, &cp, &root, &prompt, 1664, 2432, 42)?;
        ensure!(tokens == 4039, "expected reference 4MP prompt");
        let temb = time_embedding(&cp, &SIGMAS)?;
        let mut expected = None;
        // A/B/C/C/B/A, same input and timestep; report setup separately.
        for (mode, resident_count) in [(1, 0), (3, 0), (3, 4), (3, 4), (3, 0), (1, 0)] {
            gpu.q4_direct = mode;
            let (setup, times, outputs) = objc::rc::autoreleasepool(|| -> Result<_> {
                let start = Instant::now();
                let mods = modulation(&cp, 0, &temb[0])?;
                let mut b = gpu.core_block_render(
                    &cp,
                    BlockInput {
                        tokens,
                        x: &x,
                        rows: &rows,
                        cos: &cos,
                        sin: &sin,
                        modulation: std::array::from_fn(|i| mods[i].as_slice()),
                    },
                )?;
                let resident = gpu.cache_core_weights(&cp, &b, resident_count, 8)?;
                let mut streaming =
                    (!resident.is_empty()).then(|| gpu.retain_streaming_weights(&b));
                let mut spare = Some(gpu.spare_cpu_weights(&b)?);
                let setup = start.elapsed().as_secs_f64();
                let mut times = Vec::new();
                let mut outputs = Vec::new();
                for (step, embedding) in temb.iter().take(2).enumerate() {
                    let start = Instant::now();
                    if step > 0 {
                        let mods = modulation(&cp, 0, embedding)?;
                        if let Some(first) = resident.first() {
                            gpu.select_cached_core(
                                &mut b,
                                first,
                                std::array::from_fn(|i| mods[i].as_slice()),
                            )?;
                        } else {
                            gpu.restart_core_block(
                                &cp,
                                &mut b,
                                std::array::from_fn(|i| mods[i].as_slice()),
                            )?;
                        }
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                x.as_ptr(),
                                b.x.contents().cast::<u16>(),
                                x.len(),
                            );
                        }
                    }
                    gpu.run_denoise_layers(
                        &cp,
                        &mut b,
                        &resident,
                        &mut streaming,
                        &mut spare,
                        &mut None,
                        embedding,
                        8,
                    )?;
                    times.push(start.elapsed().as_secs_f64());
                    outputs.push(read_words(&b.output).to_vec());
                }
                Ok((setup, times, outputs))
            })?;
            if let Some(expected) = &expected {
                assert_eq!(expected, &outputs, "mode {mode}, resident {resident_count}");
            } else {
                expected = Some(outputs);
            }
            println!(
                "{}",
                serde_json::json!({"mode":mode,"resident_blocks":resident_count,"tokens":tokens,"layers":8,"setup_seconds":setup,"pass_seconds":times,"exact_elements":tokens as usize*H*2})
            );
        }
        Ok(())
    })
}
#[test]
#[ignore = "requires real 4 MP fixture and installed checkpoint"]
fn resident_real_4mp() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let p = std::path::PathBuf::from(std::env::var("P_IMAGE_NATIVE_4MP_FIXTURE")?);
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        let count = std::env::var("P_IMAGE_TEST_RESIDENT")?.parse::<usize>()?;
        ensure!((1..8).contains(&count), "test cache must hold 1..7 layers");
        let words = |name: &str| -> Result<Vec<u16>> {
            let raw = std::fs::read(p.join(format!("{name}.bf16")))?;
            ensure!(raw.len().is_multiple_of(2), "invalid fixture");
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| u16::from_le_bytes(*v))
                .collect())
        };
        let x = words("x")?;
        let cos = words("cos")?;
        let sin = words("sin")?;
        let raw = std::fs::read(p.join("rows.u32"))?;
        let rows = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect::<Vec<_>>();
        ensure!(rows.len() == 4039, "requires real 4 MP fixture");
        let temb = time_embedding(&cp, &SIGMAS)?;
        let gpu = Runtime::new()?;
        let run = |resident_count: usize| -> Result<(f64, Vec<f64>, Vec<Vec<u16>>)> {
            let start = Instant::now();
            let mods = modulation(&cp, 0, &temb[0])?;
            let mut b = gpu.core_block(
                &cp,
                0,
                BlockInput {
                    tokens: 4039,
                    x: &x,
                    rows: &rows,
                    cos: &cos,
                    sin: &sin,
                    modulation: std::array::from_fn(|i| mods[i].as_slice()),
                },
            )?;
            let resident = gpu.cache_core_weights(&cp, &b, resident_count, 8)?;
            let mut streaming = (!resident.is_empty()).then(|| gpu.retain_streaming_weights(&b));
            let mut spare = if b.uses_cpu_weights() {
                Some(gpu.spare_cpu_weights(&b)?)
            } else {
                None
            };
            let mut packed = if cp.format == (Format::AffineQ4 { group: 64 })
                && std::env::var("P_IMAGE_Q4_PREFETCH").as_deref() == Ok("1")
            {
                Some(gpu.packed_core_weights(&b)?)
            } else {
                None
            };
            let setup = start.elapsed().as_secs_f64();
            let mut times = Vec::new();
            let mut outputs = Vec::new();
            for (step, embedding) in temb.iter().enumerate().take(3) {
                let start = Instant::now();
                if step > 0 {
                    let tables = modulation(&cp, 0, embedding)?;
                    if let Some(first) = resident.first() {
                        gpu.select_cached_core(
                            &mut b,
                            first,
                            std::array::from_fn(|i| tables[i].as_slice()),
                        )?;
                    } else {
                        gpu.restart_core_block(
                            &cp,
                            &mut b,
                            std::array::from_fn(|i| tables[i].as_slice()),
                        )?;
                    }
                    // Same immutable real input for both modes, changing timestep tables.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            x.as_ptr(),
                            b.x.contents().cast::<u16>(),
                            x.len(),
                        );
                    }
                }
                gpu.run_denoise_layers(
                    &cp,
                    &mut b,
                    &resident,
                    &mut streaming,
                    &mut spare,
                    &mut packed,
                    embedding,
                    8,
                )?;
                times.push(start.elapsed().as_secs_f64());
                outputs.push(b.trace().output.to_vec());
            }
            Ok((setup, times, outputs))
        };
        let (a, at, reference) = run(0)?;
        let (b, bt, candidate) = run(count)?;
        assert_eq!(reference, candidate, "cached trajectory differs");
        println!(
            "{}",
            serde_json::json!({"format":format!("{:?}",cp.format),"tokens":4039,"layers":8,"passes":3,"resident_blocks":count,"stream_setup_seconds":a,"cache_setup_seconds":b,"stream_seconds":at,"cache_seconds":bt,"exact_elements":reference.iter().map(Vec::len).sum::<usize>(),"extra_bytes":count as u64*770725376})
        );
        Ok(())
    })
}

#[test]
#[ignore = "requires publisher checkpoint and 4 MP fixture"]
fn weight_prefetch_real_4mp() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        use std::path::PathBuf;
        let p = PathBuf::from(std::env::var("P_IMAGE_NATIVE_4MP_FIXTURE")?);
        let cp = Checkpoint::open(std::path::Path::new(
            &std::env::var("P_IMAGE_TEST_CHECKPOINT")
                .or_else(|_| std::env::var("P_IMAGE_BF16_CHECKPOINT"))?,
        ))?;
        let words = |name: &str| -> Result<Vec<u16>> {
            let raw = std::fs::read(p.join(format!("{name}.bf16")))?;
            ensure!(raw.len().is_multiple_of(2), "invalid fixture");
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| u16::from_le_bytes(*v))
                .collect())
        };
        let x = words("x")?;
        let cos = words("cos")?;
        let sin = words("sin")?;
        let mods = (0..6)
            .map(|i| words(&format!("mod-{i}")))
            .collect::<Result<Vec<_>>>()?;
        let raw = std::fs::read(p.join("rows.u32"))?;
        ensure!(raw.len().is_multiple_of(4), "invalid rows");
        let rows = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect::<Vec<_>>();
        let tokens = u32::try_from(rows.len())?;
        ensure!(
            matches!(tokens, 4039 | 7863),
            "requires real 4MP or 8MP fixture"
        );
        let temb = time_embedding(&cp, &SIGMAS)?;
        let compare_split = std::env::var("P_IMAGE_TEST_SPLIT_BLOCK").as_deref() == Ok("1");
        #[cfg(feature = "native-gemm-tuning")]
        let half_qk_mode = std::env::var("P_IMAGE_TEST_HALF_QK")
            .ok()
            .and_then(|x| x.parse::<u8>().ok())
            .unwrap_or(0);
        #[cfg(feature = "native-gemm-tuning")]
        let compare_half_qk = half_qk_mode != 0;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_half_qk = false;
        #[cfg(feature = "native-gemm-tuning")]
        let compare_groups = std::env::var("P_IMAGE_TEST_GROUP_TILES").as_deref() == Ok("1");
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_groups = false;
        #[cfg(feature = "native-gemm-tuning")]
        let compare_q4 = std::env::var("P_IMAGE_TEST_Q4_CPU")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0);
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_q4 = 0;
        #[cfg(feature = "native-gemm-tuning")]
        let compare_wide = std::env::var("P_IMAGE_TEST_WIDE_ATTENTION").as_deref() == Ok("1");
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_wide = false;
        #[cfg(feature = "native-gemm-tuning")]
        let compare_fusion = std::env::var("P_IMAGE_TEST_FUSION")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0);
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_fusion = 0;
        #[cfg(feature = "native-gemm-tuning")]
        let compare_half = std::env::var("P_IMAGE_TEST_HALF").as_deref() == Ok("1");
        #[cfg(feature = "native-gemm-tuning")]
        let compare_shapes = std::env::var("P_IMAGE_TEST_HALF_SHAPES").as_deref() == Ok("1");
        #[cfg(feature = "native-gemm-tuning")]
        let compare_ping = std::env::var("P_IMAGE_TEST_PING").as_deref() == Ok("1");
        #[cfg(feature = "native-gemm-tuning")]
        let compare_packed = std::env::var("P_IMAGE_TEST_PACKED").as_deref() == Ok("1");
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_half = false;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_shapes = false;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_ping = false;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_packed = false;
        #[cfg(feature = "native-gemm-tuning")]
        let mut gpu = Runtime::new()?;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let gpu = Runtime::new()?;
        #[allow(unused_mut)]
        let mut run = |candidate: bool| -> Result<(f64, Vec<u16>)> {
            #[cfg(feature = "native-gemm-tuning")]
            if compare_half {
                ensure!(
                    cp.format == Format::PublisherBf16,
                    "CPU half test needs BF16"
                );
                gpu.half_variant = candidate.then_some(9);
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_ping {
                gpu.ping_variant = candidate;
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_packed {
                gpu.packed_variant = candidate;
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_shapes {
                ensure!(
                    cp.format == Format::PublisherBf16,
                    "half shape test requires BF16"
                );
                gpu.half_variant = Some(9);
                gpu.half_shape_variant = candidate;
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_fusion != 0 {
                gpu.fusion = if candidate { compare_fusion } else { 0 };
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_wide {
                gpu.wide_attention = Some(candidate);
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_q4 != 0 {
                ensure!(
                    cp.format == (Format::AffineQ4 { group: 64 }),
                    "Q4 checkpoint required"
                );
                gpu.q4_cpu = candidate || matches!(compare_q4, 3 | 5);
                gpu.q4_direct = if compare_q4 == 5 {
                    if candidate { 2 } else { 1 }
                } else if candidate && compare_q4 >= 3 {
                    1
                } else {
                    0
                };
                gpu.half_variant =
                    ((candidate && compare_q4 >= 2) || matches!(compare_q4, 3 | 5)).then_some(9);
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_groups {
                gpu.group_variant = candidate;
                gpu.half_variant = Some(9);
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_half_qk {
                gpu.half_qk = if candidate {
                    half_qk_mode
                } else if half_qk_mode == 3 {
                    2
                } else {
                    0
                };
                gpu.fusion = 8;
                gpu.wide_attention = Some(true);
                gpu.half_variant = Some(9);
            }
            if compare_split {
                gpu.split_blocks
                    .store(candidate, std::sync::atomic::Ordering::Relaxed);
            }
            let prefetch = compare_split
                || compare_half_qk
                || compare_groups
                || compare_q4 != 0
                || compare_wide
                || compare_fusion != 0
                || compare_shapes
                || compare_half
                || compare_ping
                || compare_packed
                || candidate;
            let mut b = gpu.core_block_render(
                &cp,
                BlockInput {
                    tokens,
                    x: &x,
                    rows: &rows,
                    cos: &cos,
                    sin: &sin,
                    modulation: std::array::from_fn(|i| mods[i].as_slice()),
                },
            )?;
            let mut spare = if prefetch && b.uses_cpu_weights() {
                Some(gpu.spare_cpu_weights(&b)?)
            } else {
                None
            };
            let mut packed = if prefetch
                && !b.uses_cpu_weights()
                && cp.format == (Format::AffineQ4 { group: 64 })
            {
                Some(gpu.packed_core_weights(&b)?)
            } else {
                None
            };
            if std::env::var_os("P_IMAGE_TEST_SINGLE").is_some() {
                println!("activation_capacity_bytes={}", b.activation_capacity());
            }
            let start = Instant::now();
            gpu.run_denoise_layers(
                &cp,
                &mut b,
                &[],
                &mut None,
                &mut spare,
                &mut packed,
                &temb[0],
                8,
            )?;
            Ok((
                start.elapsed().as_secs_f64(),
                read_words(&b.output).to_vec(),
            ))
        };
        if std::env::var_os("P_IMAGE_TEST_SINGLE").is_some() {
            use std::hash::{Hash, Hasher};
            let (seconds, out) = run(true)?;
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            out.hash(&mut hash);
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"seconds":seconds,"elements":out.len(),"output_hash":format!("{:016x}",hash.finish())})
            );
            return Ok(());
        }
        let (a, reference) = run(false)?;
        let (b, candidate) = run(true)?;
        if compare_half_qk {
            let (c, repeat) = run(true)?;
            assert!(candidate == repeat, "candidate not deterministic");
            let (d, repeat) = run(false)?;
            assert!(reference == repeat, "baseline not deterministic");
            let mut norm = 0f64;
            let mut err = 0f64;
            let mut max = 0f64;
            let mut changed = 0usize;
            for (&x, &y) in reference.iter().zip(&candidate) {
                let x1 = from_bf16(x) as f64;
                let y1 = from_bf16(y) as f64;
                ensure!(x1.is_finite() && y1.is_finite(), "nonfinite half QK block");
                norm += x1 * x1;
                let z = (x1 - y1).abs();
                err += z * z;
                max = max.max(z);
                changed += usize::from(x != y);
            }
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"half_qk_seconds":[b,c],"mode":std::env::var("P_IMAGE_TEST_HALF_QK").ok(),"elements":reference.len(),"changed":changed,"relative_l2":(err/norm).sqrt(),"max_abs":max})
            );
            return Ok(());
        }
        assert_eq!(reference, candidate, "prefetched output differs");
        let (c, repeat) = run(true)?;
        assert_eq!(reference, repeat, "prefetched repeat differs");
        let (d, repeat) = run(false)?;
        assert_eq!(reference, repeat, "serial repeat differs");
        if compare_split {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"split_seconds":[b,c],"exact_elements":reference.len()})
            );
            return Ok(());
        }
        if compare_groups {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"group_seconds":[b,c],"exact_elements":reference.len(),"both_cpu_half":true})
            );
            return Ok(());
        }
        if compare_q4 != 0 {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"cpu_seconds":[b,c],"mode":compare_q4,"exact_elements":reference.len(),"both_prefetch":true})
            );
            return Ok(());
        }
        if compare_wide {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"wide_seconds":[b,c],"exact_elements":reference.len(),"both_prefetch":true})
            );
            return Ok(());
        }
        if compare_fusion != 0 {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"fused_seconds":[b,c],"mode":compare_fusion,"exact_elements":reference.len(),"both_prefetch":true})
            );
            return Ok(());
        }
        if compare_shapes {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"shape_seconds":[b,c],"exact_elements":reference.len(),"both_cpu_half":true})
            );
            return Ok(());
        }
        if compare_packed {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"packed_seconds":[b,c],"exact_elements":reference.len(),"both_prefetch":true,"format":format!("{:?}",cp.format)})
            );
            return Ok(());
        }
        if compare_ping {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"ping_seconds":[b,c],"exact_elements":reference.len(),"both_prefetch":true,"format":format!("{:?}",cp.format)})
            );
            return Ok(());
        }
        if compare_half {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"cpu_half_seconds":[b,c],"exact_elements":reference.len(),"both_prefetch":true})
            );
            return Ok(());
        }
        println!(
            "{}",
            serde_json::json!({"tokens":tokens,"layers":8,"serial_seconds":[a,d],"prefetch_seconds":[b,c],"exact_elements":reference.len(),"format":format!("{:?}",cp.format),"extra_bytes":if cp.format==Format::PublisherBf16 {2u64*(3*7168*5376+5376*7168+2*14336*5376+5376*14336)+2*(2*5376+2*128)} else {(3*7168*5376+5376*7168+2*14336*5376+5376*14336)*9u64/16+2*(2*5376+2*128)}})
        );
        Ok(())
    })
}

#[test]
fn custom_sigma_schedule_validation_and_mixing() -> Result<()> {
    for valid in [&SIGMAS[..], &[0.8, 0.45, 0.][..], &[0.2, 0.][..]] {
        validate_sigmas(valid)?;
    }
    for invalid in [
        &[][..],
        &[0.][..],
        &[0.8, 0.8, 0.][..],
        &[0.2, 0.3, 0.][..],
        &[f64::NAN, 0.][..],
        &[1.1, 0.][..],
        &[0.8, 0.2][..],
        &[1e-100, 0.][..],
    ] {
        assert!(validate_sigmas(invalid).is_err());
    }
    let mut x = [1., -1.];
    mix_refinement(&mut x, &[0., 0.], 0.25)?;
    assert_eq!(x, [0.25, -0.25]);
    assert!(mix_refinement(&mut x, &[0., 0.], 1.).is_err());
    Ok(())
}
#[test]
fn refinement_noise_schedule_and_validation() -> Result<()> {
    for steps in 1..=7 {
        let mut x = [1.0f32, -1.0, 0.5];
        let original = x;
        let clean = [0.3f32, 0.8, -0.2];
        assert_eq!(prepare_refinement(&mut x, &clean, steps)?, 8 - steps);
        let t = (1. - SIGMAS[8 - steps]) as f32;
        assert_eq!(
            x,
            std::array::from_fn(|i| clean[i] * t + original[i] * (1. - t))
        );
    }
    let mut x = [0.0];
    assert!(prepare_refinement(&mut x, &[1.0], 0).is_err());
    assert!(prepare_refinement(&mut x, &[1.0], 8).is_err());
    assert!(prepare_refinement(&mut x, &[f32::NAN], 1).is_err());
    assert!(prepare_refinement(&mut x, &[1.0, 2.0], 1).is_err());
    Ok(())
}

#[test]
fn rotary_layout_4mp() {
    let (r, c, s) = rotary(83, 152, 104);
    assert_eq!(r.len(), 4039);
    assert_eq!(c.len(), 4039 * 96);
    assert_eq!(s.len(), c.len());
    assert_eq!(&r[83..87], &[2; 4]);
    assert_eq!(r[87], 0);
}
