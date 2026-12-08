//! Test-only solver calibration from an exact real-model trajectory.
use super::*;

// Score local solver-update error using the recorded exact trajectory.
// The effective velocity is reconstructed from adjacent FP32 latents,
// rather than claiming access to the pre-rounding model prediction.
// This is a screening metric, not a final-image quality guarantee.
fn solver_reuse_risks(trace: &[Vec<f32>], sigmas: &[f64]) -> Result<Vec<serde_json::Value>> {
    validate_sigmas(sigmas)?;
    ensure!(
        trace.len() == sigmas.len() && !trace[0].is_empty(),
        "incomplete solver trajectory"
    );
    let n = trace[0].len();
    ensure!(
        trace
            .iter()
            .all(|x| x.len() == n && x.iter().all(|v| v.is_finite())),
        "invalid solver trajectory"
    );
    let mut rows = Vec::new();
    for step in 1..sigmas.len() - 2 {
        let dt = sigmas[step] - sigmas[step + 1];
        let prior_dt = sigmas[step - 1] - sigmas[step];
        let (prev, cur, next) = (&trace[step - 1], &trace[step], &trace[step + 1]);
        for method in ["velocity_hold", "update_hold", "linear_velocity"] {
            if method == "linear_velocity" && step < 2 {
                continue;
            }
            let (mut err, mut update, mut latent) = (0f64, 0f64, 0f64);
            for i in 0..n {
                let x = f64::from(cur[i]);
                let p = f64::from(prev[i]);
                let y = f64::from(next[i]);
                let v = (x - p) / prior_dt;
                let predicted = match method {
                    "velocity_hold" => x + dt * v,
                    "update_hold" => x + (x - p),
                    _ => {
                        let older_dt = sigmas[step - 2] - sigmas[step - 1];
                        let old = (p - f64::from(trace[step - 2][i])) / older_dt;
                        // Extrapolate effective velocities across their source sigma coordinates.
                        x + dt * (v + prior_dt / older_dt * (v - old))
                    }
                };
                err += (predicted - y) * (predicted - y);
                update += (y - x) * (y - x);
                latent += y * y;
            }
            ensure!(update > 0. && latent > 0., "zero-norm solver update");
            rows.push(serde_json::json!({"step":step+1,"method":method,"sigma":sigmas[step],"delta_sigma":dt,"relative_update_l2":(err/update).sqrt(),"relative_next_latent_l2":(err/latent).sqrt(),"elements":n}));
        }
    }
    Ok(rows)
}

// Rank original-schedule omissions using the local velocity-hold error.
// Sum is only a screening score; errors in the rolled-out trajectory
// are neither independent nor bounded by this sum.
#[cfg(not(feature = "native-gemm-tuning"))]
fn rank_omissions(risks: &[serde_json::Value], count: usize) -> Result<Vec<serde_json::Value>> {
    ensure!((1..=2).contains(&count), "rank one or two omissions");
    let mut errors = [None; 8];
    for row in risks.iter().filter(|r| r["method"] == "velocity_hold") {
        let step = usize::try_from(row["step"].as_u64().context("missing step")?)?;
        let error = row["relative_next_latent_l2"]
            .as_f64()
            .context("missing error")?;
        ensure!(
            (2..=7).contains(&step) && error.is_finite() && error >= 0. && errors[step].is_none(),
            "invalid or duplicate step risk"
        );
        errors[step] = Some(error);
    }
    ensure!(
        errors[2..=7].iter().all(Option::is_some),
        "missing interior step risks"
    );
    let mut candidates = Vec::new();
    for a in 2..=7 {
        let ea = errors[a].unwrap();
        if count == 1 {
            candidates.push((ea, vec![a]));
        } else {
            for (b, eb) in errors.iter().enumerate().skip(a + 2) {
                candidates.push((ea + eb.unwrap(), vec![a, b]));
            }
        }
    }
    candidates
        .sort_by(|(a, steps_a), (b, steps_b)| a.total_cmp(b).then_with(|| steps_a.cmp(steps_b)));
    Ok(candidates
        .into_iter()
        .map(|(score, steps)| serde_json::json!({"omitted_steps":steps,"local_error_sum":score}))
        .collect())
}

#[cfg(not(feature = "native-gemm-tuning"))]
#[test]
fn rank_actual_reference_omissions() -> Result<()> {
    let evidence: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assets/independent-metal-q4-reuse.json"
    ))?;
    let risks = evidence["solver_probe"]["video_risks"]
        .as_array()
        .context("missing real calibration")?;
    let one = rank_omissions(risks, 1)?;
    let two = rank_omissions(risks, 2)?;
    assert_eq!(one.len(), 6);
    assert_eq!(two.len(), 10);
    assert_eq!(one[0]["omitted_steps"], serde_json::json!([4]));
    assert_eq!(two[0]["omitted_steps"], serde_json::json!([3, 5]));
    assert!(rank_omissions(&risks[..1], 1).is_err());
    Ok(())
}

#[test]
fn solver_reuse_probe_handles_unequal_step_sizes() -> Result<()> {
    let sigmas = [1., 0.9, 0.7, 0.4, 0.];
    let trace = sigmas
        .iter()
        .map(|&s| {
            vec![
                (2.0 + 3.0 * (1.0 - s)) as f32,
                (1.0 - 2.0 * (1.0 - s)) as f32,
            ]
        })
        .collect::<Vec<_>>();
    let rows = solver_reuse_risks(&trace, &sigmas)?;
    assert_eq!(rows.len(), 5);
    for row in rows {
        let error = row["relative_update_l2"].as_f64().unwrap();
        if row["method"] == "update_hold" {
            assert!(error > 0.3);
        } else {
            assert!(error < 1e-5);
        }
    }
    Ok(())
}

#[test]
fn solver_probe_extrapolates_linear_velocity() -> Result<()> {
    let sigmas = [1., 0.85, 0.7, 0.4, 0.2, 0.];
    let mut x = 2.0f64;
    let mut trace = vec![vec![x as f32]];
    for pair in sigmas.windows(2) {
        let v = 1.0 + 2.0 * (1.0 - pair[0]);
        x += (pair[0] - pair[1]) * v;
        trace.push(vec![x as f32]);
    }
    let rows = solver_reuse_risks(&trace, &sigmas)?;
    for row in rows.iter().filter(|r| r["method"] == "linear_velocity") {
        assert!(row["relative_update_l2"].as_f64().unwrap() < 1e-5);
    }
    assert!(
        rows.iter()
            .filter(|r| r["method"] == "velocity_hold")
            .all(|r| r["relative_update_l2"].as_f64().unwrap() > 0.1)
    );
    assert!(solver_reuse_risks(&trace[..2], &sigmas).is_err());
    Ok(())
}

#[cfg(not(feature = "native-gemm-tuning"))]
#[test]
#[ignore = "requires actual 4MP Q4 model and reference latent"]
fn q4_solver_cache_probe_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        ensure!(
            std::env::var_os("P_IMAGE_RESIDUAL_REUSE_STEP").is_none(),
            "probe requires exact trajectory"
        );
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let reference = std::fs::read(std::env::var("P_IMAGE_TEST_REFERENCE_LATENT")?)?;
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 5;
        let (w, h, seed) = if std::env::var("P_IMAGE_TEST_FULL_8MP").as_deref() == Ok("1") {
            (3456, 2304, 173)
        } else {
            (1664, 2432, 42)
        };
        let ids = Runtime::tokenize_text(&root, &prompt)?;
        let cond = gpu
            .condition_text(&root, &ids, |_| {})?
            .into_iter()
            .map(bf16)
            .collect::<Vec<_>>();
        let text = gpu.refine_text(&cp, &cond)?;
        let (video, audio) = gpu.initial_noise(h / 16, w / 16, seed)?;
        let mut trace = vec![video.clone()];
        let mut audio_trace = vec![audio.clone()];
        let start = Instant::now();
        let result = gpu.denoise_text_observe(
            &cp,
            DenoiseInput {
                text: &text,
                video: &video,
                audio: &audio,
                height: h / 16,
                width: w / 16,
                resident_blocks: 0,
                sigmas: &SIGMAS,
            },
            |step, seconds, video, audio| {
                trace.push(read_floats(video));
                audio_trace.push(read_floats(audio));
                eprintln!("trace {step}/8: {seconds:.3}s");
            },
        )?;
        ensure!(
            result.evaluated_layers == 400,
            "probe must evaluate every layer"
        );
        ensure!(
            reference.len() == result.video.len() * 4
                && reference
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(&result.video)
                    .all(|(a, b)| *a == b.to_le_bytes()),
            "exact probe latent changed"
        );
        let video_risks = solver_reuse_risks(&trace, &SIGMAS)?;
        let audio_risks = solver_reuse_risks(&audio_trace, &SIGMAS)?;
        let single = rank_omissions(&video_risks, 1)?;
        let double = rank_omissions(&video_risks, 2)?;
        println!(
            "{}",
            serde_json::json!({"width":w,"height":h,"seed":seed,"one_omission_candidates":single,"two_omission_candidates":double,"steps":8,"evaluated_layers":400,"denoise_and_observer_seconds":start.elapsed().as_secs_f64(),"steps_seconds":result.steps_seconds,"exact_final_latent":true,"video_risks":video_risks,"audio_risks":audio_risks,"scope":"local next-step errors on exact trajectory; no rollout or VAE"})
        );
        Ok(())
    })
}
