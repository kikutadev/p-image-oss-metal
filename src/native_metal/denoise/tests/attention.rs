//! Real-model attention staging comparisons.
use super::*;

// Dedicated real attention comparison: no unrelated GEMM pipeline sweeps.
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
        if std::env::var("P_IMAGE_TEST_QKV_GROUP").as_deref() == Ok("1") {
            let specs = [
                ("qkv_group4", 4),
                ("qkv_group8", 8),
                ("qkv_shuffle4", 4),
                ("qkv_shuffle8", 8),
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
                .map(|((name, g), p)| (*name, p, *g))
                .collect::<Vec<_>>();
            return gpu.benchmark_qkv_rope(&b, &candidates);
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
