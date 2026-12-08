//! Projection packing, kernel and complete block diagnostics.
use super::*;

// Production gate selection, with an optional separate-route control.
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

// Focused FC1 comparison: current fused production kernel and two
// alternative SIMD ownership geometries, with the same real activation.
#[test]
#[ignore = "requires actual 8MP Q4 checkpoint"]
fn q4_gate_exchange_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        ensure!(
            cp.format == (Format::AffineQ4 { group: 64 }),
            "Q4 G64 checkpoint required"
        );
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
        } = native_fixture(&gpu, &cp, &root, &prompt, 3456, 2304, 173)?;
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
        gpu.run_core_block(&mut b)?;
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
        let specs = [("gemm_gate_exchange4", 128), ("gemm_gate_exchange8", 256)];
        let ps = specs
            .iter()
            .map(|(name, _)| {
                let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
                gpu.device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)
            })
            .collect::<Result<Vec<_>>>()?;
        let candidates = specs
            .iter()
            .zip(&ps)
            .map(|((name, threads), p)| (*name, p, *threads))
            .collect::<Vec<_>>();
        let m = match std::env::var("P_IMAGE_TEST_PAIR_ROWS") {
            Ok(v) => v.parse::<u32>()?,
            Err(std::env::VarError::NotPresent) => tokens,
            Err(e) => return Err(e.into()),
        };
        gpu.benchmark_gate_exchange(&b, &candidates, m)
    })
}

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
