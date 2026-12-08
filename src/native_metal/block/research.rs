//! Opt-in kernel comparisons and research-only pipeline overrides.
use super::*;

impl Runtime {
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn replace_prepared_gemm_for_test(
        &mut self,
        candidate: ComputePipelineState,
    ) -> ComputePipelineState {
        std::mem::replace(&mut self.core.cpu_half_gemm, candidate)
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn replace_tiled_gemm_for_test(
        &mut self,
        candidate: ComputePipelineState,
    ) -> ComputePipelineState {
        std::mem::replace(&mut self.core.half_tile_gemm, candidate)
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn set_fragment_reuse_for_test(
        &mut self,
        pipeline: ComputePipelineState,
        threads: u64,
    ) {
        self.core.half_fragment_gemm = pipeline;
        self.core.fragment_threads = threads;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn set_fragment_gate_for_test(
        &mut self,
        pipeline: Option<ComputePipelineState>,
    ) {
        self.core.fragment_gate = pipeline;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn set_fragment_pipelines_for_test(
        &mut self,
        value: Option<[ComputePipelineState; 3]>,
    ) {
        self.core.fragment_pipelines = value;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn set_targeted_tiled_for_test(
        &mut self,
        candidate: Option<ComputePipelineState>,
    ) {
        self.core.half_tile_targeted = candidate;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn set_tiled_geometry_for_test(
        &mut self,
        geometry: (u32, u32, u64),
    ) {
        self.core.half_tile_geometry = geometry;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn set_phase_profile_for_test(&mut self, value: bool) {
        self.core.phase_profile = value;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn set_attention_lane_pack_for_test(
        &mut self,
        pack: Option<ComputePipelineState>,
    ) {
        self.core.attention_lane_pack = pack;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn replace_attention_for_test(
        &mut self,
        candidate: ComputePipelineState,
        groups: u32,
    ) {
        self.core.attention_test_override = true;
        self.core.attention_register8 = candidate;
        self.core.attention_test_groups = groups;
        self.core.attention_test_queries = groups * 8;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn set_attention_queries_for_test(&mut self, queries: u32) {
        self.core.attention_test_queries = queries;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn replace_checked_attention_for_test(
        &mut self,
        pipeline: ComputePipelineState,
        fallback: Option<ComputePipelineState>,
    ) {
        self.core.attention_checked = pipeline;
        self.core.attention_checked_fallback = fallback;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn benchmark_paired_projections(
        &self,
        b: &CoreBlock,
        candidates: &[(&str, &ComputePipelineState, u64)],
        m: u32,
        fragment_pack: Option<(&ComputePipelineState, &ComputePipelineState)>,
    ) -> Result<()> {
        ensure!(
            b.ready && !b.compact && m <= b.tokens,
            "retained real activation required"
        );
        let workspace = self.half_workspace(b)?;
        let scales = b
            .weight_scales
            .as_ref()
            .context("packed weights required")?;
        let direct_fragment = self.q4_direct == 5;
        let slice = match std::env::var("P_IMAGE_TEST_PROJECTION_SLICE") {
            Ok(v) => v.parse::<u32>()?,
            Err(std::env::VarError::NotPresent) => m,
            Err(e) => return Err(e.into()),
        };
        ensure!(
            slice == m || (direct_fragment && slice > 0 && slice.is_multiple_of(64)),
            "projection slices require direct fragments and aligned rows"
        );
        let operands = [(0usize, &b.h1), (1, &b.attn), (2, &b.h2), (3, &b.hidden)];
        for (index, input) in operands {
            if !direct_fragment && index % 2 != 0 {
                continue;
            }
            let (name, n, k) = PROJECTIONS[index];
            self.dispatch(
                if direct_fragment {
                    &self.core.half_fragment_pack
                } else {
                    &self.core.half_tile_pack
                },
                &[input, &workspace.a, &workspace.sa],
                Shape { m, n: 0, k },
                groups(m.div_ceil(64), 1),
                256,
            )?;
            let fragments = if let Some((pa, pb)) = fragment_pack {
                let a = self.buffer((m.div_ceil(64) * 64 * k * 2) as usize)?;
                let w = self.buffer((n * k * 2) as usize)?;
                for (operand, pipeline, src, dst, rows) in [
                    ("activation", pa, &workspace.a, &a, m),
                    ("weight", pb, &b.weights[index], &w, n),
                ] {
                    let mut samples = Vec::new();
                    for _ in 0..4 {
                        samples.push(self.dispatch(
                            pipeline,
                            &[src, dst],
                            Shape { m: rows, n: 0, k },
                            groups((rows.div_ceil(64) * k * 8).div_ceil(128), 1),
                            128,
                        )?);
                    }
                    println!(
                        "{}",
                        serde_json::json!({"fragment_pack":operand,"projection":name,"rows":rows,"wall_ms":samples,"bytes":dst.length()})
                    );
                }
                Some((a, w))
            } else {
                None
            };
            let reference = self.buffer((m * n * 2) as usize)?;
            let output = self.buffer((m * n * 2) as usize)?;
            let run = |pipeline: &ComputePipelineState,
                       output: &Buffer,
                       threads: u64,
                       packed: bool|
             -> Result<(f64, f64)> {
                objc::rc::autoreleasepool(|| {
                    let t = Instant::now();
                    let (a, w) = if packed {
                        let (a, w) = fragments.as_ref().expect("fragment operands");
                        (a, w)
                    } else {
                        (&workspace.a, &b.weights[index])
                    };
                    let mut gpu_ms = 0.0;
                    for first in (0..m).step_by(slice as usize) {
                        let count = slice.min(m - first);
                        let cb = self
                            .queue
                            .new_command_buffer()
                            .context("Metal command buffer allocation failed")?;
                        Self::encode_offsets(
                            &cb,
                            pipeline,
                            (
                                &[a, w, output, &workspace.sa, &scales[index]],
                                &[
                                    u64::from(first) * u64::from(k) * 2,
                                    0,
                                    u64::from(first) * u64::from(n) * 2,
                                    u64::from(first / 64) * 4,
                                    0,
                                ],
                            ),
                            Shape { m: count, n, k },
                            groups(n / 64, count.div_ceil(64)),
                            threads,
                        );
                        cb.commit();
                        cb.wait_until_completed();
                        ensure!(
                            cb.status() == MTLCommandBufferStatus::Completed,
                            "projection {name}, row {first}: {}",
                            Self::command_error(&cb)
                        );

                        let (start, end) = cb.gpu_times();
                        gpu_ms += (end - start) * 1000.0;
                    }
                    Ok((gpu_ms, t.elapsed().as_secs_f64() * 1000.0))
                })
            };
            let baseline = if direct_fragment {
                &self.core.half_fragment_gemm
            } else {
                &self.core.half_tile_gemm
            };
            run(
                baseline,
                &reference,
                if direct_fragment {
                    self.core.fragment_threads
                } else {
                    128
                },
                false,
            )?;
            for round in 0..6 {
                for step in 0..candidates.len() {
                    let i = if round % 2 == 0 {
                        step
                    } else {
                        candidates.len() - 1 - step
                    };
                    let (route, pipeline, threads) = candidates[i];
                    let (gpu_ms, wall_ms) = run(
                        pipeline,
                        &output,
                        threads,
                        !direct_fragment && route.starts_with("gemm_fragment_packed"),
                    )?;
                    ensure!(
                        read_words(&reference) == read_words(&output),
                        "{name} {route} changed output"
                    );
                    println!(
                        "{}",
                        serde_json::json!({"projection":name,"route":route,"rows":m,"slice_rows":slice,"n":n,"k":k,"gpu_ms":gpu_ms,"wall_ms":wall_ms,"exact_words":m as usize*n as usize})
                    );
                }
            }
        }
        Ok(())
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn benchmark_qkv_rope(
        &self,
        b: &CoreBlock,
        baseline: &ComputePipelineState,
    ) -> Result<()> {
        ensure!(b.ready && !b.compact, "retained real QKV required");
        let m = b.tokens;
        let sh = Shape {
            m,
            n: HEADS,
            k: if b.format == Format::PublisherBf16 {
                A
            } else {
                D
            },
        };
        let output = [
            self.buffer((m * A * 2) as usize)?,
            self.buffer((m * A * 2) as usize)?,
            self.buffer((m * A * 2) as usize)?,
        ];
        let run = |p: &ComputePipelineState, g: u32| -> Result<(f64, f64)> {
            let t = Instant::now();
            let cb = self
                .queue
                .new_command_buffer()
                .context("Metal command allocation failed")?;
            Self::encode(
                &cb,
                p,
                &[
                    &b.qkv,
                    &b.norms[2],
                    &b.norms[3],
                    &b.cos,
                    &b.sin,
                    &output[0],
                    &output[1],
                    &output[2],
                ],
                sh,
                groups(m.div_ceil(g), HEADS),
                u64::from(g * 32),
            );
            cb.commit();
            cb.wait_until_completed();
            ensure!(
                cb.status() == MTLCommandBufferStatus::Completed,
                "QKV timing: {}",
                Self::command_error(&cb)
            );
            let (a, z) = cb.gpu_times();
            Ok(((z - a) * 1000., t.elapsed().as_secs_f64() * 1000.))
        };
        run(baseline, 1)?;
        let expected = output.each_ref().map(|x| read_words(x).to_vec());
        for round in 0..6 {
            for j in 0..2 {
                let (name, p, g) = if (j + round) % 2 == 0 {
                    ("baseline", baseline, 1)
                } else {
                    ("shuffle4", &self.core.qkv, 4)
                };
                let (gpu_ms, wall_ms) = run(p, g)?;
                for (a, z) in expected.iter().zip(&output) {
                    ensure!(a == read_words(z), "{name} changed QKV output");
                }
                println!(
                    "{}",
                    serde_json::json!({"route":name,"tokens":m,"gpu_ms":gpu_ms,"wall_ms":wall_ms,"exact_words":m as u64*u64::from(A)*3,"groups_per_workgroup":g})
                );
            }
        }
        Ok(())
    }

    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn benchmark_attention_staging(
        &self,
        b: &CoreBlock,
        candidates: &[(&str, &ComputePipelineState, u32)],
    ) -> Result<()> {
        ensure!(b.ready && !b.compact, "retained real QKV required");
        let m = b.tokens;
        for (name, p, g) in candidates {
            ensure!(
                p.max_total_threads_per_threadgroup() >= u64::from(*g * 32),
                "{name} exceeds device threadgroup limit"
            );
        }
        let shape = Shape { m, n: HEADS, k: D };
        let reference = self.buffer((m * A * 2) as usize)?;
        let output = self.buffer((m * A * 2) as usize)?;
        let run = |p: &ComputePipelineState, out: &Buffer, groups_count: u32| -> Result<f64> {
            objc::rc::autoreleasepool(|| {
                let cb = self
                    .queue
                    .new_command_buffer()
                    .context("Metal command buffer allocation failed")?;
                Self::encode(
                    &cb,
                    p,
                    &[&b.q, &b.k, &b.v, out],
                    shape,
                    groups(m.div_ceil(groups_count * 8), HEADS),
                    u64::from(groups_count * 32),
                );
                cb.commit();
                cb.wait_until_completed();
                ensure!(
                    cb.status() == MTLCommandBufferStatus::Completed,
                    "Attention benchmark: {}",
                    Self::command_error(&cb)
                );
                let (a, z) = cb.gpu_times();
                Ok((z - a) * 1000.)
            })
        };
        run(&self.core.attention_float_stage, &reference, 8)?;
        for round in 0..6 {
            for step in 0..candidates.len() {
                let index = if round % 2 == 0 {
                    step
                } else {
                    candidates.len() - 1 - step
                };
                let (name, p, g) = candidates[index];
                let gpu_ms = run(p, &output, g)?;
                ensure!(
                    read_words(&reference) == read_words(&output),
                    "Attention {name} changed output"
                );
                println!(
                    "{}",
                    serde_json::json!({"route":name,"tokens":m,"gpu_ms":gpu_ms,"exact_words":m as usize*A as usize})
                );
            }
        }
        Ok(())
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn benchmark_fused_tiled_gate(
        &self,
        b: &CoreBlock,
        pipeline: &ComputePipelineState,
        m: u32,
        fragment: bool,
        split_m: bool,
    ) -> Result<()> {
        ensure!(
            b.ready && !b.compact && m <= b.tokens,
            "retained real activation required"
        );
        let h = self.half_workspace(b)?;
        let scales = &b
            .weight_scales
            .as_ref()
            .context("packed weights required")?[2];
        self.dispatch(
            if fragment {
                &self.core.half_fragment_pack
            } else {
                &self.core.half_tile_pack
            },
            &[&b.h2, &h.a, &h.sa],
            Shape { m, n: 0, k: H },
            groups(m.div_ceil(64), 1),
            256,
        )?;
        let gate = self.buffer((m * 2 * F * 2) as usize)?;
        let reference = self.buffer((m * F * 2) as usize)?;
        let output = self.buffer((m * F * 2) as usize)?;
        let run = |fused: bool, out: &Buffer| -> Result<(f64, f64)> {
            objc::rc::autoreleasepool(|| {
                let t = Instant::now();
                let cb = self
                    .queue
                    .new_command_buffer()
                    .context("Metal command buffer allocation failed")?;
                if fused {
                    Self::encode(
                        &cb,
                        pipeline,
                        &[&h.a, &b.weights[2], out, &self.silu_table, &h.sa, scales],
                        Shape { m, n: F, k: H },
                        groups(F / if fragment { 64 } else { 32 }, m.div_ceil(64)),
                        if split_m { 256 } else { 128 },
                    );
                } else {
                    Self::encode(
                        &cb,
                        if fragment {
                            &self.core.half_fragment_gemm
                        } else {
                            &self.core.half_tile_gemm
                        },
                        &[&h.a, &b.weights[2], &gate, &h.sa, scales],
                        Shape { m, n: 2 * F, k: H },
                        groups(2 * F / 64, m.div_ceil(64)),
                        if fragment {
                            self.core.fragment_threads
                        } else {
                            128
                        },
                    );
                    Self::encode(
                        &cb,
                        &self.swiglu,
                        &[&gate, out, &self.silu_table],
                        Shape { m, n: F, k: 0 },
                        linear_groups(m * F),
                        128,
                    );
                }
                cb.commit();
                cb.wait_until_completed();
                ensure!(
                    cb.status() == MTLCommandBufferStatus::Completed,
                    "gate fusion: {}",
                    Self::command_error(&cb)
                );

                let (a, z) = cb.gpu_times();
                Ok(((z - a) * 1000.0, t.elapsed().as_secs_f64() * 1000.0))
            })
        };
        run(false, &reference)?;
        for fused in [false, true, true, false, false, true, true, false] {
            let (gpu_ms, wall_ms) = run(fused, &output)?;
            ensure!(
                read_words(&reference) == read_words(&output),
                "fused gate changed BF16 hidden output"
            );
            println!(
                "{}",
                serde_json::json!({"projection":"mlp.fc1+swiglu","route":if fused {if split_m {"fused_fragment_gate_split_m"} else if fragment {"fused_fragment_gate"} else {"fused_tiled_gate"}} else {if fragment {"separate_fragment"} else {"separate"}},"rows":m,"gpu_ms":gpu_ms,"wall_ms":wall_ms,"exact_words":m as usize*F as usize,"intermediate_bytes_avoided":if fused{m as u64*2*F as u64*2}else{0}})
            );
        }
        Ok(())
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn benchmark_gate_exchange(
        &self,
        b: &CoreBlock,
        candidates: &[(&str, &ComputePipelineState, u64)],
        m: u32,
    ) -> Result<()> {
        ensure!(
            b.ready && !b.compact && m > 0 && m <= b.tokens,
            "retained activation required"
        );
        let h = self.half_workspace(b)?;
        let scales = &b
            .weight_scales
            .as_ref()
            .context("packed weights required")?[2];
        self.dispatch(
            &self.core.half_fragment_pack,
            &[&b.h2, &h.a, &h.sa],
            Shape { m, n: 0, k: H },
            groups(m.div_ceil(64), 1),
            256,
        )?;
        let reference = self.buffer((m * F * 2) as usize)?;
        let output = self.buffer((m * F * 2) as usize)?;
        let current = self
            .core
            .fragment_gate
            .as_ref()
            .context("current fused gate required")?;
        let run = |p: &ComputePipelineState, threads: u64, out: &Buffer| -> Result<(f64, f64)> {
            objc::rc::autoreleasepool(|| {
                let start = Instant::now();
                let cb = self
                    .queue
                    .new_command_buffer()
                    .context("Metal command allocation failed")?;
                Self::encode(
                    &cb,
                    p,
                    &[&h.a, &b.weights[2], out, &self.silu_table, &h.sa, scales],
                    Shape { m, n: F, k: H },
                    groups(F / 64, m.div_ceil(64)),
                    threads,
                );
                cb.commit();
                cb.wait_until_completed();
                ensure!(
                    cb.status() == MTLCommandBufferStatus::Completed,
                    "gate exchange: {}",
                    Self::command_error(&cb)
                );
                let (a, z) = cb.gpu_times();
                Ok(((z - a) * 1000., start.elapsed().as_secs_f64() * 1000.))
            })
        };
        run(current, 128, &reference)?;
        for round in 0..6 {
            for j in 0..=candidates.len() {
                let i = if round % 2 == 0 {
                    j
                } else {
                    candidates.len() - j
                };
                let (name, p, threads) = if i == 0 {
                    ("current", current, 128)
                } else {
                    candidates[i - 1]
                };
                let (gpu_ms, wall_ms) = run(p, threads, &output)?;
                ensure!(
                    read_words(&reference) == read_words(&output),
                    "{name} changed output"
                );
                println!(
                    "{}",
                    serde_json::json!({"route":name,"rows":m,"gpu_ms":gpu_ms,"wall_ms":wall_ms,"exact_words":m as u64*u64::from(F)})
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "native-gemm-tuning")]
    pub fn half_range(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let mut result = Vec::new();
        for (name, x, k) in [
            ("h1", &b.h1, H),
            ("h2", &b.h2, H),
            ("hidden", &b.hidden, F),
            ("qkv_weight", &b.weights[0], H),
            ("out_weight", &b.weights[1], A),
            ("fc1_weight", &b.weights[2], H),
            ("fc2_weight", &b.weights[3], F),
        ] {
            let x = read_words(x);
            let mut histogram = [0usize; 256];
            let mut blocks = vec![[0usize; 256]; x.len().div_ceil(64 * k as usize)];
            for (i, &w) in x.iter().enumerate() {
                if w & 0x7fff != 0 {
                    let exponent = ((w >> 7) & 255) as usize;
                    histogram[exponent] += 1;
                    blocks[i / (64 * k as usize)][exponent] += 1;
                }
            }
            let ranges=[0i32,1,2,3,4,6,8,10,12,14].map(|shift|{
                // All BF16 mantissas are exactly representable in scaled FP16
                // normal range [-14,15]; -17..-15 may also fit subnormal.
                let lo=(127-14-shift) as usize;let hi=(127+15-shift) as usize;
                let invalid=histogram[..lo].iter().sum::<usize>()+histogram[hi+1..].iter().sum::<usize>();
                let fallback=blocks.iter().filter(|b|b[..lo].iter().chain(&b[hi+1..]).any(|&v|v!=0)).count();
                serde_json::json!({"shift":shift,"outside_normal":invalid,"fallback_tiles_conservative":fallback})
            });
            result.push(serde_json::json!({"name":name,"elements":x.len(),"tiles":blocks.len(),"ranges":ranges,"min_exponent":histogram.iter().position(|&v|v>0).map(|i|i as i32-127),"max_exponent":histogram.iter().rposition(|&v|v>0).map(|i|i as i32-127)}));
        }
        Ok(serde_json::json!({"matrices":result}))
    }

    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_q4_fused(
        &self,
        cp: &Checkpoint,
        b: &mut CoreBlock,
    ) -> Result<serde_json::Value> {
        ensure!(
            cp.format == (Format::AffineQ4 { group: 64 }),
            "Q4 checkpoint required"
        );
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        self.dispatch(
            &self.core.attention_register8,
            &[&b.q, &b.k, &b.v, &attn],
            Shape { m, n: HEADS, k: D },
            groups(m.div_ceil(64), HEADS),
            256,
        )?;
        let mut result = Vec::new();
        let focused = std::env::var("P_IMAGE_Q4_FOCUSED").as_deref() == Ok("1");
        let indices = (0..Q4_FUSED.len())
            .filter(|&i| !focused || matches!(i, 1 | 2 | 6 | 8 | 9 | 11))
            .collect::<Vec<_>>();
        for ((name, n, k), x, w) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .zip(&b.weights)
            .map(|((p, x), w)| (p, x, w))
        {
            let p = self.upload(cp.view(&format!("blocks.0.{name}.weight"))?.data())?;
            let scale = self.upload(cp.view(&format!("blocks.0.{name}.scales"))?.data())?;
            let bias = self.upload(cp.view(&format!("blocks.0.{name}.biases"))?.data())?;
            let lut = self.buffer(n as usize * (k as usize / 64) * 32)?;
            let a = self.buffer(m as usize * n as usize * 2)?;
            let z = self.buffer(m as usize * n as usize * 2)?;
            let sh = Shape { m, n, k };
            let base = || {
                self.submit(|cb| {
                    Self::encode(
                        cb,
                        &self.expand,
                        &[&p, &scale, &bias, w],
                        sh,
                        linear_groups(n * (k / 8)),
                        128,
                    );
                    Self::encode(
                        cb,
                        &self.gemm[4],
                        &[x, w, &a],
                        sh,
                        Self::gemm_groups(sh, 4),
                        128,
                    );
                })
            };
            let run = |i: usize| {
                let (bm, bn, _) = Q4_FUSED[i];
                self.submit(|cb| {
                    let is_lut = Q4_FUSED[i].2.contains("_lut_");
                    if is_lut {
                        Self::encode(
                            cb,
                            &self.core.q4_lut,
                            &[&scale, &bias, &lut],
                            sh,
                            linear_groups(n * (k / 64)),
                            128,
                        );
                    }
                    let scales = if is_lut { &lut } else { &scale };
                    Self::encode(
                        cb,
                        &self.core.q4_fused[i],
                        &[x, &p, scales, &bias, &z],
                        sh,
                        groups(n.div_ceil(bn), m.div_ceil(bm)),
                        128,
                    );
                })
            };
            base()?;
            for &i in &indices {
                let name = Q4_FUSED[i].2;
                run(i)?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "fused Q4 mismatch: {name}"
                );
            }
            let mut times = vec![Vec::new(); indices.len() + 1];
            for round in 0..3 {
                for j in 0..times.len() {
                    let j = if round % 2 == 0 {
                        j
                    } else {
                        times.len() - 1 - j
                    };
                    times[j].push(if j == 0 {
                        base()?
                    } else {
                        run(indices[j - 1])?
                    });
                }
            }
            let medians = times
                .iter()
                .map(|t| {
                    let mut t = t.clone();
                    t.sort_by(f64::total_cmp);
                    t[1]
                })
                .collect::<Vec<_>>();
            result.push(serde_json::json!({"name":name,"elements":m as usize*n as usize,"expanded_bytes":w.length(),"packed_bytes":p.length()+scale.length()+bias.length(),"lut_bytes":lut.length(),"times_ms":times,"median_ms":medians,"exact":true}));
        }
        Ok(
            serde_json::json!({"tokens":m,"names":std::iter::once("expand+gemm_64_64_8_s4").chain(indices.iter().map(|&i|Q4_FUSED[i].2)).collect::<Vec<_>>(),"projections":result}),
        )
    }

    /// Actual model projections, with independent scratch so timing cannot
    /// overwrite a later input through the core block's aliased buffers.
    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_projection_ping(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        let attention = || {
            self.dispatch(
                &self.core.attention_register8,
                &[&b.q, &b.k, &b.v, &attn],
                Shape { m, n: HEADS, k: D },
                groups(m.div_ceil(64), HEADS),
                256,
            )
        };
        let mut attention_ms = Vec::new();
        for _ in 0..3 {
            attention_ms.push(attention()?);
        }
        let mut result = Vec::new();
        let tiles = (0..TILES.len())
            .filter(|&i| {
                i == 4
                    || TILES[i].3 == "gemm_ping_128_64_8"
                    || TILES[i].3 == "gemm_ping_64_128_8"
                    || TILES[i].3 == "gemm_ping_64_64_8"
            })
            .collect::<Vec<_>>();
        for ((name, n, k), x, w) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .zip(&b.weights)
            .map(|((p, x), w)| (p, x, w))
        {
            let a = self.buffer(m as usize * n as usize * 2)?;
            let z = self.buffer(m as usize * n as usize * 2)?;
            let sh = Shape { m, n, k };
            let run = |i: usize, y: &Buffer| {
                self.dispatch(&self.gemm[i], &[x, w, y], sh, Self::gemm_groups(sh, i), 128)
            };
            run(4, &a)?;
            let mut times = vec![Vec::new(); tiles.len()];
            for (j, &i) in tiles.iter().enumerate() {
                run(i, &z)?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "projection differs: {name}, {}",
                    TILES[i].3
                );
                times[j].reserve(5);
            }
            for r in 0..5 {
                for j in 0..tiles.len() {
                    let j = if r % 2 == 0 { j } else { tiles.len() - 1 - j };
                    times[j].push(run(tiles[j], &z)?);
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            result.push(serde_json::json!({"name":name,"elements":m as usize*n as usize,"times_ms":times,"median_ms":times.iter().map(|t|t[2]).collect::<Vec<_>>(),"exact":true}));
        }
        Ok(
            serde_json::json!({"tokens":m,"tiles":tiles.iter().map(|&i|TILES[i].3).collect::<Vec<_>>(),"attention_ms":attention_ms,"projections":result}),
        )
    }

    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_packed_projection(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        self.dispatch(
            &self.core.attention_register8,
            &[&b.q, &b.k, &b.v, &attn],
            Shape { m, n: HEADS, k: D },
            groups(m.div_ceil(64), HEADS),
            256,
        )?;
        let packed = self.buffer((2 * F * H * 2) as usize)?;
        let mut result = Vec::new();
        for ((name, n, k), x, w) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .zip(&b.weights)
            .map(|((p, x), w)| (p, x, w))
        {
            let a = self.buffer(m as usize * n as usize * 2)?;
            let z = self.buffer(m as usize * n as usize * 2)?;
            let sh = Shape { m, n, k };
            let base = || {
                self.dispatch(
                    &self.gemm[4],
                    &[x, w, &a],
                    sh,
                    Self::gemm_groups(sh, 4),
                    128,
                )
            };
            let mut variants = Vec::new();
            for (i, (bm, bn)) in [(64u32, 64u32), (64, 128), (128, 64)]
                .into_iter()
                .enumerate()
            {
                ensure!(n.is_multiple_of(bn), "invalid weight tile");
                let run = || {
                    self.submit(|cb| {
                        Self::encode(
                            cb,
                            &self.core.pack_weight,
                            &[w, &packed],
                            Shape { m: bn, n, k },
                            linear_groups(n * k / 4),
                            128,
                        );
                        Self::encode(
                            cb,
                            &self.core.packed_gemm[i],
                            &[x, &packed, &z],
                            sh,
                            groups(n.div_ceil(bn), m.div_ceil(bm)),
                            128,
                        );
                    })
                };
                base()?;
                run()?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "packed projection differs: {name}"
                );
                let mut bt = Vec::new();
                let mut pt = Vec::new();
                for j in 0..3 {
                    if j % 2 == 0 {
                        bt.push(base()?);
                        pt.push(run()?);
                    } else {
                        pt.push(run()?);
                        bt.push(base()?);
                    }
                }
                bt.sort_by(f64::total_cmp);
                pt.sort_by(f64::total_cmp);
                variants.push(
                    serde_json::json!({"bm":bm,"bn":bn,"base_ms":bt,"packed_ms":pt,"exact":true}),
                );
            }
            result.push(serde_json::json!({"name":name,"variants":variants}));
        }
        Ok(serde_json::json!({"tokens":m,"workspace_bytes":packed.length(),"projections":result}))
    }

    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(in crate::native_metal) fn benchmark_half_tile_layout(
        &self,
        b: &mut CoreBlock,
    ) -> Result<()> {
        ensure!(
            b.weight_scales.is_some() && !b.compact,
            "requires prepared half noncompact block"
        );
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        self.dispatch(
            &self.core.attention_register8,
            &[&b.q, &b.k, &b.v, &attn],
            Shape { m, n: HEADS, k: D },
            groups(m.div_ceil(64), HEADS),
            256,
        )?;
        let opts = CompileOptions::new();
        opts.set_language_version(MTLLanguageVersion::V3_1);
        opts.set_fast_math_enabled(false);
        let lib = self
            .device
            .new_library_with_source(
                concat!("#define NATIVE_GEMM_TUNING 1\n", projection_source!()),
                &opts,
            )
            .map_err(anyhow::Error::msg)?;
        let pipeline = |name: &str| -> Result<ComputePipelineState> {
            let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
            self.device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(anyhow::Error::msg)
        };
        let pack = pipeline("pack_half_tile64")?;
        let variants = [
            ("weight8", 8, false, "gemm_half_tile_w8"),
            ("both8", 8, true, "gemm_half_tile_both8"),
            ("both16", 16, true, "gemm_half_tile_both16"),
            ("both32", 32, true, "gemm_half_tile_both32"),
        ];
        let pipelines = variants
            .iter()
            .map(|v| pipeline(v.3))
            .collect::<Result<Vec<_>>>()?;
        let scratch = self.half_workspace(b)?;
        for (index, ((name, n, k), x)) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .enumerate()
        {
            let w = &b.weights[index];
            let sb = &b.weight_scales.as_ref().unwrap()[index];
            let a = self.buffer((m * n * 2) as usize)?;
            let z = self.buffer((m * n * 2) as usize)?;
            let pa = self.buffer((m.div_ceil(64) * 64 * k * 2) as usize)?;
            let pw = self.buffer((n.div_ceil(64) * 64 * k * 2) as usize)?;
            let sh = Shape { m, n, k };
            self.dispatch(
                &self.core.half_pack,
                &[x, &scratch.a, &scratch.sa],
                Shape { m, n: 0, k },
                groups(m.div_ceil(64), 1),
                256,
            )?;
            let baseline = |dest: &Buffer| {
                self.dispatch(
                    &self.core.cpu_half_gemm,
                    &[&scratch.a, w, dest, &scratch.sa, sb],
                    sh,
                    groups(n.div_ceil(64), m.div_ceil(64)),
                    128,
                )
            };
            baseline(&a)?;
            let mut results = Vec::new();
            for (i, (label, bk, both, _)) in variants.iter().enumerate() {
                let repack = |src: &Buffer, dest: &Buffer, rows: u32| {
                    self.dispatch(
                        &pack,
                        &[src, dest],
                        Shape { m: rows, n: *bk, k },
                        linear_groups(rows.div_ceil(64) * 64 * k / 8),
                        128,
                    )
                };
                let wp = repack(w, &pw, n)?;
                let ap = if *both {
                    repack(&scratch.a, &pa, m)?
                } else {
                    0.
                };
                let src = if *both { &pa } else { &scratch.a };
                let run = || {
                    self.dispatch(
                        &pipelines[i],
                        &[src, &pw, &z, &scratch.sa, sb],
                        sh,
                        groups(n.div_ceil(64), m.div_ceil(64)),
                        128,
                    )
                };
                run()?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "layout changed {name} {label}"
                );
                let mut old = Vec::new();
                let mut new = Vec::new();
                for j in 0..4 {
                    if j % 2 == 0 {
                        old.push(baseline(&a)?);
                        new.push(run()?);
                    } else {
                        new.push(run()?);
                        old.push(baseline(&a)?);
                    }
                }
                ensure!(
                    read_words(&a) == read_words(&z),
                    "layout changed {name} {label}"
                );
                results.push(serde_json::json!({"layout":label,"baseline_ms":old,"candidate_ms":new,"weight_pack_ms":wp,"activation_repack_ms":ap,"exact":true}));
            }
            println!(
                "{}",
                serde_json::json!({"projection":name,"tokens":m,"n":n,"k":k,"variants":results})
            );
        }
        Ok(())
    }

    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_half_shapes(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        self.dispatch(
            &self.core.attention_register8,
            &[&b.q, &b.k, &b.v, &attn],
            Shape { m, n: HEADS, k: D },
            groups(m.div_ceil(64), HEADS),
            256,
        )?;
        let scratch = self.half_workspace(b)?;
        let mut result = Vec::new();
        for ((name, n, k), x, w) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .zip(&b.weights)
            .map(|((p, x), w)| (p, x, w))
        {
            let a = self.buffer(m as usize * n as usize * 2)?;
            let z = self.buffer(m as usize * n as usize * 2)?;
            let sh = Shape { m, n, k };
            self.submit(|cb| {
                for (src, dest, scale, rows) in [
                    (x, &scratch.a, &scratch.sa, m),
                    (w, &scratch.b, &scratch.sb, n),
                ] {
                    Self::encode(
                        cb,
                        &self.core.half_pack,
                        &[src, dest, scale],
                        Shape { m: rows, n: 0, k },
                        groups(rows.div_ceil(64), 1),
                        256,
                    );
                }
            })?;
            let run = |i: usize, y: &Buffer| {
                let (bm, bn, _) = HALF_SHAPES[i];
                self.dispatch(
                    &self.core.half_shapes[i],
                    &[&scratch.a, &scratch.b, y, &scratch.sa, &scratch.sb],
                    sh,
                    groups(n.div_ceil(bn), m.div_ceil(bm)),
                    128,
                )
            };
            run(0, &a)?;
            for (i, &(_, _, name_tile)) in HALF_SHAPES.iter().enumerate().skip(1) {
                run(i, &z)?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "half shape changed output: {name} {}",
                    name_tile
                );
            }
            let mut times = vec![Vec::new(); HALF_SHAPES.len()];
            for r in 0..3 {
                for j in 0..times.len() {
                    let j = if r % 2 == 0 { j } else { times.len() - 1 - j };
                    times[j].push(run(j, &z)?);
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            result.push(serde_json::json!({"name":name,"times_ms":times,"median_ms":times.iter().map(|t|t[1]).collect::<Vec<_>>(),"exact":true}));
        }
        Ok(
            serde_json::json!({"tokens":m,"shapes":HALF_SHAPES,"projections":result,"scope":"GPU projection only, excludes packing; exact against current half projection"}),
        )
    }

    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_group_tiles(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        self.dispatch(
            &self.core.attention_register8,
            &[&b.q, &b.k, &b.v, &attn],
            Shape { m, n: HEADS, k: D },
            groups(m.div_ceil(64), HEADS),
            256,
        )?;
        let scratch = self.half_workspace(b)?;
        let mut result = Vec::new();
        let focused = std::env::var("P_IMAGE_GROUP_FOCUSED").as_deref() == Ok("1");
        let indices: Vec<usize> = (0..GROUP_TILES.len())
            .filter(|&i| !focused || matches!(i, 0 | 3 | 4 | 8))
            .collect();
        for ((name, n, k), x, w) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .zip(&b.weights)
            .map(|((p, x), w)| (p, x, w))
        {
            let a = self.buffer(m as usize * n as usize * 2)?;
            let z = self.buffer(m as usize * n as usize * 2)?;
            let sh = Shape { m, n, k };
            self.submit(|cb| {
                for (src, dest, scale, rows) in [
                    (x, &scratch.a, &scratch.sa, m),
                    (w, &scratch.b, &scratch.sb, n),
                ] {
                    Self::encode(
                        cb,
                        &self.core.half_pack,
                        &[src, dest, scale],
                        Shape { m: rows, n: 0, k },
                        groups(rows.div_ceil(64), 1),
                        256,
                    );
                }
            })?;
            let run = |i: usize, y: &Buffer| {
                let (bm, bn, threads, _) = GROUP_TILES[i];
                self.dispatch(
                    &self.core.group_tiles[i],
                    &[&scratch.a, &scratch.b, y, &scratch.sa, &scratch.sb],
                    sh,
                    groups(n.div_ceil(bn), m.div_ceil(bm)),
                    threads,
                )
            };
            run(0, &a)?;
            for &i in indices.iter().skip(1) {
                let name_tile = GROUP_TILES[i].3;
                run(i, &z)?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "group tile changed output: {name} {}",
                    name_tile
                );
            }
            let mut times = vec![Vec::new(); indices.len()];
            for r in 0..if focused { 7 } else { 3 } {
                for j in 0..times.len() {
                    let j = if r % 2 == 0 { j } else { times.len() - 1 - j };
                    times[j].push(run(indices[j], &z)?);
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            result.push(serde_json::json!({"name":name,"times_ms":times,"median_ms":times.iter().map(|t|t[t.len()/2]).collect::<Vec<_>>(),"exact":true}));
        }
        Ok(
            serde_json::json!({"tokens":m,"shapes":indices.iter().map(|&i|GROUP_TILES[i]).collect::<Vec<_>>(),"projections":result,"scope":"GPU projection only, excludes packing; exact against current half projection"}),
        )
    }

    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_attention_mixed(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let sh = Shape { m, n: HEADS, k: D };
        let a = self.buffer((m * A * 2) as usize)?;
        let z = self.buffer((m * A * 2) as usize)?;
        let pipelines = std::iter::once(&self.core.attention_wide)
            .chain(self.core.attention_mixed.iter())
            .collect::<Vec<_>>();
        let packed = [
            self.buffer((m * A * 2) as usize)?,
            self.buffer((m * A * 2) as usize)?,
            self.buffer((m * A * 2) as usize)?,
        ];
        let flags = self.buffer(HEADS as usize * 4)?;
        let nt = (m * 32).div_ceil(4096);
        let tiles = self.buffer((nt * HEADS * 4) as usize)?;
        let run = |i: usize, y: &Buffer| {
            self.submit(|cb| {
                if i == 12 {
                    Self::encode(
                        cb,
                        &self.core.attention_check_tiles,
                        &[&b.q, &b.k, &tiles],
                        sh,
                        groups(nt, HEADS),
                        256,
                    );
                    Self::encode(
                        cb,
                        &self.core.attention_pack_tiles,
                        &[&b.q, &b.k, &packed[0], &packed[1], &tiles, &flags],
                        sh,
                        groups(nt, HEADS),
                        256,
                    );
                    Self::encode(
                        cb,
                        &self.core.attention_checked,
                        &[&packed[0], &packed[1], &b.v, y, &flags],
                        sh,
                        groups(m.div_ceil(64), HEADS),
                        256,
                    );
                    return;
                }
                if i == 11 {
                    Self::encode(
                        cb,
                        &self.core.attention_pack_checked,
                        &[&b.q, &b.k, &packed[0], &packed[1], &flags],
                        sh,
                        groups(HEADS, 1),
                        256,
                    );
                    Self::encode(
                        cb,
                        &self.core.attention_checked,
                        &[&packed[0], &packed[1], &b.v, y, &flags],
                        sh,
                        groups(m.div_ceil(64), HEADS),
                        256,
                    );
                    return;
                }
                let qk = matches!(i, 4 | 6 | 9);
                let pv = i == 5 || i == 6;
                for (index, src) in [&b.q, &b.k, &b.v].into_iter().enumerate() {
                    if (index < 2 && qk) || (index == 2 && pv) {
                        Self::encode(
                            cb,
                            &self.core.attention_pack_half,
                            &[src, &packed[index]],
                            Shape {
                                m: m * A,
                                n: 0,
                                k: if index < 2 { 32 } else { 16 },
                            },
                            linear_groups(m * A / 4),
                            128,
                        );
                    }
                }
                let q = if qk { &packed[0] } else { &b.q };
                let k = if qk { &packed[1] } else { &b.k };
                let v = if pv { &packed[2] } else { &b.v };
                Self::encode(
                    cb,
                    pipelines[i],
                    &[q, k, v, y],
                    sh,
                    groups(m.div_ceil(64), HEADS),
                    256,
                );
            })
        };
        let indices: Vec<usize> =
            if std::env::var("P_IMAGE_ATTENTION_MIXED_FOCUS").as_deref() == Ok("1") {
                vec![0, 11, 12]
            } else {
                (0..=pipelines.len() + 1).collect()
            };
        let names = [
            "wide_fp32",
            "half_qk",
            "half_pv",
            "half_both",
            "prepacked_qk",
            "prepacked_pv",
            "prepacked_both",
            "skip_rescale",
            "key32",
            "key32_qk",
            "key32_skip",
            "checked_qk",
            "tiled_checked_qk",
        ];
        run(0, &a)?;
        let mut stats = Vec::new();
        for &i in &indices {
            run(i, &z)?;
            let mut norm = 0f64;
            let mut err = 0f64;
            let mut max = 0f64;
            let mut changed = 0usize;
            for (&x, &y) in read_words(&a).iter().zip(read_words(&z)) {
                let x1 = from_bf16(x) as f64;
                let y1 = from_bf16(y) as f64;
                ensure!(x1.is_finite() && y1.is_finite(), "nonfinite attention");
                norm += x1 * x1;
                let d = (x1 - y1).abs();
                err += d * d;
                max = max.max(d);
                changed += usize::from(x != y);
            }
            stats.push(serde_json::json!({"relative_l2":(err/norm).sqrt(),"max_abs":max,"changed":changed}));
        }
        let mut times = vec![Vec::new(); indices.len()];
        for r in 0..7 {
            for j in 0..indices.len() {
                let j = if r % 2 == 0 { j } else { indices.len() - 1 - j };
                times[j].push(run(indices[j], &z)?);
            }
        }
        let median = times
            .iter()
            .map(|t| {
                let mut t = t.clone();
                t.sort_by(f64::total_cmp);
                t[3]
            })
            .collect::<Vec<_>>();
        let mut pack_times = [Vec::new(), Vec::new()];
        for r in 0..9 {
            for j in [r % 2, 1 - r % 2] {
                let ms = self.submit(|cb| {
                    if j == 0 {
                        Self::encode(
                            cb,
                            &self.core.attention_pack_checked,
                            &[&b.q, &b.k, &packed[0], &packed[1], &flags],
                            sh,
                            groups(HEADS, 1),
                            256,
                        );
                    } else {
                        Self::encode(
                            cb,
                            &self.core.attention_check_tiles,
                            &[&b.q, &b.k, &tiles],
                            sh,
                            groups(nt, HEADS),
                            256,
                        );
                        Self::encode(
                            cb,
                            &self.core.attention_pack_tiles,
                            &[&b.q, &b.k, &packed[0], &packed[1], &tiles, &flags],
                            sh,
                            groups(nt, HEADS),
                            256,
                        );
                    }
                })?;
                pack_times[j].push(ms);
            }
        }
        let pack_median = pack_times.each_ref().map(|v| {
            let mut v = v.clone();
            v.sort_by(f64::total_cmp);
            v[4]
        });
        let max_qkv = [&b.q, &b.k, &b.v].map(|b| {
            read_words(b)
                .iter()
                .map(|&x| from_bf16(x).abs())
                .fold(0f32, f32::max)
        });
        Ok(
            serde_json::json!({"tokens":m,"elements":read_words(&a).len(),"names":indices.iter().map(|&i|names[i]).collect::<Vec<_>>(),"times_ms":times,"median_ms":median,"errors":stats,"max_qkv":max_qkv,"pack_times_ms":pack_times,"pack_median_ms":pack_median,"tile_flag_bytes":tiles.length(),"checked_heads":unsafe{std::slice::from_raw_parts(flags.contents().cast::<u32>(),HEADS as usize)}.iter().sum::<u32>()}),
        )
    }

    /// Compare the register-only softmax with the current path on the actual
    /// Q/K/V generated by a completed core block. No synthetic inputs.
    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_attention_registers(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let shape = Shape { m, n: HEADS, k: D };
        let run = |p: &ComputePipelineState, y: &Buffer, g: u32| -> Result<f64> {
            ensure!(
                p.max_total_threads_per_threadgroup() >= u64::from(g * 32),
                "unsupported attention group count"
            );
            self.dispatch(
                p,
                &[&b.q, &b.k, &b.v, y],
                shape,
                groups(m.div_ceil(g * 8), HEADS),
                u64::from(g * 32),
            )
        };
        let a = self.buffer((m * A * 2) as usize)?;
        let z = self.buffer((m * A * 2) as usize)?;
        let focused = std::env::var("P_IMAGE_ATTENTION_FOCUSED").as_deref() == Ok("1");
        let mut variants = vec![(
            "attention_register8_pad8",
            8,
            &self.core.attention_register8,
        )];
        if !focused {
            variants.push(("attention_shared4", 4, &self.core.attention_shared4));
        }
        for ((name, g), p) in ATTENTION_TRIALS.iter().zip(&self.core.attention_trials) {
            if *name == "attention_register8_pad8" {
                continue;
            }
            if !focused
                || matches!(
                    *name,
                    "attention_wide1_g8" | "attention_load2_g8" | "attention_ping8_pad0"
                )
            {
                variants.push((name, *g, p));
            }
        }
        run(variants[0].2, &a, variants[0].1)?;
        let mut exact = Vec::new();
        for (_, g, p) in &variants {
            run(p, &z, *g)?;
            exact.push(read_words(&a) == read_words(&z));
        }
        let mut times = vec![Vec::new(); variants.len()];
        for round in 0..if focused { 9 } else { 5 } {
            for i in 0..variants.len() {
                let i = if round % 2 == 0 {
                    i
                } else {
                    variants.len() - 1 - i
                };
                times[i].push(run(variants[i].2, &z, variants[i].1)?);
            }
        }
        for (i, (_, g, p)) in variants.iter().enumerate() {
            run(p, &z, *g)?;
            exact[i] &= read_words(&a) == read_words(&z);
        }
        ensure!(exact.iter().all(|v| *v), "attention trial changed output");
        let medians = times
            .iter()
            .map(|t| {
                let mut t = t.clone();
                t.sort_by(f64::total_cmp);
                t[t.len() / 2]
            })
            .collect::<Vec<_>>();
        Ok(
            serde_json::json!({"tokens":m,"heads":HEADS,"elements":read_words(&a).len(),"names":variants.iter().map(|v|v.0).collect::<Vec<_>>(),"exact":exact,"times_ms":times,"median_ms":medians}),
        )
    }
}

#[cfg(all(test, not(feature = "native-gemm-tuning")))]
impl CoreBlock {
    pub(in crate::native_metal) fn gate_compact_for_test(&self) -> bool {
        self.gate_compact
    }
}
