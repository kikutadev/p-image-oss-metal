//! Core projection, attention and residual execution with bounded recovery.
use super::*;

// Phase order is significant: compact activations reuse buffers across phases.
const INPUT_NORM: u16 = 1;
const QKV: u16 = 32;
const QKV_ROPE: u16 = 64;
const ATTENTION: u16 = 2;
const OUT_PROJECTION: u16 = 4;
const RESIDUAL_NORM: u16 = 128;
const FC1: u16 = 8;
const SWIGLU: u16 = 256;
const FC2: u16 = 16;
const RESIDUAL: u16 = 512;
const PHASES: [u16; 10] = [
    INPUT_NORM,
    QKV,
    QKV_ROPE,
    ATTENTION,
    OUT_PROJECTION,
    RESIDUAL_NORM,
    FC1,
    SWIGLU,
    FC2,
    RESIDUAL,
];
const PROJECTION_PHASES: [u16; 4] = [QKV, OUT_PROJECTION, FC1, FC2];
const ALL_PHASES: u16 = INPUT_NORM
    | QKV
    | QKV_ROPE
    | ATTENTION
    | OUT_PROJECTION
    | RESIDUAL_NORM
    | FC1
    | SWIGLU
    | FC2
    | RESIDUAL;
const COARSE_PHASES: [u16; 5] = [
    INPUT_NORM | QKV | QKV_ROPE,
    ATTENTION,
    OUT_PROJECTION | RESIDUAL_NORM,
    FC1 | SWIGLU,
    FC2 | RESIDUAL,
];

#[cfg(test)]
const PHASE_NAMES: [&str; 10] = [
    "rms",
    "qkv_projection",
    "qkv_rope",
    "attention",
    "out_projection",
    "residual_rms",
    "fc1",
    "swiglu",
    "fc2",
    "residual",
];

impl Runtime {
    pub fn run_core_block(&self, b: &mut CoreBlock) -> Result<f64> {
        if let Some(variant) = self.half_variant.filter(|_| b.tokens >= 2048) {
            #[cfg(not(feature = "native-gemm-tuning"))]
            ensure!(
                b.weight_scales.is_some(),
                "cpu8 requires original BF16 or CPU-prepared Q4 weights"
            );
            let workspace = match b.half_workspace.take() {
                Some(w) => w,
                None => self.half_workspace(b)?,
            };
            let variant = if variant == 9 && b.weight_scales.is_none() {
                0
            } else {
                variant
            };
            let result = self.run_core_block_half(b, &workspace, variant);
            b.half_workspace = Some(workspace);
            return result;
        }
        // Qualified on real 4MP inputs on M1 Max. Keep the baseline on
        // other hardware and short text/refiner sequences.
        let tile = if self.device_name() == "Apple M1 Max" && b.tokens >= 2048 {
            4
        } else {
            0
        };
        #[cfg(feature = "native-gemm-tuning")]
        let tile = if tile == 4 && self.ping_variant {
            TILES
                .iter()
                .position(|t| t.3 == "gemm_ping_128_64_8")
                .expect("ping tile")
        } else {
            tile
        };
        self.run_core_block_impl(b, true, tile, None)
    }
    pub fn run_core_block_half(
        &self,
        b: &mut CoreBlock,
        w: &HalfWorkspace,
        k: usize,
    ) -> Result<f64> {
        ensure!(
            k < 10 && (k == 9) == b.weight_scales.is_some(),
            "invalid half tile or weight format"
        );
        self.run_core_block_impl(b, true, 4, Some((w, k)))
    }

    /// Diagnostic tile selection, not a public renderer option.
    pub fn run_core_block_variant(
        &self,
        b: &mut CoreBlock,
        shared: bool,
        tile: usize,
    ) -> Result<f64> {
        ensure!(!b.compact, "diagnostic requires noncompact block");
        ensure!(
            b.weight_scales.is_none(),
            "BF16 diagnostic cannot consume CPU packed weights"
        );
        self.run_core_block_impl(b, shared, tile, None)
    }
    pub(super) fn run_core_block_impl(
        &self,
        b: &mut CoreBlock,
        shared: bool,
        tile: usize,
        half: Option<(&HalfWorkspace, usize)>,
    ) -> Result<f64> {
        ensure!(
            b.weight_scales.is_none() || half.is_some_and(|(_, v)| v == 9),
            "CPU-packed weights require CPU half arithmetic"
        );
        #[cfg(not(feature = "native-gemm-tuning"))]
        ensure!(
            !b.gate_compact || {
                #[cfg(test)]
                {
                    self.core.fragment_gate.is_some()
                        && self.q4_direct == 5
                        && half.is_some_and(|(_, v)| v == 9)
                }
                #[cfg(not(test))]
                {
                    false
                }
            },
            "compact gate requires fusion kernel"
        );
        ensure!(tile < TILES.len(), "invalid tile");
        b.ready = false;
        #[cfg(feature = "native-gemm-tuning")]
        if self.packed_variant && b.tokens >= 2048 && half.is_none() && b.packed_workspace.is_none()
        {
            b.packed_workspace = Some(self.buffer((2 * F * H * 2) as usize)?);
        }
        let m = b.tokens;
        let shape = |n, k| Shape { m, n, k };
        let tiled = matches!(self.q4_direct, 4 | 5)
            && b.format == (Format::AffineQ4 { group: 64 })
            && b.weight_scales.is_some();
        let h = shape(H, 0);
        let encode_phase = |cb: &CommandBufferRef, mask: u16, row_slice: Option<(u32, u32)>| {
            let gemm = |x: &BufferRef, w: &BufferRef, y: &BufferRef, n, k| {
                self.encode_core_projection(
                    cb,
                    b,
                    (x, w, y),
                    shape(n, k),
                    half,
                    tile,
                    tiled,
                    row_slice,
                );
            };
            let use_register = shared
                && self.device_name() == "Apple M1 Max"
                && m >= 2048
                && self
                    .core
                    .attention_register8
                    .max_total_threads_per_threadgroup()
                    >= 256;
            #[cfg(feature = "native-gemm-tuning")]
            let half_qk = self.half_qk == 1
                && b.compact
                && use_register
                && self.core.attention_mixed[3].max_total_threads_per_threadgroup() >= 256;
            if mask & INPUT_NORM != 0 {
                Self::encode(
                    cb,
                    &self.core.rms,
                    &[
                        &b.x,
                        &b.norms[0],
                        &b.modulation[0],
                        &b.modulation[1],
                        &b.rows,
                        &b.h1,
                    ],
                    h,
                    groups(m, 1),
                    self.core.rms.max_total_threads_per_threadgroup().min(1024),
                );
            }
            if mask & QKV != 0 {
                gemm(&b.h1, &b.weights[0], &b.qkv, 3 * A, H);
            }
            if mask & QKV_ROPE != 0 {
                let qkv = &self.core.qkv;
                #[cfg(feature = "native-gemm-tuning")]
                let qkv = if half_qk { &self.core.qkv_half } else { qkv };
                Self::encode(
                    cb,
                    qkv,
                    &[
                        &b.qkv,
                        &b.norms[2],
                        &b.norms[3],
                        &b.cos,
                        &b.sin,
                        &b.q,
                        &b.k,
                        &b.v,
                    ],
                    shape(
                        HEADS,
                        if b.format == Format::PublisherBf16 {
                            A
                        } else {
                            D
                        },
                    ),
                    groups(m, HEADS),
                    32,
                );
            }
            if mask & ATTENTION != 0 {
                let (attention, queries, threads) = if use_register {
                    #[cfg(not(test))]
                    let g = 8;
                    #[cfg(test)]
                    let g = self.core.attention_test_groups;
                    #[cfg(not(test))]
                    let q = g * 8;
                    #[cfg(test)]
                    let q = self.core.attention_test_queries;
                    (&self.core.attention_register8, q, u64::from(g * 32))
                } else if shared {
                    (&self.core.attention_shared4, 32, 128)
                } else {
                    (&self.core.attention, 8, 32)
                };
                #[cfg(feature = "native-gemm-tuning")]
                let attention = if self.ping_variant && use_register {
                    let index = ATTENTION_TRIALS
                        .iter()
                        .position(|&(n, _)| n == "attention_ping8_pad16")
                        .expect("ping attention");
                    &self.core.attention_trials[index]
                } else {
                    attention
                };
                // Qualified with real BF16 7863-token data. Keep the
                // existing kernel on smaller sequences and Q4 checkpoints.
                let wide = self.wide_attention.unwrap_or(
                    !cfg!(feature = "native-gemm-tuning")
                        && m >= 7863
                        && b.format == Format::PublisherBf16,
                );
                let attention = if wide
                    && use_register
                    && self.core.attention_wide.max_total_threads_per_threadgroup() >= 256
                {
                    &self.core.attention_wide
                } else {
                    attention
                };
                // Exact BF16 inputs, FP32 MMA and softmax ordering are
                // unchanged. Share the BF16-to-FP32 conversion across
                // eight query groups; skip multiplication by one only.
                let float_stage = tiled
                    && use_register
                    && self.wide_attention.is_none()
                    && self
                        .core
                        .attention_float_stage
                        .max_total_threads_per_threadgroup()
                        >= 256;
                #[cfg(test)]
                let float_stage = float_stage && !self.core.attention_test_override;
                let attention = if float_stage {
                    &self.core.attention_float_stage
                } else {
                    attention
                };
                #[cfg(feature = "native-gemm-tuning")]
                let attention = if half_qk {
                    &self.core.attention_mixed[3]
                } else {
                    attention
                };
                let checked = b.qk_flags.as_ref().filter(|_| {
                    self.half_qk >= 2
                        && use_register
                        && self
                            .core
                            .attention_checked
                            .max_total_threads_per_threadgroup()
                            >= 256
                });
                if let Some(flags) = checked {
                    #[cfg(feature = "native-gemm-tuning")]
                    let tiled = b.qk_tiles.as_ref().filter(|_| self.half_qk == 3);
                    #[cfg(not(feature = "native-gemm-tuning"))]
                    let tiled: Option<&Buffer> = None;
                    if let Some(tiles) = tiled {
                        #[cfg(feature = "native-gemm-tuning")]
                        {
                            let nt = (m * 32).div_ceil(4096);
                            Self::encode(
                                cb,
                                &self.core.attention_check_tiles,
                                &[&b.q, &b.k, tiles],
                                shape(HEADS, D),
                                groups(nt, HEADS),
                                256,
                            );
                            Self::encode(
                                cb,
                                &self.core.attention_pack_tiles,
                                &[&b.q, &b.k, &b.q, &b.k, tiles, flags],
                                shape(HEADS, D),
                                groups(nt, HEADS),
                                256,
                            );
                        }
                        #[cfg(not(feature = "native-gemm-tuning"))]
                        let _ = tiles;
                    } else {
                        Self::encode(
                            cb,
                            &self.core.attention_pack_checked,
                            &[&b.q, &b.k, &b.q, &b.k, flags],
                            shape(HEADS, D),
                            groups(HEADS, 1),
                            256,
                        );
                    }
                    Self::encode(
                        cb,
                        &self.core.attention_checked,
                        &[&b.q, &b.k, &b.v, &b.attn, flags],
                        shape(HEADS, D),
                        groups(m.div_ceil(64), HEADS),
                        256,
                    );
                    #[cfg(test)]
                    if let Some(fallback) = &self.core.attention_checked_fallback {
                        Self::encode(
                            cb,
                            fallback,
                            &[&b.q, &b.k, &b.v, &b.attn, flags],
                            shape(HEADS, D),
                            groups(m.div_ceil(64), HEADS),
                            256,
                        );
                    }
                } else {
                    #[cfg(test)]
                    if let Some(pack) = &self.core.attention_lane_pack {
                        let bytes = u64::from(m.div_ceil(16) * 16) * u64::from(HEADS * D * 2);
                        assert!(
                            b.qkv.length() >= bytes * 2 && b.qkv.contents() != b.attn.contents()
                        );
                        Self::encode_offsets(
                            cb,
                            pack,
                            (&[&b.k, &b.v, &b.qkv, &b.qkv], &[0, 0, 0, bytes]),
                            shape(HEADS, D),
                            groups((m.div_ceil(16) * 16 * 64).div_ceil(256), HEADS),
                            256,
                        );
                        Self::encode_offsets(
                            cb,
                            attention,
                            (&[&b.q, &b.qkv, &b.qkv, &b.attn], &[0, 0, bytes, 0]),
                            shape(HEADS, D),
                            groups(m.div_ceil(queries), HEADS),
                            threads,
                        );
                    } else {
                        Self::encode(
                            cb,
                            attention,
                            &[&b.q, &b.k, &b.v, &b.attn],
                            shape(HEADS, D),
                            groups(m.div_ceil(queries), HEADS),
                            threads,
                        );
                    }
                    #[cfg(not(test))]
                    Self::encode(
                        cb,
                        attention,
                        &[&b.q, &b.k, &b.v, &b.attn],
                        shape(HEADS, D),
                        groups(m.div_ceil(queries), HEADS),
                        threads,
                    );
                }
            }
            if mask & OUT_PROJECTION != 0 {
                gemm(&b.attn, &b.weights[1], &b.attention, H, A);
            }
            if mask & RESIDUAL_NORM != 0 {
                #[cfg(feature = "native-gemm-tuning")]
                let fuse_rms = self.fusion & 1 != 0
                    && self.core.fused_rms.max_total_threads_per_threadgroup()
                        >= self.core.rms.max_total_threads_per_threadgroup().min(1024);
                #[cfg(not(feature = "native-gemm-tuning"))]
                let fuse_rms = false;
                if fuse_rms {
                    #[cfg(feature = "native-gemm-tuning")]
                    Self::encode(
                        cb,
                        &self.core.fused_rms,
                        &[
                            &b.x,
                            &b.attention,
                            &b.modulation[2],
                            &b.norms[1],
                            &b.modulation[3],
                            &b.modulation[4],
                            &b.rows,
                            &b.residual,
                            &b.h2,
                        ],
                        h,
                        groups(m, 1),
                        self.core.rms.max_total_threads_per_threadgroup().min(1024),
                    );
                } else {
                    Self::encode(
                        cb,
                        &self.core.residual,
                        &[&b.x, &b.attention, &b.modulation[2], &b.rows, &b.residual],
                        h,
                        linear_groups(m * H),
                        128,
                    );
                    Self::encode(
                        cb,
                        &self.core.rms,
                        &[
                            &b.residual,
                            &b.norms[1],
                            &b.modulation[3],
                            &b.modulation[4],
                            &b.rows,
                            &b.h2,
                        ],
                        h,
                        groups(m, 1),
                        self.core.rms.max_total_threads_per_threadgroup().min(1024),
                    );
                }
            }
            #[cfg(feature = "native-gemm-tuning")]
            let fuse_gate = (self.fusion & 2 != 0 || b.gate_compact)
                && m >= 2048
                && (half.is_none() || half.is_some_and(|(_, v)| v == 9));
            #[cfg(not(feature = "native-gemm-tuning"))]
            let fuse_gate = false;
            #[cfg(all(test, not(feature = "native-gemm-tuning")))]
            let fuse_gate = fuse_gate || (b.gate_compact && self.core.fragment_gate.is_some());
            if mask & FC1 != 0 {
                #[cfg(all(test, not(feature = "native-gemm-tuning")))]
                if let Some(pipeline) = self.core.fragment_gate.as_ref().filter(|_| b.gate_compact)
                {
                    let (workspace, _) = half.expect("fragment gate requires half workspace");
                    let (first, count) = row_slice.unwrap_or((0, m));
                    let scales = &b.weight_scales.as_ref().expect("fragment scales")[2];
                    Self::encode_offsets(
                        cb,
                        &self.core.half_fragment_pack,
                        (
                            &[&b.h2, &workspace.a, &workspace.sa],
                            &[u64::from(first) * u64::from(H) * 2, 0, 0],
                        ),
                        Shape {
                            m: count,
                            n: 0,
                            k: H,
                        },
                        groups(count.div_ceil(64), 1),
                        256,
                    );
                    Self::encode_offsets(
                        cb,
                        pipeline,
                        (
                            &[
                                &workspace.a,
                                &b.weights[2],
                                &b.hidden,
                                &self.silu_table,
                                &workspace.sa,
                                scales,
                            ],
                            &[0, 0, u64::from(first) * u64::from(F) * 2, 0, 0, 0],
                        ),
                        Shape {
                            m: count,
                            n: F,
                            k: H,
                        },
                        groups(F / 64, count.div_ceil(64)),
                        128,
                    );
                } else if !fuse_gate {
                    gemm(&b.h2, &b.weights[2], &b.gate_value, 2 * F, H);
                }
                #[cfg(not(all(test, not(feature = "native-gemm-tuning"))))]
                if fuse_gate {
                    #[cfg(feature = "native-gemm-tuning")]
                    if let Some((h, _)) = half {
                        Self::encode(
                            cb,
                            &self.core.half_pack,
                            &[&b.h2, &h.a, &h.sa],
                            shape(0, H),
                            groups(m.div_ceil(64), 1),
                            256,
                        );
                        Self::encode(
                            cb,
                            &self.core.fused_gate[1 + 2 * usize::from(b.gate_compact)],
                            &[
                                &h.a,
                                &b.weights[2],
                                &b.hidden,
                                &b.gate_value,
                                &self.silu_table,
                                &h.sa,
                                &b.weight_scales.as_ref().expect("half scales")[2],
                            ],
                            shape(F, H),
                            groups(F.div_ceil(32), m.div_ceil(64)),
                            128,
                        );
                    } else {
                        Self::encode(
                            cb,
                            &self.core.fused_gate[2 * usize::from(b.gate_compact)],
                            &[
                                &b.h2,
                                &b.weights[2],
                                &b.hidden,
                                &b.gate_value,
                                &self.silu_table,
                            ],
                            shape(F, H),
                            groups(F.div_ceil(32), m.div_ceil(64)),
                            128,
                        );
                    }
                } else {
                    gemm(&b.h2, &b.weights[2], &b.gate_value, 2 * F, H);
                }
            }
            if mask & SWIGLU != 0 && !fuse_gate {
                Self::encode(
                    cb,
                    &self.swiglu,
                    &[&b.gate_value, &b.hidden, &self.silu_table],
                    shape(F, 0),
                    linear_groups(m * F),
                    128,
                );
            }
            if mask & FC2 != 0 {
                gemm(&b.hidden, &b.weights[3], &b.mlp, H, F);
            }
            if mask & RESIDUAL != 0 {
                Self::encode(
                    cb,
                    &self.core.residual,
                    &[&b.residual, &b.mlp, &b.modulation[5], &b.rows, &b.output],
                    h,
                    linear_groups(m * H),
                    128,
                );
            }
        };
        use std::sync::atomic::Ordering;
        let start = Instant::now();

        let split = |fine: bool| -> Result<()> {
            if fine
                && (half.is_none() || half.is_some_and(|(_, v)| v == 9))
                && !cfg!(feature = "native-gemm-tuning")
                && m >= 2048
            {
                // Separate the large projections into independent aligned row
                // slices; normal dispatch remains unchanged. Scratch buffers
                // still have their full dimensions for elementwise/attention.
                for phase in PHASES {
                    if PROJECTION_PHASES.contains(&phase) {
                        for first in (0..m).step_by(512) {
                            let mut pending = vec![(first, (m - first).min(512))];
                            while let Some((first, count)) = pending.pop() {
                                match self
                                    .submit(|cb| encode_phase(cb, phase, Some((first, count))))
                                {
                                    Ok(_) => {}
                                    Err(error) if is_interactivity_error(&error) && count > 64 => {
                                        // A failed command may partially write its own output,
                                        // but never reads that output or modifies its inputs.
                                        // Retrying only the failed row interval is safe.
                                        let left = (count.div_ceil(128) * 64).min(count - 1);
                                        pending.push((first + left, count - left));
                                        pending.push((first, left));
                                    }
                                    Err(error) => {
                                        return Err(error.context(format!(
                                            "split projection {phase} rows {first}..{}",
                                            first + count
                                        )));
                                    }
                                }
                            }
                        }
                    } else {
                        self.submit(|cb| encode_phase(cb, phase, None))
                            .with_context(|| format!("split block phase {phase}"))?;
                    }
                }
            } else {
                for phase in COARSE_PHASES {
                    self.submit(|cb| encode_phase(cb, phase, None))
                        .with_context(|| format!("split block phase {phase}"))?;
                }
            }
            Ok(())
        };
        #[cfg(test)]
        if self.core.phase_profile && tiled {
            let mut phases = Vec::new();
            for (name, mask) in PHASE_NAMES.into_iter().zip(PHASES) {
                let (wall_ms, gpu_ms) = objc::rc::autoreleasepool(|| -> Result<_> {
                    use objc::{msg_send, sel, sel_impl};
                    let t = Instant::now();
                    let cb = self.queue.new_command_buffer();
                    encode_phase(cb, mask, None);
                    cb.commit();
                    cb.wait_until_completed();
                    ensure!(
                        cb.status() == MTLCommandBufferStatus::Completed,
                        "profile phase {name}: {}",
                        Self::command_error(cb)
                    );
                    #[allow(unexpected_cfgs)]
                    let a: f64 = unsafe { msg_send![cb, GPUStartTime] };
                    #[allow(unexpected_cfgs)]
                    let z: f64 = unsafe { msg_send![cb, GPUEndTime] };
                    Ok((t.elapsed().as_secs_f64() * 1000.0, (z - a) * 1000.0))
                })?;
                phases.push(serde_json::json!({"phase":name,"wall_ms":wall_ms,"gpu_ms":gpu_ms}));
            }
            let accepted = b.qk_flags.as_ref().map(|flags| {
                let flags = unsafe {
                    std::slice::from_raw_parts(flags.contents().cast::<u32>(), HEADS as usize)
                };
                flags.iter().filter(|&&v| v == 1).count()
            });
            println!(
                "{}",
                serde_json::json!({"phase_profile":phases,"tokens":m,"checked_heads":accepted})
            );
            b.ready = true;
            return Ok(start.elapsed().as_secs_f64() * 1000.0);
        }
        let forced = self.split_blocks.load(Ordering::Relaxed);
        let force_fine = self.split_projections;
        let mut remaining = self.split_recovery.load(Ordering::Relaxed);
        let mut needs_split = forced || force_fine || remaining > 0;
        if !needs_split && let Err(error) = self.submit(|cb| encode_phase(cb, ALL_PHASES, None)) {
            if !is_interactivity_error(&error) {
                return Err(error);
            }
            eprintln!("Metal interactivity error; retrying block in smaller submissions: {error}");
            needs_split = true;
            remaining = 8;
        }
        if needs_split {
            // Restart the complete layer, not a partially written phase.
            // In particular the Q/K phase may already have packed its input.
            for attempt in 0..=3 {
                match split(force_fine || remaining > 0 || attempt > 0) {
                    Ok(()) => break,
                    Err(error) if attempt < 3 && is_interactivity_error(&error) => {
                        eprintln!(
                            "Metal interactivity during split block; restarting layer (retry {}/3): {error:#}",
                            attempt + 1
                        );
                        remaining = 8;
                        std::thread::sleep(std::time::Duration::from_millis(
                            RETRY_BACKOFF_MS[attempt],
                        ));
                    }
                    Err(error) => return Err(error.context("split block execution exhausted")),
                }
            }
        }
        self.split_recovery
            .store(remaining.saturating_sub(1), Ordering::Relaxed);
        b.ready = true;
        Ok(start.elapsed().as_secs_f64() * 1000.0)
    }
}
