//! Core block allocation, streamed weights and cache ownership.
use super::*;

// The recommended working set is a performance budget, not a guarantee
// of free system memory. Leave room for small command/driver allocations.
fn resident_cache_bytes(
    allocated: u64,
    block_bytes: u64,
    additional: usize,
    limit: u64,
) -> Result<u64> {
    let requested = block_bytes
        .checked_mul(additional as u64)
        .and_then(|bytes| allocated.checked_add(bytes))
        .context("resident weight allocation overflow")?;
    ensure!(
        limit > 0 && requested <= limit.saturating_sub(512 * 1024 * 1024),
        "resident weight cache would exceed recommended Metal working set; reduce --resident-blocks (projected {:.2} GiB, recommended {:.2} GiB)",
        requested as f64 / 1073741824.,
        limit as f64 / 1073741824.
    );
    Ok(requested)
}

#[cfg(test)]
#[test]
fn resident_budget_accounts_for_existing_allocations() {
    const G: u64 = 1 << 30;
    assert_eq!(resident_cache_bytes(2 * G, G, 19, 22 * G).unwrap(), 21 * G);
    assert!(resident_cache_bytes(2 * G, G, 20, 22 * G).is_err());
    assert!(resident_cache_bytes(2 * G, G, 1, 0).is_err());
    assert!(resident_cache_bytes(u64::MAX, G, 1, u64::MAX).is_err());
}

impl Runtime {
    pub(super) fn allocate_half_scales(&self) -> Result<[Buffer; 4]> {
        PROJECTIONS
            .iter()
            .map(|&(_, n, _)| self.buffer(n.div_ceil(64) as usize * 4))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid half scales"))
    }

    pub(super) fn pack_core_half(&self, weights: &[Buffer; 4], scales: &[Buffer; 4]) -> Result<()> {
        #[cfg(not(target_arch = "aarch64"))]
        anyhow::bail!("CPU half packing requires Apple Silicon");
        #[cfg(target_arch = "aarch64")]
        for ((&(_, n, k), w), s) in PROJECTIONS.iter().zip(weights).zip(scales) {
            // Only called for a fresh or exclusively writable weight set.
            let data = unsafe {
                std::slice::from_raw_parts_mut(w.contents().cast::<u16>(), n as usize * k as usize)
            };
            let factors = unsafe {
                std::slice::from_raw_parts_mut(s.contents().cast::<f32>(), n.div_ceil(64) as usize)
            };
            for (group, factor) in data.chunks_mut(64 * k as usize).zip(factors) {
                *factor = pack_half_cpu_group(group)?;
            }
        }
        Ok(())
    }
    pub fn core_block(
        &self,
        cp: &Checkpoint,
        block: usize,
        input: BlockInput<'_>,
    ) -> Result<CoreBlock> {
        self.core_block_prefix(cp, &format!("blocks.{block}"), input, false, false)
    }
    pub(in crate::native_metal) fn core_block_render(
        &self,
        cp: &Checkpoint,
        input: BlockInput<'_>,
    ) -> Result<CoreBlock> {
        #[cfg(feature = "native-gemm-tuning")]
        let compact = self.fusion & 12 != 0
            && input.tokens >= 2048
            && (self.half_variant.is_none()
                || (self.half_variant == Some(9) && cp.format == Format::PublisherBf16));
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compact = match std::env::var("P_IMAGE_REUSE_ACTIVATIONS") {
            Ok(v) if v == "0" => false,
            Ok(v) if v == "1" => true,
            Ok(_) => anyhow::bail!("P_IMAGE_REUSE_ACTIVATIONS must be 0 or 1"),
            Err(std::env::VarError::NotPresent) => {
                self.device_name() == "Apple M1 Max" && input.tokens >= 2048
            }
            Err(e) => return Err(e.into()),
        };
        #[cfg(not(feature = "native-gemm-tuning"))]
        ensure!(
            self.half_qk != 2
                || (compact
                    && (cp.format == Format::PublisherBf16
                        || (cfg!(test)
                            && cp.format == (Format::AffineQ4 { group: 64 })
                            && self.q4_direct == 4))
                    && input.tokens >= 2048
                    && self.device_name() == "Apple M1 Max"
                    && self
                        .core
                        .attention_checked
                        .max_total_threads_per_threadgroup()
                        >= 256
                    && self
                        .core
                        .attention_register8
                        .max_total_threads_per_threadgroup()
                        >= 256),
            "checked half QK requires M1 Max, BF16, >=2048 tokens and activation reuse"
        );
        #[cfg(feature = "native-gemm-tuning")]
        let gate_compact = compact && self.fusion & 4 != 0;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let gate_compact = compact
            && self.device_name() == "Apple M1 Max"
            && input.tokens >= 2048
            && cp.format == (Format::AffineQ4 { group: 64 })
            && self.q4_cpu
            && self.half_variant == Some(9)
            && self.q4_direct == 5
            && self
                .core
                .fragment_gate
                .as_ref()
                .is_some_and(|p| p.max_total_threads_per_threadgroup() >= 128);
        self.core_block_prefix(cp, "blocks.0", input, compact, gate_compact)
    }
    pub(super) fn core_block_prefix(
        &self,
        cp: &Checkpoint,
        prefix: &str,
        input: BlockInput<'_>,
        compact: bool,
        gate_compact: bool,
    ) -> Result<CoreBlock> {
        let m = input.tokens;
        ensure!((1..=16640).contains(&m), "unsupported token count");
        let len = |n: u32| m as usize * n as usize;
        ensure!(
            input.x.len() == len(H)
                && input.rows.len() == m as usize
                && input.cos.len() == len(96)
                && input.sin.len() == len(96),
            "invalid core input"
        );
        let table_len = input.modulation[0].len();
        ensure!(
            table_len > 0
                && table_len <= u32::MAX as usize
                && table_len.is_multiple_of(H as usize)
                && input.modulation.iter().all(|x| x.len() == table_len)
                && input
                    .rows
                    .iter()
                    .all(|&r| (r as usize) < table_len / H as usize),
            "invalid AdaLN tables"
        );
        let upload = |x: &[u16]| self.upload(words_as_bytes(x));
        // One fixed expanded block and one largest-projection staging set.
        // Refill only after the previous command buffer has completed.
        let norms = [
            self.buffer(H as usize * 2)?,
            self.buffer(H as usize * 2)?,
            self.buffer(D as usize * 2)?,
            self.buffer(D as usize * 2)?,
        ];
        let weights = [
            self.buffer((3 * A * H) as usize * 2)?,
            self.buffer((H * A) as usize * 2)?,
            self.buffer((2 * F * H) as usize * 2)?,
            self.buffer((H * F) as usize * 2)?,
        ];
        let cpu_q4 = self.q4_cpu && m >= 2048 && cp.format == (Format::AffineQ4 { group: 64 });
        let packed_staging =
            if cp.format == (Format::AffineQ4 { group: 64 }) && !cpu_q4 && !cp.has_loras() {
                Some([
                    self.buffer((2 * F * H / 2) as usize)?,
                    self.buffer((2 * F * H / 64 * 2) as usize)?,
                    self.buffer((2 * F * H / 64 * 2) as usize)?,
                ])
            } else {
                None
            };
        let weight_scales = if self.half_variant == Some(9)
            && m >= 2048
            && (cp.format == Format::PublisherBf16 || cpu_q4)
        {
            Some(self.allocate_half_scales()?)
        } else {
            None
        };
        self.refill_core_weights(
            cp,
            prefix,
            &norms,
            &weights,
            packed_staging.as_ref(),
            weight_scales.as_ref(),
        )?;
        let modulation = input
            .modulation
            .iter()
            .map(|t| upload(t))
            .collect::<Result<Vec<_>>>()?;
        let alloc = |n| self.buffer(len(n) * 2);
        let row_bytes: Vec<u8> = input.rows.iter().flat_map(|r| r.to_le_bytes()).collect();
        // Lifetimes do not overlap: QKV is dead before FC1; attention
        // context is dead before SwiGLU. Keep observable stage traces separate.
        // Q/K/V are consumed by attention before the projected attention
        // output or residual is written. H1 is dead before QKV conversion.
        // Thus V can hold H1/H2, K the two output projections, Q the
        // residual. The unobservable gate trace is optional, independently
        // of this reuse. Separate encoders preserve all GPU dependencies.
        let gate_value = alloc(if gate_compact { 3 * A } else { 2 * F })?;
        let hidden = if gate_compact {
            gate_value.clone()
        } else {
            alloc(F)?
        };
        let q = alloc(A)?;
        let k = alloc(A)?;
        let v = alloc(A)?;
        let h1 = if compact { v.clone() } else { alloc(H)? };
        let h2 = if compact { v.clone() } else { alloc(H)? };
        let attention = if compact { k.clone() } else { alloc(H)? };
        let mlp = if compact { k.clone() } else { alloc(H)? };
        let residual = if compact { q.clone() } else { alloc(H)? };
        Ok(CoreBlock {
            tokens: m,
            table_len,
            format: cp.format,
            x: upload(input.x)?,
            rows: self.upload(&row_bytes)?,
            cos: upload(input.cos)?,
            sin: upload(input.sin)?,
            modulation: modulation
                .try_into()
                .map_err(|_| anyhow::anyhow!("modulation count"))?,
            norms,
            weights,
            packed_staging,
            cached_weights: false,
            compact,
            gate_compact,

            qk_flags: if compact && self.half_qk >= 2 {
                Some(self.buffer(HEADS as usize * 4)?)
            } else {
                None
            },
            #[cfg(feature = "native-gemm-tuning")]
            qk_tiles: if compact && self.half_qk == 3 {
                Some(self.buffer(((m * 32).div_ceil(4096) * HEADS * 4) as usize)?)
            } else {
                None
            },
            h1,
            qkv: gate_value.clone(),
            q,
            k,
            v,
            attn: hidden.clone(),
            attention,
            residual,
            h2,
            gate_value,
            hidden,
            mlp,
            output: alloc(H)?,
            ready: false,

            half_workspace: None,
            #[cfg(feature = "native-gemm-tuning")]
            packed_workspace: None,

            weight_scales,
        })
    }
    pub(super) fn refill_core_weights(
        &self,
        cp: &Checkpoint,
        prefix: &str,
        norms: &[Buffer; 4],
        weights: &[Buffer; 4],
        staging: Option<&[Buffer; 3]>,
        half_scales: Option<&[Buffer; 4]>,
    ) -> Result<()> {
        ensure!(
            matches!(
                cp.format,
                Format::AffineQ4 { group: 64 } | Format::PublisherBf16
            ),
            "expected G64 Q4 or original BF16"
        );
        for ((name, n), dest) in NORMS.into_iter().zip(norms) {
            let t = cp.view(&format!("{prefix}.{name}"))?;
            ensure!(
                t.dtype() == ST::BF16 && t.shape() == [n as usize],
                "unexpected norm {name}"
            );
            refill(dest, t.data())?;
        }
        #[cfg(target_arch = "aarch64")]
        if cp.has_loras() {
            // Fold only the currently streamed projection. No requantization,
            // base mutation, full merged checkpoint, or extra GPU allocation.
            for (index, ((name, n, k), dest)) in PROJECTIONS.into_iter().zip(weights).enumerate() {
                let key = format!("{prefix}.{name}");
                cp.verify_linear(&key)?;
                let (n, k) = (n as usize, k as usize);
                ensure!(
                    dest.length() == (n * k * 2) as u64,
                    "invalid fold destination size"
                );
                let mut fold = crate::lora::Fold::prepare(cp, &key, n, k)?;
                let out =
                    unsafe { std::slice::from_raw_parts_mut(dest.contents().cast::<u16>(), n * k) };
                let mut scales = half_scales.map(|s| unsafe {
                    std::slice::from_raw_parts_mut(
                        s[index].contents().cast::<f32>(),
                        n.div_ceil(64),
                    )
                });
                let mut scratch = if scales.is_some()
                    && cp.format == (Format::AffineQ4 { group: 64 })
                    && matches!(self.q4_direct, 4 | 5)
                {
                    vec![0u16; 64 * k]
                } else {
                    vec![]
                };
                let mut packed = vec![0u8; 64 * k / 2];
                let mut a = vec![0u8; 64 * k / 32];
                let mut b = vec![0u8; 64 * k / 32];
                let keys = [
                    format!("{key}.weight"),
                    format!("{key}.scales"),
                    format!("{key}.biases"),
                ];
                for (i, stripe) in out.chunks_mut(64 * k).enumerate() {
                    let off = i * 64 * k;
                    let len = stripe.len();
                    if cp.format == Format::PublisherBf16 {
                        let bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                stripe.as_mut_ptr().cast::<u8>(),
                                len * 2,
                            )
                        };
                        cp.read_range_into(&keys[0], off * 2, bytes)?;
                    } else {
                        cp.read_range_into(&keys[0], off / 2, &mut packed[..len / 2])?;
                        cp.read_range_into(&keys[1], off / 32, &mut a[..len / 32])?;
                        cp.read_range_into(&keys[2], off / 32, &mut b[..len / 32])?;
                        expand_q4_cpu(&packed[..len / 2], &a[..len / 32], &b[..len / 32], stripe)?;
                    }
                    fold.apply(i * 64, stripe)?;
                    if let Some(factors) = scales.as_deref_mut() {
                        factors[i] = if !scratch.is_empty() {
                            let factor = pack_half_cpu_group_tiled(stripe, &mut scratch, k)?;
                            if self.q4_direct == 5 {
                                super::packing::fragment_weight_cpu(stripe, &mut scratch)?;
                                stripe.copy_from_slice(&scratch);
                            }
                            factor
                        } else {
                            pack_half_cpu_group(stripe)?
                        };
                    }
                }
            }
            return Ok(());
        }
        #[cfg(target_arch = "aarch64")]
        if cp.format == (Format::AffineQ4 { group: 64 }) && staging.is_none() {
            // Disjoint buffers, no GPU commands use these destination
            // weights until the scoped workers have all joined.
            return std::thread::scope(|scope| -> Result<()> {
                let mut jobs = Vec::new();
                for (index, ((name, n, k), dest)) in
                    PROJECTIONS.into_iter().zip(weights).enumerate()
                {
                    jobs.push(scope.spawn(move || -> Result<()> {
                        let key = format!("{prefix}.{name}");
                        cp.verify_linear(&key)?;
                        let w = cp.view(&format!("{key}.weight"))?;
                        let a = cp.view(&format!("{key}.scales"))?;
                        let b = cp.view(&format!("{key}.biases"))?;
                        ensure!(
                            w.shape() == [n as usize, k as usize / 8]
                                && dest.length() == u64::from(n) * u64::from(k) * 2,
                            "invalid Q4 CPU weights"
                        );
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                dest.contents().cast::<u16>(),
                                n as usize * k as usize,
                            )
                        };
                        #[cfg(feature = "native-gemm-tuning")]
                        if self.q4_direct == 2 {
                            // Store packed payload at the start of the
                            // exclusively owned dense destination, then
                            // expand backwards. A stripe's compressed
                            // bytes are copied out before overwriting it.
                            // Unread packed prefix is always below the
                            // output stripe start (except stripe zero,
                            // which is already copied). Scale/bias are
                            // separate small buffers.
                            let count = out.len();
                            let mut a = vec![0u8; count / 32];
                            let mut b = vec![0u8; count / 32];
                            cp.read_into(&format!("{key}.scales"), &mut a)?;
                            cp.read_into(&format!("{key}.biases"), &mut b)?;
                            let packed = unsafe {
                                std::slice::from_raw_parts_mut(
                                    out.as_mut_ptr().cast::<u8>(),
                                    count / 2,
                                )
                            };
                            cp.read_into(&format!("{key}.weight"), packed)?;
                            let stripe_size = 64 * k as usize;
                            let mut scratch = vec![0u8; stripe_size / 2];
                            let mut factors = half_scales.map(|s| unsafe {
                                std::slice::from_raw_parts_mut(
                                    s[index].contents().cast::<f32>(),
                                    n.div_ceil(64) as usize,
                                )
                            });
                            for i in (0..count.div_ceil(stripe_size)).rev() {
                                let off = i * stripe_size;
                                let len = (count - off).min(stripe_size);
                                let p = &mut scratch[..len / 2];
                                {
                                    let bytes = unsafe {
                                        std::slice::from_raw_parts(
                                            out.as_ptr().cast::<u8>(),
                                            count / 2,
                                        )
                                    };
                                    p.copy_from_slice(&bytes[off / 2..(off + len) / 2]);
                                }
                                let stripe = &mut out[off..off + len];
                                expand_q4_cpu(
                                    p,
                                    &a[off / 32..(off + len) / 32],
                                    &b[off / 32..(off + len) / 32],
                                    stripe,
                                )?;
                                if let Some(factors) = factors.as_deref_mut() {
                                    factors[i] = pack_half_cpu_group(stripe)?;
                                }
                            }
                            return Ok(());
                        }
                        if matches!(self.q4_direct, 1 | 3 | 4 | 5) {
                            // Four workers each own a bounded staging chunk.
                            // Read 512 rows at a time, then convert each
                            // 64-row scale group while it is cache-local.
                            let chunk = 512 * k as usize;
                            let mut packed = vec![0u8; chunk / 2];
                            let mut a = vec![0u8; chunk / 32];
                            let mut b = vec![0u8; chunk / 32];
                            let keys = [
                                format!("{key}.weight"),
                                format!("{key}.scales"),
                                format!("{key}.biases"),
                            ];
                            let mut factors = half_scales.map(|s| unsafe {
                                std::slice::from_raw_parts_mut(
                                    s[index].contents().cast::<f32>(),
                                    n.div_ceil(64) as usize,
                                )
                            });
                            for (i, rows) in out.chunks_mut(chunk).enumerate() {
                                let off = i * chunk;
                                let len = rows.len();
                                let p = &mut packed[..len / 2];
                                let a = &mut a[..len / 32];
                                let b = &mut b[..len / 32];
                                cp.read_range_into(&keys[0], off / 2, p)?;
                                cp.read_range_into(&keys[1], off / 32, a)?;
                                cp.read_range_into(&keys[2], off / 32, b)?;
                                for (j, stripe) in rows.chunks_mut(64 * k as usize).enumerate() {
                                    let off = j * 64 * k as usize;
                                    let len = stripe.len();
                                    let (p, a, b) = (
                                        &p[off / 2..(off + len) / 2],
                                        &a[off / 32..(off + len) / 32],
                                        &b[off / 32..(off + len) / 32],
                                    );
                                    if matches!(self.q4_direct, 3..=5)
                                        && let Some(factors) = factors.as_deref_mut()
                                    {
                                        factors[i * 8 + j] = if self.q4_direct == 5 {
                                            expand_q4_fragment_tile_cpu(
                                                p, a, b, stripe, k as usize,
                                            )?
                                        } else if self.q4_direct == 4 {
                                            expand_q4_half_cpu::<true>(p, a, b, stripe, k as usize)?
                                        } else {
                                            expand_q4_half_cpu::<false>(
                                                p, a, b, stripe, k as usize,
                                            )?
                                        };
                                    } else {
                                        expand_q4_cpu(p, a, b, stripe)?;
                                        if let Some(factors) = factors.as_deref_mut() {
                                            factors[i * 8 + j] = pack_half_cpu_group(stripe)?;
                                        }
                                    }
                                }
                            }
                            return Ok(());
                        }
                        if let Some(scales) = half_scales {
                            let factors = unsafe {
                                std::slice::from_raw_parts_mut(
                                    scales[index].contents().cast::<f32>(),
                                    n.div_ceil(64) as usize,
                                )
                            };
                            // Convert a 64-row stripe while its BF16 words are
                            // still in CPU cache. No whole-matrix second pass.
                            for (i, (stripe, factor)) in
                                out.chunks_mut(64 * k as usize).zip(factors).enumerate()
                            {
                                let off = i * 64 * k as usize;
                                let len = stripe.len();
                                expand_q4_cpu(
                                    &w.data()[off / 2..(off + len) / 2],
                                    &a.data()[off / 32..(off + len) / 32],
                                    &b.data()[off / 32..(off + len) / 32],
                                    stripe,
                                )?;
                                *factor = pack_half_cpu_group(stripe)?;
                            }
                            Ok(())
                        } else {
                            expand_q4_cpu(w.data(), a.data(), b.data(), out)
                        }
                    }));
                }
                for job in jobs {
                    job.join()
                        .map_err(|_| anyhow::anyhow!("CPU Q4 expansion panicked"))??;
                }
                Ok(())
            });
        }
        for ((name, n, k), dest) in PROJECTIONS.into_iter().zip(weights) {
            let key = format!("{prefix}.{name}");
            cp.verify_linear(&key)?;
            let w = cp.view(&format!("{key}.weight"))?;
            if cp.format == Format::PublisherBf16 {
                ensure!(
                    w.shape() == [n as usize, k as usize]
                        && dest.length() == u64::from(n) * u64::from(k) * 2,
                    "unexpected BF16 projection {key}"
                );
                // Same BF16 GEMM as expanded Q4, without quantization or staging.
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(dest.contents().cast::<u8>(), w.data().len())
                };
                cp.read_into(&format!("{key}.weight"), bytes)?;
                continue;
            }
            let staging = staging.context("missing Q4 staging")?;
            let a = cp.view(&format!("{key}.scales"))?;
            let b = cp.view(&format!("{key}.biases"))?;
            ensure!(
                w.shape() == [n as usize, k as usize / 8]
                    && dest.length() == u64::from(n) * u64::from(k) * 2,
                "unexpected projection {key}"
            );
            for ((buf, suffix), len) in staging.iter().zip(["weight", "scales", "biases"]).zip([
                w.data().len(),
                a.data().len(),
                b.data().len(),
            ]) {
                ensure!(len as u64 <= buf.length(), "staging buffer too small");
                // Exclusively owned shared storage, previous GPU use complete.
                let dest =
                    unsafe { std::slice::from_raw_parts_mut(buf.contents().cast::<u8>(), len) };
                cp.read_into(&format!("{key}.{suffix}"), dest)?;
            }
            self.dispatch(
                &self.expand,
                &[&staging[0], &staging[1], &staging[2], dest],
                Shape { m: 0, n, k },
                linear_groups(n * (k / 8)),
                128,
            )?;
        }
        if let Some(s) = half_scales {
            self.pack_core_half(weights, s)?;
        }
        Ok(())
    }

    fn allocate_core_weights(&self, b: &CoreBlock) -> Result<SpareCoreWeights> {
        let allocate = |buffers: &[Buffer; 4]| -> Result<[Buffer; 4]> {
            buffers
                .iter()
                .map(|b| self.buffer(b.length() as usize))
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid weight count"))
        };
        Ok(SpareCoreWeights {
            norms: allocate(&b.norms)?,
            weights: allocate(&b.weights)?,

            weight_scales: b
                .weight_scales
                .as_ref()
                .map(|_| self.allocate_half_scales())
                .transpose()?,
        })
    }

    pub(in crate::native_metal) fn spare_cpu_weights(
        &self,
        b: &CoreBlock,
    ) -> Result<SpareCoreWeights> {
        ensure!(
            b.format == Format::PublisherBf16 || b.packed_staging.is_none(),
            "prefetch requires CPU-readable weights"
        );
        self.allocate_core_weights(b)
    }

    // Reserve lazily allocated projection scratch before estimating cache
    // capacity. Otherwise a large cache could fit at setup but leave no
    // room for the first actual layer.
    pub(in crate::native_metal) fn reserve_cached_workspace(
        &self,
        b: &mut CoreBlock,
    ) -> Result<()> {
        if self.half_variant.is_some() && b.tokens >= 2048 && b.half_workspace.is_none() {
            b.half_workspace = Some(self.half_workspace(b)?);
        }
        Ok(())
    }

    /// Cache immutable expanded weights for a bounded prefix of the DiT.
    /// No cache buffer is used as a mutable streaming destination.
    pub(in crate::native_metal) fn cache_core_weights(
        &self,
        cp: &Checkpoint,
        b: &CoreBlock,
        count: usize,
        layers: usize,
    ) -> Result<Vec<SpareCoreWeights>> {
        ensure!(
            count <= layers && layers <= cp.block_count() && layers > 0,
            "resident block count exceeds evaluated layer count"
        );
        if count == 0 {
            return Ok(Vec::new());
        }
        let full = count == layers;
        let additional = count - usize::from(full);
        let bytes_per_block = b
            .norms
            .iter()
            .chain(&b.weights)
            .chain(b.weight_scales.iter().flatten())
            .map(|buffer| buffer.length().div_ceil(16384) * 16384)
            .sum::<u64>();
        let allocated = self.device.current_allocated_size();
        let limit = self.device.recommended_working_set_size();
        let requested = resident_cache_bytes(allocated, bytes_per_block, additional, limit)?;
        eprintln!(
            "resident weights: {count} blocks; projected Metal allocation {:.2} GiB / {:.2} GiB recommended",
            requested as f64 / 1073741824.,
            limit as f64 / 1073741824.
        );
        let mut cache = Vec::with_capacity(count);
        if full {
            cache.push(self.retain_streaming_weights(b));
        }
        for i in cache.len()..count {
            let entry = self.allocate_core_weights(b)?;
            self.refill_core_weights(
                cp,
                &format!("blocks.{i}"),
                &entry.norms,
                &entry.weights,
                b.packed_staging.as_ref(),
                entry.weight_scales.as_ref(),
            )?;
            cache.push(entry);
        }
        Ok(cache)
    }

    pub(in crate::native_metal) fn select_cached_core(
        &self,
        b: &mut CoreBlock,
        entry: &SpareCoreWeights,
        modulation: [&[u16]; 6],
    ) -> Result<()> {
        ensure!(
            b.ready && modulation.iter().all(|m| m.len() == b.table_len),
            "invalid cached transition"
        );
        // Read-only handles; restore exclusively owned streaming buffers
        // before any subsequent refill.
        b.norms = entry.norms.clone();
        b.weights = entry.weights.clone();
        b.weight_scales = entry.weight_scales.clone();
        b.cached_weights = true;
        for (dest, src) in b.modulation.iter().zip(modulation) {
            refill(dest, words_as_bytes(src))?;
        }
        std::mem::swap(&mut b.x, &mut b.output);
        b.ready = false;
        Ok(())
    }

    pub(in crate::native_metal) fn retain_streaming_weights(
        &self,
        b: &CoreBlock,
    ) -> SpareCoreWeights {
        assert!(
            !b.cached_weights,
            "cannot retain cached weights as writable streaming storage"
        );
        SpareCoreWeights {
            norms: b.norms.clone(),
            weights: b.weights.clone(),

            weight_scales: b.weight_scales.clone(),
        }
    }

    pub(in crate::native_metal) fn restore_streaming_weights(
        &self,
        b: &mut CoreBlock,
        entry: &SpareCoreWeights,
    ) {
        b.norms = entry.norms.clone();
        b.weights = entry.weights.clone();
        b.weight_scales = entry.weight_scales.clone();
        b.cached_weights = false;
    }

    /// Run one block while a CPU worker fills a separate set of prepared weights
    /// and computes the next modulation. Join before reassigning any buffer.
    pub(in crate::native_metal) fn run_cpu_prefetch_next(
        &self,
        cp: &Checkpoint,
        b: &mut CoreBlock,
        spare: &mut SpareCoreWeights,
        next: usize,
        modulation: impl FnOnce() -> Result<[Vec<u16>; 6]> + Send,
    ) -> Result<()> {
        ensure!(
            (b.format == Format::PublisherBf16 || b.packed_staging.is_none())
                && cp.format == b.format
                && !b.ready
                && !b.cached_weights,
            "invalid CPU weight prefetch state"
        );
        let (norms, weights) = (&spare.norms, &spare.weights);

        let scales = &spare.weight_scales;
        let tables = std::thread::scope(|scope| -> Result<_> {
            let loader = scope.spawn(move || {
                objc::rc::autoreleasepool(|| {
                    self.refill_core_weights(
                        cp,
                        &format!("blocks.{next}"),
                        norms,
                        weights,
                        None,
                        scales.as_ref(),
                    )?;
                    modulation()
                })
            });
            let result = self.run_core_block(b);
            // Always join, including on a GPU error; the borrowed buffers
            // cannot be released or reused while the worker writes to them.
            let tables = loader
                .join()
                .map_err(|_| anyhow::anyhow!("CPU weight loader panicked"))?;
            result?;
            tables
        })?;
        ensure!(
            tables.iter().all(|m| m.len() == b.table_len),
            "invalid prefetched modulation tables"
        );
        std::mem::swap(&mut b.norms, &mut spare.norms);
        std::mem::swap(&mut b.weights, &mut spare.weights);

        std::mem::swap(&mut b.weight_scales, &mut spare.weight_scales);
        for (dest, src) in b.modulation.iter().zip(&tables) {
            refill(dest, words_as_bytes(src))?;
        }
        std::mem::swap(&mut b.x, &mut b.output);
        b.ready = false;
        Ok(())
    }

    pub(in crate::native_metal) fn packed_core_weights(
        &self,
        b: &CoreBlock,
    ) -> Result<PackedCoreWeights> {
        ensure!(
            b.format == (Format::AffineQ4 { group: 64 }),
            "packed prefetch requires G64"
        );
        let norms = b
            .norms
            .iter()
            .map(|x| self.buffer(x.length() as usize))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("norm count"))?;
        // Serial refill and next-layer prefetch never use staging concurrently:
        // refill finishes before the loader starts, and the loader is joined
        // before expansion. FC1 is exactly the size of the existing staging.
        let staging = b
            .packed_staging
            .as_ref()
            .context("GPU Q4 staging required")?;
        let projections = PROJECTIONS
            .iter()
            .map(|&(_, n, k)| {
                let count = n as usize * k as usize;
                let sizes = [count / 2, count / 32, count / 32];
                if staging
                    .iter()
                    .zip(sizes)
                    .all(|(buf, len)| buf.length() == len as u64)
                {
                    return Ok(staging.clone());
                }
                Ok([
                    self.buffer(sizes[0])?,
                    self.buffer(sizes[1])?,
                    self.buffer(sizes[2])?,
                ])
            })
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("projection count"))?;
        Ok(PackedCoreWeights { norms, projections })
    }

    pub(in crate::native_metal) fn run_q4_prefetch_next(
        &self,
        cp: &Checkpoint,
        b: &mut CoreBlock,
        packed: &mut PackedCoreWeights,
        next: usize,
        modulation: impl FnOnce() -> Result<[Vec<u16>; 6]> + Send,
    ) -> Result<()> {
        ensure!(
            b.format == (Format::AffineQ4 { group: 64 })
                && cp.format == b.format
                && !b.ready
                && !b.cached_weights,
            "invalid packed prefetch state"
        );
        let packed_ref = &*packed;
        let tables = std::thread::scope(|scope| -> Result<_> {
            let loader = scope.spawn(move || -> Result<_> {
                let prefix = format!("blocks.{next}");
                for ((name, n), dest) in NORMS.into_iter().zip(&packed_ref.norms) {
                    let key = format!("{prefix}.{name}");
                    let t = cp.view(&key)?;
                    ensure!(
                        t.dtype() == ST::BF16 && t.shape() == [n as usize],
                        "unexpected norm {key}"
                    );
                    refill(dest, t.data())?;
                }
                for ((name, n, k), buffers) in PROJECTIONS.into_iter().zip(&packed_ref.projections)
                {
                    let key = format!("{prefix}.{name}");
                    cp.verify_linear(&key)?;
                    ensure!(
                        cp.view(&format!("{key}.weight"))?.shape() == [n as usize, k as usize / 8],
                        "unexpected projection {key}"
                    );
                    for (buf, suffix) in buffers.iter().zip(["weight", "scales", "biases"]) {
                        // Current compute binds only dense weights. Shared FC1 staging
                        // is exclusively writable until this loader joins.
                        let dest = unsafe {
                            std::slice::from_raw_parts_mut(
                                buf.contents().cast::<u8>(),
                                buf.length() as usize,
                            )
                        };
                        cp.read_into(&format!("{key}.{suffix}"), dest)?;
                    }
                }
                modulation()
            });
            let result = self.run_core_block(b);
            let tables = loader
                .join()
                .map_err(|_| anyhow::anyhow!("Q4 loader panicked"))?;
            result?;
            tables
        })?;
        ensure!(
            tables.iter().all(|m| m.len() == b.table_len),
            "invalid modulation"
        );
        // The current block is finished. Expand into its existing dense buffers.
        // All four projections have independent staging; submit them together.
        self.submit(|cb| {
            for (((_, n, k), buffers), dest) in PROJECTIONS
                .into_iter()
                .zip(&packed.projections)
                .zip(&b.weights)
            {
                Self::encode(
                    cb,
                    &self.expand,
                    &[&buffers[0], &buffers[1], &buffers[2], dest],
                    Shape { m: b.tokens, n, k },
                    linear_groups(n * (k / 8)),
                    128,
                );
            }
        })?;
        std::mem::swap(&mut b.norms, &mut packed.norms);
        for (dest, src) in b.modulation.iter().zip(&tables) {
            refill(dest, words_as_bytes(src))?;
        }
        std::mem::swap(&mut b.x, &mut b.output);
        b.ready = false;
        Ok(())
    }

    /// Advance a completed block. GPU output becomes the next input by
    /// swapping buffer ownership; the activation scratch is reused.
    pub fn advance_core_block(
        &self,
        cp: &Checkpoint,
        block: usize,
        b: &mut CoreBlock,
        modulation: [&[u16]; 6],
    ) -> Result<()> {
        ensure!(
            b.ready && b.format == cp.format && !b.cached_weights,
            "previous block incomplete, cached weights selected, or checkpoint format changed"
        );
        ensure!(
            modulation.iter().all(|m| m.len() == b.table_len),
            "invalid next modulation tables"
        );
        self.refill_core_weights(
            cp,
            &format!("blocks.{block}"),
            &b.norms,
            &b.weights,
            b.packed_staging.as_ref(),
            b.weight_scales.as_ref(),
        )?;
        for (dest, src) in b.modulation.iter().zip(modulation) {
            refill(dest, words_as_bytes(src))?;
        }
        std::mem::swap(&mut b.x, &mut b.output);
        b.ready = false;
        Ok(())
    }
    // At a new Euler step, replace weights/tables but do not consume
    // the old core output. Patch projection overwrites the input buffer.
    pub(in crate::native_metal) fn restart_core_block(
        &self,
        cp: &Checkpoint,
        b: &mut CoreBlock,
        modulation: [&[u16]; 6],
    ) -> Result<()> {
        self.advance_core_block(cp, 0, b, modulation)?;
        Ok(())
    }
}
