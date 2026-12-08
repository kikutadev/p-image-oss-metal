//! Request-local middle-block approximation and bounded reuse policy.
use super::*;

// Request-local cache. No reuse across prompts, requests or seeds.
pub(super) struct MiddleCache {
    pub(super) snapshots: Option<[Buffer; 2]>,
    pub(super) reuse_step: usize, // zero-based
    pub(super) head_blocks: usize,
    pub(super) tail_start: usize,
    pub(super) head_relative_l2: Option<f64>,
    pub(super) max_head_relative_l2: Option<f64>,
    pub(super) reused: bool,
}
pub(super) fn head_distance(reference: &[u16], current: &[u16]) -> Result<f64> {
    ensure!(reference.len() == current.len(), "head shape changed");
    let (mut norm, mut err) = (0f64, 0f64);
    for (&a, &b) in reference.iter().zip(current).step_by(97) {
        let a = from_bf16(a) as f64;
        let b = from_bf16(b) as f64;
        norm += a * a;
        err += (a - b) * (a - b);
    }
    ensure!(
        norm.is_finite() && err.is_finite() && norm > 0.,
        "invalid cached head"
    );
    Ok((err / norm).sqrt())
}

impl MiddleCache {
    pub(super) fn from_env(
        gpu: &Runtime,
        format: Format,
        sigma_count: usize,
        resident_blocks: usize,
        has_cpu_spare: bool,
        tokens: u32,
    ) -> Result<Option<Self>> {
        Ok(match std::env::var("P_IMAGE_RESIDUAL_REUSE_STEP") {
            Err(std::env::VarError::NotPresent) => None,
            Ok(v) => {
                let step = v.parse::<usize>()?;
                ensure!(
                    (2..sigma_count - 1).contains(&step),
                    "reuse requires an interior 1-based step"
                );
                let experimental_q4 =
                    cfg!(test) && format == (Format::AffineQ4 { group: 64 }) && gpu.q4_direct == 5;
                ensure!(
                    (format == Format::PublisherBf16 || experimental_q4)
                        && resident_blocks == 0
                        && has_cpu_spare,
                    "residual reuse requires streamed BF16 and no resident cache (Q4 research is test-only)"
                );
                let max_head_relative_l2 = match std::env::var("P_IMAGE_RESIDUAL_REUSE_MAX_REL_L2")
                {
                    Ok(v) => {
                        let value = v.parse::<f64>()?;
                        ensure!(
                            value.is_finite() && value >= 0.,
                            "invalid residual reuse threshold"
                        );
                        Some(value)
                    }
                    Err(std::env::VarError::NotPresent) => None,
                    Err(e) => return Err(e.into()),
                };
                ensure!(
                    !experimental_q4 || max_head_relative_l2.is_some(),
                    "Q4 research requires a finite head threshold"
                );
                let (head_blocks, tail_start) = if experimental_q4 { (10, 40) } else { (4, 46) };
                Some(Self {
                    snapshots: Some([
                        gpu.buffer(tokens as usize * H * 2)?,
                        gpu.buffer(tokens as usize * H * 2)?,
                    ]),
                    reuse_step: step - 1,
                    head_blocks,
                    tail_start,
                    head_relative_l2: None,
                    max_head_relative_l2,
                    reused: false,
                })
            }
            Err(e) => return Err(e.into()),
        })
    }
}

impl Runtime {
    // Only the selected source and target steps use this scheduler.
    // Each prefetch advances both the activation and weight ownership.
    // During reuse, advance directly from the head to the tail boundary.
    pub(super) fn run_residual_step(
        &self,
        cp: &Checkpoint,
        b: &mut block::CoreBlock,
        spare: &mut block::SpareCoreWeights,
        temb: &[f32; 16],
        cache: &mut MiddleCache,
        reuse: bool,
    ) -> Result<bool> {
        let n = u32::try_from(b.x.length() / 2)?;
        let [head, tail] = cache
            .snapshots
            .as_ref()
            .context("missing residual snapshots")?;
        let guarded = reuse && cache.max_head_relative_l2.is_some();
        let head_end = cache.head_blocks;
        let tail_start = cache.tail_start;
        for i in 0..head_end {
            if guarded && i + 1 == head_end {
                self.run_core_block(b)?;
                break;
            }
            let next = if reuse && i + 1 == head_end {
                tail_start
            } else {
                i + 1
            };
            self.run_cpu_prefetch_next(cp, b, spare, next, || modulation(cp, next, temb))?;
        }
        let mut use_cache = reuse;
        if reuse {
            let current = if guarded { &b.output } else { &b.x };
            let distance = head_distance(read_words(head), read_words(current))?;
            cache.head_relative_l2 = Some(distance);
            if let Some(max) = cache.max_head_relative_l2 {
                use_cache = distance <= max;
                let next = if use_cache { tail_start } else { head_end };
                let tables = modulation(cp, next, temb)?;
                self.advance_core_block(
                    cp,
                    next,
                    b,
                    std::array::from_fn(|i| tables[i].as_slice()),
                )?;
            }
        }
        let sh = Shape { m: n, n: 0, k: 0 };
        if use_cache {
            self.dispatch(
                &self.denoiser.apply_delta,
                &[&b.x, head, tail],
                sh,
                groups(n.div_ceil(128)),
                128,
            )?;
        } else {
            // GPU work completed by prefetch; destination is exclusive.
            if !reuse {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        b.x.contents().cast::<u8>(),
                        head.contents().cast::<u8>(),
                        b.x.length() as usize,
                    );
                }
            }
            for i in head_end..tail_start {
                self.run_cpu_prefetch_next(cp, b, spare, i + 1, || modulation(cp, i + 1, temb))?;
            }
            if !reuse {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        b.x.contents().cast::<u8>(),
                        tail.contents().cast::<u8>(),
                        b.x.length() as usize,
                    );
                }
            }
        }
        for i in tail_start..49 {
            self.run_cpu_prefetch_next(cp, b, spare, i + 1, || modulation(cp, i + 1, temb))?;
        }
        self.run_core_block(b)?;
        Ok(use_cache)
    }
}
