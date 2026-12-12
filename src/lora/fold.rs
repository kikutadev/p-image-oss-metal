//! Bounded FP32 matrix products with one BF16 rounding per projection stripe.
use super::*;
pub(super) fn f16_to_f32(w: u16) -> f32 {
    let sign = (u32::from(w & 0x8000)) << 16;
    let exponent = (w >> 10) & 31;
    let mantissa = w & 1023;
    match exponent {
        0 => {
            let x = f32::from(mantissa) * 2f32.powi(-24);
            if sign != 0 { -x } else { x }
        }
        31 => f32::from_bits(sign | 0x7f800000 | (u32::from(mantissa) << 13)),
        _ => {
            f32::from_bits(sign | ((u32::from(exponent) + 112) << 23) | (u32::from(mantissa) << 13))
        }
    }
}

fn floats_into(dtype: Dtype, data: &[u8], out: &mut [f32]) -> Result<()> {
    ensure!(
        data.len() == out.len() * (dtype.bitsize() / 8),
        "invalid factor span"
    );
    match dtype {
        Dtype::BF16 => {
            for (dst, b) in out.iter_mut().zip(data.as_chunks::<2>().0) {
                *dst = crate::native_metal::from_bf16(u16::from_le_bytes(*b));
            }
        }
        Dtype::F16 => {
            for (dst, b) in out.iter_mut().zip(data.as_chunks::<2>().0) {
                *dst = f16_to_f32(u16::from_le_bytes(*b));
            }
        }
        Dtype::F32 => {
            for (dst, b) in out.iter_mut().zip(data.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*b);
            }
        }
        _ => anyhow::bail!("unsupported LoRA dtype"),
    }
    ensure!(out.iter().all(|x| x.is_finite()), "nonfinite LoRA factor");
    Ok(())
}

// Zero effective alpha still validates the input, but does not allocate
// FP32 expansion buffers or permute QKV rows.
pub(super) fn validate_finite(t: &safetensors::tensor::TensorView<'_>) -> Result<()> {
    let finite = match t.dtype() {
        Dtype::BF16 => t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .all(|b| u16::from_le_bytes(*b) & 0x7f80 != 0x7f80),
        Dtype::F16 => t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .all(|b| u16::from_le_bytes(*b) & 0x7c00 != 0x7c00),
        Dtype::F32 => t
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|b| f32::from_le_bytes(*b).is_finite()),
        _ => anyhow::bail!("unsupported LoRA dtype"),
    };
    ensure!(finite, "nonfinite LoRA factor");
    Ok(())
}

pub(super) fn floats(t: safetensors::tensor::TensorView<'_>) -> Result<Vec<f32>> {
    let mut values = vec![0.; t.shape().iter().product()];
    floats_into(t.dtype(), t.data(), &mut values)?;
    Ok(values)
}

/// Borrow the original up factor and convert only the rows consumed by
/// the current projection stripe. Q4 QKV row order is applied during the
/// conversion, so no full-size permuted FP32 factor is retained.
pub(super) enum Up<'a> {
    Mapped {
        view: safetensors::tensor::TensorView<'a>,
        qkv: bool,
    },
    #[cfg(test)]
    Dense(Vec<f32>),
}
impl Up<'_> {
    fn rows<'s>(
        &'s self,
        first: usize,
        n: usize,
        rank: usize,
        scratch: &'s mut Vec<f32>,
    ) -> Result<&'s [f32]> {
        match self {
            #[cfg(test)]
            Self::Dense(values) => Ok(&values[first * rank..(first + n) * rank]),
            Self::Mapped { view, qkv } => {
                ensure!(
                    view.shape()[1] == rank
                        && first <= view.shape()[0]
                        && n <= view.shape()[0] - first,
                    "invalid up stripe"
                );
                let row_bytes = rank * (view.dtype().bitsize() / 8);
                scratch.resize(n * rank, 0.);
                let mut offset = 0;
                while offset < n {
                    let row = first + offset;
                    // QKV original rows are contiguous within each 128-row head segment.
                    let span = if *qkv {
                        (128 - row % 128).min(n - offset)
                    } else {
                        n - offset
                    };
                    let original = if *qkv {
                        crate::quantize::original_qkv_row(row)
                    } else {
                        row
                    };
                    floats_into(
                        view.dtype(),
                        &view.data()[original * row_bytes..(original + span) * row_bytes],
                        &mut scratch[offset * rank..(offset + span) * rank],
                    )?;
                    offset += span;
                }
                Ok(scratch)
            }
        }
    }
}

// The scalar finiteness checks in the original loop prevented vectorization.
// Both conversions are exact bit operations, including ties-to-even rounding.
fn expand_base(words: &[u16], out: &mut Vec<f32>) {
    out.resize(words.len(), 0.);
    #[cfg(target_arch = "aarch64")]
    let start = unsafe {
        use std::arch::aarch64::*;
        let (chunks, tail) = words.as_chunks::<8>();
        for (i, chunk) in chunks.iter().enumerate() {
            let w = vld1q_u16(chunk.as_ptr());
            let dst = out.as_mut_ptr().add(i * 8);
            vst1q_f32(
                dst,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(w))),
            );
            vst1q_f32(
                dst.add(4),
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(w))),
            );
        }
        words.len() - tail.len()
    };
    #[cfg(not(target_arch = "aarch64"))]
    let start = 0;
    for (d, &w) in out[start..].iter_mut().zip(&words[start..]) {
        *d = crate::native_metal::from_bf16(w);
    }
}
fn round_base(out: &[f32], words: &mut [u16]) -> Result<()> {
    ensure!(out.len() == words.len(), "fold length mismatch");
    #[cfg(target_arch = "aarch64")]
    let start = unsafe {
        use std::arch::aarch64::*;
        let (chunks, tail) = out.as_chunks::<8>();
        let mut max_input = vdupq_n_u32(0);
        let mut max_output = vdupq_n_u16(0);
        let mask = vdupq_n_u32(0x7fffffff);
        let one = vdupq_n_u32(1);
        let bias = vdupq_n_u32(0x7fff);
        let round = |x: uint32x4_t| {
            let tie = vandq_u32(vshrq_n_u32::<16>(x), one);
            vshrn_n_u32::<16>(vaddq_u32(x, vaddq_u32(bias, tie)))
        };
        for (i, chunk) in chunks.iter().enumerate() {
            let a = vreinterpretq_u32_f32(vld1q_f32(chunk.as_ptr()));
            let b = vreinterpretq_u32_f32(vld1q_f32(chunk.as_ptr().add(4)));
            max_input = vmaxq_u32(max_input, vmaxq_u32(vandq_u32(a, mask), vandq_u32(b, mask)));
            let w = vcombine_u16(round(a), round(b));
            max_output = vmaxq_u16(max_output, vandq_u16(w, vdupq_n_u16(0x7fff)));
            vst1q_u16(words.as_mut_ptr().add(i * 8), w);
        }
        ensure!(
            vmaxvq_u32(max_input) < 0x7f800000,
            "nonfinite folded weight"
        );
        ensure!(vmaxvq_u16(max_output) < 0x7f80, "BF16 fold overflow");
        out.len() - tail.len()
    };
    #[cfg(not(target_arch = "aarch64"))]
    let start = 0;
    for (dst, &x) in words[start..].iter_mut().zip(&out[start..]) {
        ensure!(x.is_finite(), "nonfinite folded weight");
        *dst = crate::native_metal::bf16(x);
        ensure!(*dst & 0x7fff < 0x7f80, "BF16 fold overflow");
    }
    Ok(())
}

pub(super) struct FoldPair<'a> {
    pub(super) down: Vec<f32>,
    pub(super) up: Up<'a>,
    pub(super) rank: usize,
    pub(super) scale: f32,
}
pub(crate) struct Fold<'a> {
    pub(super) pairs: Vec<FoldPair<'a>>,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) scratch: Vec<f32>,
    pub(super) up_scratch: Vec<f32>,
}
impl<'a> Fold<'a> {
    pub(crate) fn prepare(cp: &'a Checkpoint, key: &str, rows: usize, cols: usize) -> Result<Self> {
        let mut pairs = Vec::new();
        for adapter in &cp.loras {
            let Some(p) = adapter.pairs.get(key) else {
                continue;
            };
            ensure!(p.rows == rows && p.cols == cols, "fold dimensions changed");
            let scale = adapter.strength * (p.alpha / p.rank as f32);
            let down_view = adapter.weights.view(&p.down)?;
            let up_view = adapter.weights.view(&p.up)?;
            let down = floats(down_view)?;
            let qkv =
                matches!(cp.format, Format::AffineQ4 { .. }) && key.ends_with(".attn.qkv_proj");
            ensure!(!qkv || rows == 3 * 56 * 128, "unexpected QKV dimensions");
            validate_finite(&up_view)?;
            let up = Up::Mapped { view: up_view, qkv };
            pairs.push(FoldPair {
                down,
                up,
                rank: p.rank,
                scale,
            });
        }
        Ok(Self {
            pairs,
            rows,
            cols,
            scratch: Vec::new(),
            up_scratch: Vec::new(),
        })
    }
    pub(crate) fn apply(&mut self, first: usize, words: &mut [u16]) -> Result<()> {
        if self.pairs.is_empty() {
            return Ok(());
        }
        ensure!(words.len().is_multiple_of(self.cols), "invalid fold stripe");
        let n = words.len() / self.cols;
        ensure!(
            first <= self.rows && n <= self.rows - first,
            "fold stripe outside projection"
        );
        expand_base(words, &mut self.scratch);
        let out = &mut self.scratch;
        for pair in &self.pairs {
            let up = pair.up.rows(first, n, pair.rank, &mut self.up_scratch)?;
            sgemm(n, self.cols, pair.rank, pair.scale, up, &pair.down, out)?;
        }
        round_base(out, words)?;
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn apply_scalar_reference(&mut self, first: usize, words: &mut [u16]) -> Result<()> {
        let n = words.len() / self.cols;
        self.scratch.clear();
        self.scratch
            .extend(words.iter().map(|&w| crate::native_metal::from_bf16(w)));
        for pair in &self.pairs {
            let up = pair.up.rows(first, n, pair.rank, &mut self.up_scratch)?;
            sgemm(
                n,
                self.cols,
                pair.rank,
                pair.scale,
                up,
                &pair.down,
                &mut self.scratch,
            )?;
        }
        for (dst, &x) in words.iter_mut().zip(&self.scratch) {
            ensure!(x.is_finite(), "nonfinite folded weight");
            *dst = crate::native_metal::bf16(x);
            ensure!(*dst & 0x7fff < 0x7f80, "BF16 fold overflow");
        }
        Ok(())
    }
}

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        layout: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}
fn sgemm(
    m: usize,
    n: usize,
    k: usize,
    scale: f32,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) -> Result<()> {
    ensure!(
        a.len() == m * k && b.len() == k * n && c.len() == m * n,
        "invalid GEMM dimensions"
    );
    let (m, n, k) = (i32::try_from(m)?, i32::try_from(n)?, i32::try_from(k)?);
    // CBLAS row major, no transpose, C = scale * B_up * A_down + C.
    unsafe {
        cblas_sgemm(
            101,
            111,
            111,
            m,
            n,
            k,
            scale,
            a.as_ptr(),
            k,
            b.as_ptr(),
            n,
            1.,
            c.as_mut_ptr(),
            n,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_scale_preserves_exact_base_and_still_rejects_bad_factors() -> Result<()> {
        use safetensors::tensor::{TensorView, serialize_to_file};
        let root = tempfile::tempdir()?;
        let base = root.path().join("base.safetensors");
        let adapter = root.path().join("adapter.safetensors");
        let key = "blocks.0.mlp.fc2";
        let weights = [0u8; 24];
        serialize_to_file(
            [(
                format!("{key}.weight"),
                TensorView::new(Dtype::BF16, vec![3, 4], &weights)?,
            )],
            None,
            &base,
        )?;
        let mut cp = Checkpoint::open(&base)?;
        let up = [0u8; 6];
        for (dtype, finite, bad) in [
            (Dtype::BF16, 0x3f80u16, 0x7f80u16),
            (Dtype::F16, 0x3c00u16, 0x7c00u16),
        ] {
            for (word, valid) in [(finite, true), (bad, false)] {
                cp.loras.clear();
                let raw = word.to_le_bytes().repeat(4);
                serialize_to_file(
                    [
                        (
                            format!("{key}.lora_down.weight"),
                            TensorView::new(dtype, vec![1, 4], &raw)?,
                        ),
                        (
                            format!("{key}.lora_up.weight"),
                            TensorView::new(dtype, vec![3, 1], &up)?,
                        ),
                        (
                            format!("{key}.alpha"),
                            TensorView::new(Dtype::F32, vec![], &0f32.to_le_bytes())?,
                        ),
                    ],
                    None,
                    &adapter,
                )?;
                let attached = crate::lora::attach(&mut cp, &[(adapter.clone(), 1.)]);
                if valid {
                    attached?;
                    assert!(!cp.has_loras());
                    let mut fold = Fold::prepare(&cp, key, 3, 4)?;
                    assert!(fold.pairs.is_empty());
                    let mut words = [0x3f80u16; 12];
                    fold.apply(0, &mut words)?;
                    assert_eq!(words, [0x3f80u16; 12]);
                    assert!(fold.scratch.is_empty());
                } else {
                    assert!(attached.is_err());
                    assert!(!cp.has_loras());
                }
            }
        }
        Ok(())
    }
    #[test]
    fn qkv_factors_direct_conversion_matches_previous_permutation() -> Result<()> {
        let rank = 3;
        let n = 3 * 56 * 128;
        let words = (0..n * rank)
            .map(|i| crate::native_metal::bf16((i % 997) as f32 / 32. - 15.))
            .collect::<Vec<_>>();
        let raw = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>();
        let view = || safetensors::tensor::TensorView::new(Dtype::BF16, vec![n, rank], &raw);
        let key = "blocks.0.attn.qkv_proj";
        let reference = floats(view()?)?;
        let up = Up::Mapped {
            view: view()?,
            qkv: true,
        };
        let mut scratch = Vec::new();
        for first in (0..n).step_by(73) {
            let len = 73.min(n - first);
            let actual = up.rows(first, len, rank, &mut scratch)?;
            for (row, dst) in actual.chunks_exact(rank).enumerate() {
                let original = crate::quantize::original_row(&format!("{key}.weight"), first + row);
                assert_eq!(dst, &reference[original * rank..(original + 1) * rank]);
            }
        }
        assert!(scratch.capacity() <= 2 * 73 * rank);
        Ok(())
    }
    #[test]
    #[ignore = "CPU-only actual adapter up-factor streaming comparison"]
    fn actual_streamed_up_matches_eager() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_LORA")?);
        let mut cp = Checkpoint::open(Path::new(&std::env::var("P_IMAGE_TEST_CHECKPOINT")?))?;
        crate::lora::attach(&mut cp, &[(path, 0.65)])?;
        let adapter = &cp.loras[0];
        for qkv in [true, false] {
            let (key, p) = adapter
                .pairs
                .iter()
                .filter(|(key, _)| key.ends_with(".attn.qkv_proj") == qkv)
                .max_by_key(|(_, p)| p.rows * p.rank)
                .context("missing projection")?;
            let view = adapter.weights.view(&p.up)?;
            let start = std::time::Instant::now();
            let eager = floats(view.clone())?;
            let eager_seconds = start.elapsed().as_secs_f64();
            let mapped = Up::Mapped { view, qkv };
            let mut scratch = Vec::new();
            let start = std::time::Instant::now();
            for first in (0..p.rows).step_by(64) {
                let n = 64.min(p.rows - first);
                let got = mapped.rows(first, n, p.rank, &mut scratch)?;
                for (r, words) in got.chunks_exact(p.rank).enumerate() {
                    let original =
                        crate::quantize::original_row(&format!("{key}.weight"), first + r);
                    let expected = &eager[original * p.rank..(original + 1) * p.rank];
                    assert!(
                        words
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{key} row {}",
                        first + r
                    );
                }
            }
            eprintln!(
                "{key}: {} exact FP32 values; eager {} bytes, stripe capacity {} bytes; eager conversion {:.6}s, stripe conversion + comparison {:.6}s",
                eager.len(),
                eager.capacity() * 4,
                scratch.capacity() * 4,
                eager_seconds,
                start.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }
    #[test]
    fn vector_conversion_matches_scalar_and_rejects_nonfinite() -> Result<()> {
        use crate::native_metal::{bf16, from_bf16};
        let words = (0..=u16::MAX)
            .filter(|w| w & 0x7fff < 0x7f80)
            .collect::<Vec<_>>();
        let mut floats = Vec::new();
        expand_base(&words, &mut floats);
        assert!(
            floats
                .iter()
                .zip(&words)
                .all(|(a, &b)| a.to_bits() == from_bf16(b).to_bits())
        );
        let mut dst = vec![0; words.len()];
        round_base(&floats, &mut dst)?;
        assert_eq!(dst, words);
        // Test ties, both signs, and a non-vector-aligned tail.
        let values = (0..257)
            .map(|i| f32::from_bits(((0x3f00 + i * 3) as u32) << 16 | 0x8000))
            .collect::<Vec<_>>();
        let mut dst = vec![0; values.len()];
        round_base(&values, &mut dst)?;
        assert_eq!(dst, values.iter().map(|&x| bf16(x)).collect::<Vec<_>>());
        for bad in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MAX,
            -f32::MAX,
        ] {
            let mut values = [1.; 9];
            values[3] = bad;
            assert!(round_base(&values, &mut [0; 9]).is_err());
            values[3] = 1.;
            values[8] = bad;
            assert!(round_base(&values, &mut [0; 9]).is_err());
        }
        Ok(())
    }
}
