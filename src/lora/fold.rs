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

pub(super) fn floats(t: safetensors::tensor::TensorView<'_>) -> Result<Vec<f32>> {
    let values = match t.dtype() {
        Dtype::BF16 => t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| crate::native_metal::from_bf16(u16::from_le_bytes([b[0], b[1]])))
            .collect::<Vec<_>>(),
        Dtype::F16 => t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        Dtype::F32 => t
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        _ => anyhow::bail!("unsupported LoRA dtype"),
    };
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "nonfinite LoRA factor"
    );
    Ok(values)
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

pub(super) struct FoldPair {
    pub(super) down: Vec<f32>,
    pub(super) up: Vec<f32>,
    pub(super) rank: usize,
    pub(super) scale: f32,
}
pub(crate) struct Fold {
    pub(super) pairs: Vec<FoldPair>,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) scratch: Vec<f32>,
}
impl Fold {
    pub(crate) fn prepare(cp: &Checkpoint, key: &str, rows: usize, cols: usize) -> Result<Self> {
        let mut pairs = Vec::new();
        for adapter in &cp.loras {
            let Some(p) = adapter.pairs.get(key) else {
                continue;
            };
            ensure!(p.rows == rows && p.cols == cols, "fold dimensions changed");
            let down = floats(adapter.weights.view(&p.down)?)?;
            let mut up = floats(adapter.weights.view(&p.up)?)?;
            if matches!(cp.format, Format::AffineQ4 { .. }) && key.ends_with(".attn.qkv_proj") {
                ensure!(rows == 3 * 56 * 128, "unexpected QKV dimensions");
                let mut mapped = vec![0.; up.len()];
                let name = format!("{key}.weight");
                for (row, dst) in mapped.chunks_exact_mut(p.rank).enumerate() {
                    let original = crate::quantize::original_row(&name, row);
                    dst.copy_from_slice(&up[original * p.rank..(original + 1) * p.rank]);
                }
                up = mapped;
            }
            let scale = adapter.strength * (p.alpha / p.rank as f32);
            if scale != 0.0 {
                pairs.push(FoldPair {
                    down,
                    up,
                    rank: p.rank,
                    scale,
                });
            }
        }
        Ok(Self {
            pairs,
            rows,
            cols,
            scratch: Vec::new(),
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
            let up = &pair.up[first * pair.rank..(first + n) * pair.rank];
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
            let up = &pair.up[first * pair.rank..(first + n) * pair.rank];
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
