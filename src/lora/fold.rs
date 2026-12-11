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
        self.scratch.clear();
        self.scratch
            .extend(words.iter().map(|&w| crate::native_metal::from_bf16(w)));
        let out = &mut self.scratch;
        for pair in &self.pairs {
            let up = &pair.up[first * pair.rank..(first + n) * pair.rank];
            sgemm(n, self.cols, pair.rank, pair.scale, up, &pair.down, out)?;
        }
        for (dst, x) in words.iter_mut().zip(out.iter().copied()) {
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
