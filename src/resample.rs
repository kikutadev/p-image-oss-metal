//! Shared CPU resampling arithmetic, independent of inference runtime.
use anyhow::{Result, ensure};

#[derive(Clone, Copy)]
pub(crate) enum Filter {
    Bilinear,
}
impl Filter {
    fn radius(self) -> f64 {
        match self {
            Self::Bilinear => 1.,
        }
    }
    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Self::Bilinear => (1. - x).max(0.),
        }
    }
}
pub(crate) struct Kernel {
    pub(crate) start: usize,
    pub(crate) weights: Vec<f64>,
}
pub(crate) fn kernels(input: usize, output: usize, filter: Filter) -> Vec<Kernel> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.);
    let support = filter.radius() * filter_scale;
    (0..output)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let start = ((center - support + 0.5) as isize).max(0) as usize;
            let end = ((center + support + 0.5) as usize).min(input);
            let mut weights = (start..end)
                .map(|j| filter.weight((j as f64 - center + 0.5) * (1. / filter_scale)))
                .collect::<Vec<_>>();
            let sum: f64 = weights.iter().sum();
            if sum != 0. {
                for v in &mut weights {
                    *v /= sum;
                }
            }
            Kernel { start, weights }
        })
        .collect()
}
pub(crate) fn resize_planes(
    src: &[f32],
    ih: usize,
    iw: usize,
    oh: usize,
    ow: usize,
) -> Result<Vec<f32>> {
    ensure!(
        [ih, iw, oh, ow].iter().all(|&n| (1..=512).contains(&n))
            && src.len() == 24 * ih * iw
            && src.iter().all(|v| v.is_finite()),
        "invalid latent"
    );
    if (ih, iw) == (oh, ow) {
        return Ok(src.to_vec());
    }
    let kx = kernels(iw, ow, Filter::Bilinear);
    let ky = kernels(ih, oh, Filter::Bilinear);
    let mut out = Vec::with_capacity(24 * ow * oh);
    for plane in src.chunks_exact(iw * ih) {
        let tmp = if iw == ow {
            plane.to_vec()
        } else {
            let mut tmp = vec![0f32; ow * ih];
            for y in 0..ih {
                for (x, k) in kx.iter().enumerate() {
                    let mut v = 0f64;
                    for (j, &a) in k.weights.iter().enumerate() {
                        v = a.mul_add(f64::from(plane[y * iw + k.start + j]), v);
                    }
                    tmp[y * ow + x] = v as f32;
                }
            }
            tmp
        };
        if ih == oh {
            out.extend(tmp);
        } else {
            for k in &ky {
                for x in 0..ow {
                    let mut v = 0f64;
                    for (j, &a) in k.weights.iter().enumerate() {
                        v = a.mul_add(f64::from(tmp[(k.start + j) * ow + x]), v);
                    }
                    out.push(v as f32);
                }
            }
        }
    }
    Ok(out)
}

pub fn resize_patchified(
    src: &[f32],
    ih: usize,
    iw: usize,
    oh: usize,
    ow: usize,
) -> Result<Vec<f32>> {
    ensure!(
        [ih, iw, oh, ow]
            .iter()
            .all(|&n| (2..=512).contains(&n) && n.is_multiple_of(2)),
        "invalid latent dimensions"
    );
    ensure!(
        src.len() == 24 * ih * iw && src.iter().all(|v| v.is_finite()),
        "invalid source latent"
    );
    ensure!(
        ((iw as f64 / ih as f64) / (ow as f64 / oh as f64) - 1.).abs() <= 0.01,
        "initial latent and output aspect ratios must match"
    );
    if (ih, iw) == (oh, ow) {
        return Ok(src.to_vec());
    }
    let mut planar = vec![0.; src.len()];
    for y in 0..ih {
        for x in 0..iw {
            for c in 0..24 {
                planar[(c * ih + y) * iw + x] =
                    src[(y / 2 * (iw / 2) + x / 2) * 96 + c * 4 + (y % 2) * 2 + x % 2];
            }
        }
    }
    let resized = resize_planes(&planar, ih, iw, oh, ow)?;
    let mut out = Vec::with_capacity(resized.len());
    for y in (0..oh).step_by(2) {
        for x in (0..ow).step_by(2) {
            for c in 0..24 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        out.push(resized[(c * oh + y + dy) * ow + x + dx]);
                    }
                }
            }
        }
    }
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "nonfinite resized latent"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_16mp_twofold_resize_matches_independent_bilinear() -> Result<()> {
        let (h, w) = (152usize, 104usize);
        let src = (0..24 * h * w)
            .map(|i| ((i * 17 % 104729) as f32 - 52364.) / 31711.)
            .collect::<Vec<_>>();
        let out = resize_patchified(&src, h, w, h * 2, w * 2)?;
        // Independent twofold interpolation formula: half-pixel coordinates,
        // clamped edge neighbours and a separate FP32 rounding after each axis.
        let axis = |i: usize, n: usize| {
            if i == 0 {
                (0, 0, 0.)
            } else if i == 2 * n - 1 {
                (n - 1, n - 1, 0.)
            } else if i.is_multiple_of(2) {
                (i / 2 - 1, i / 2, 0.75f64)
            } else {
                (i / 2, i / 2 + 1, 0.25f64)
            }
        };
        let at = |y: usize, x: usize, c: usize| {
            src[(y / 2 * (w / 2) + x / 2) * 96 + c * 4 + (y % 2) * 2 + x % 2]
        };
        for y in 0..2 * h {
            let (ya, yb, fy) = axis(y, h);
            for x in 0..2 * w {
                let (xa, xb, fx) = axis(x, w);
                for c in 0..24 {
                    let interp = |a: f32, b: f32, f: f64| {
                        f.mul_add(f64::from(b), (1. - f) * f64::from(a)) as f32
                    };
                    let v = interp(
                        interp(at(ya, xa, c), at(ya, xb, c), fx),
                        interp(at(yb, xa, c), at(yb, xb, c), fx),
                        fy,
                    );
                    let actual = out[(y / 2 * w + x / 2) * 96 + c * 4 + (y % 2) * 2 + x % 2];
                    assert_eq!(actual.to_bits(), v.to_bits(), "pixel {x},{y} channel {c}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn patchified_resize_matches_plane_order_and_aspect() -> Result<()> {
        let src = (0..96 * 6).map(|i| i as f32 / 17. - 5.).collect::<Vec<_>>();
        let out = resize_patchified(&src, 4, 6, 8, 12)?;
        assert_eq!(out.len(), 24 * 8 * 12);
        for c in 0..24 {
            assert_eq!(out[c * 4], src[c * 4]);
            assert_eq!(
                out[out.len() - 96 + c * 4 + 3],
                src[src.len() - 96 + c * 4 + 3]
            );
        }
        assert_eq!(resize_patchified(&src, 4, 6, 4, 6)?, src);
        assert!(resize_patchified(&src, 4, 6, 8, 8).is_err());
        assert!(resize_patchified(&src[..5], 4, 6, 8, 12).is_err());
        Ok(())
    }
}
