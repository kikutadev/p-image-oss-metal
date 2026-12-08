//! Compare full-resolution RGB output and normalized MLX/Metal latents.
use anyhow::{Result, ensure};
use std::path::Path;

// Gaussian-window luminance SSIM (11x11, sigma 1.5, valid windows).
// Five horizontal moments per pixel are kept in a rolling 11-row buffer.
fn luma_ssim(a: &image::RgbImage, b: &image::RgbImage) -> Option<f64> {
    let (w, h) = (a.width() as usize, a.height() as usize);
    if w < 11 || h < 11 {
        return None;
    }
    let mut weights =
        std::array::from_fn::<_, 11, _>(|i| (-((i as f64 - 5.0).powi(2)) / 4.5).exp());
    let sum = weights.iter().sum::<f64>();
    for x in &mut weights {
        *x /= sum;
    }
    let luma =
        |p: &[u8]| 0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
    let cols = w - 10;
    let mut ring = vec![[0f64; 5]; 11 * cols];
    let mut input = vec![[0f64; 5]; w];
    let mut total = 0f64;
    for row in 0..h {
        for (x, v) in input.iter_mut().enumerate() {
            let i = (row * w + x) * 3;
            let (a, b) = (luma(&a.as_raw()[i..i + 3]), luma(&b.as_raw()[i..i + 3]));
            *v = [a, b, a * a, b * b, a * b];
        }
        for x in 0..cols {
            let mut v = [0f64; 5];
            for (j, &weight) in weights.iter().enumerate() {
                for (k, u) in v.iter_mut().enumerate() {
                    *u += input[x + j][k] * weight;
                }
            }
            ring[(row % 11) * cols + x] = v;
        }
        if row < 10 {
            continue;
        }
        for x in 0..cols {
            let mut v = [0f64; 5];
            for (j, &weight) in weights.iter().enumerate() {
                let m = ring[((row - 10 + j) % 11) * cols + x];
                for (k, u) in v.iter_mut().enumerate() {
                    *u += m[k] * weight;
                }
            }
            let [a, b, aa, bb, ab] = v;
            let va = (aa - a * a).max(0.0);
            let vb = (bb - b * b).max(0.0);
            let cov = ab - a * b;
            total += ((2.0 * a * b + 6.5025) * (2.0 * cov + 58.5225))
                / ((a * a + b * b + 6.5025) * (va + vb + 58.5225));
        }
    }
    Some(total / (cols * (h - 10)) as f64)
}

fn checked_region((width, height): (u32, u32), region: [u32; 4]) -> Result<[u32; 4]> {
    let [x, y, w, h] = region;
    ensure!(
        w > 0 && h > 0 && x <= width && y <= height && w <= width - x && h <= height - y,
        "region is empty or outside image"
    );
    Ok(region)
}

// MLX writes a C-contiguous little-endian float32 NPY (1,24,1,H,W).
// Metal writes patch-major raw float32 [H/2 * W/2, 96]. These are
// the same normalized latent values in different layouts.
fn latent_dimensions(width: usize, height: usize) -> Result<(usize, usize)> {
    ensure!(
        [width, height]
            .iter()
            .all(|&n| (32..=8192).contains(&n) && n.is_multiple_of(32)),
        "image dimensions must be multiples of 32, between 32 and 8192"
    );
    Ok((height / 16, width / 16))
}

fn mlx_payload(bytes: &[u8], h: usize, w: usize) -> Result<&[u8]> {
    ensure!(
        bytes.len() >= 10 && &bytes[..8] == b"\x93NUMPY\x01\x00",
        "expected MLX NPY v1.0"
    );
    let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    ensure!(bytes.len() >= 10 + len, "truncated NPY header");
    let header: String = std::str::from_utf8(&bytes[10..10 + len])?
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    ensure!(
        header.contains("'descr':'<f4'") && header.contains("'fortran_order':False"),
        "expected C-contiguous little-endian float32 NPY"
    );
    let shape = header
        .split_once("'shape':(")
        .and_then(|(_, s)| s.split_once(')'))
        .map(|(s, _)| s)
        .ok_or_else(|| anyhow::anyhow!("missing NPY shape"))?;
    let shape = shape
        .trim_end_matches(',')
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        shape == [1, 24, 1, h, w],
        "unexpected NPY latent shape: {shape:?}"
    );
    Ok(&bytes[10 + len..])
}

fn latent_metrics(
    reference: &[u8],
    metal: &[u8],
    h: usize,
    w: usize,
    planar: bool,
) -> Result<serde_json::Value> {
    ensure!(
        h > 0 && w > 0 && h.is_multiple_of(2) && w.is_multiple_of(2),
        "invalid latent dimensions"
    );
    let count = 24 * h * w;
    ensure!(
        reference.len() == count * 4 && metal.len() == count * 4,
        "latent byte count does not match dimensions"
    );
    let at = |bytes: &[u8], index: usize| {
        f64::from(f32::from_le_bytes(
            bytes[index * 4..index * 4 + 4].try_into().unwrap(),
        ))
    };
    let (mut norm_a, mut norm_b, mut dot, mut squared, mut abs, mut max) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0f64);
    for c in 0..24 {
        for y in 0..h {
            for x in 0..w {
                let patch = (y / 2 * (w / 2) + x / 2) * 96 + c * 4 + (y % 2) * 2 + x % 2;
                let a = at(reference, if planar { (c * h + y) * w + x } else { patch });
                let b = at(metal, patch);
                ensure!(a.is_finite() && b.is_finite(), "nonfinite latent value");
                let d = (a - b).abs();
                norm_a += a * a;
                norm_b += b * b;
                dot += a * b;
                squared += d * d;
                abs += d;
                max = max.max(d);
            }
        }
    }
    ensure!(norm_a > 0.0 && norm_b > 0.0, "zero-norm latent");
    Ok(
        serde_json::json!({"elements":count,"relative_l2":(squared/norm_a).sqrt(),"cosine_similarity":dot/(norm_a*norm_b).sqrt(),"mean_abs":abs/count as f64,"max_abs":max,"layout":if planar {"MLX NCTHW vs Metal 2x2 patch-major, compared in NCTHW order"} else {"Metal 2x2 patch-major, compared in NCTHW order"}}),
    )
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args
        .first()
        .is_some_and(|a| matches!(a.as_str(), "--latent" | "--raw-latent"))
    {
        ensure!(
            args.len() == 5,
            "usage: native_image_compare --latent MLX.npy METAL.f32 IMAGE_WIDTH IMAGE_HEIGHT or --raw-latent REFERENCE.f32 CANDIDATE.f32 IMAGE_WIDTH IMAGE_HEIGHT"
        );
        let (h, w) = latent_dimensions(args[3].parse()?, args[4].parse()?)?;
        let reference = std::fs::read(&args[1])?;
        let metal = std::fs::read(&args[2])?;
        let planar = args[0] == "--latent";
        let payload = if planar {
            mlx_payload(&reference, h, w)?
        } else {
            &reference
        };
        println!("{}", latent_metrics(payload, &metal, h, w, planar)?);
        return Ok(());
    }
    ensure!(
        args.len() == 2 || args.len() == 6,
        "usage: native_image_compare REFERENCE_PNG CANDIDATE_PNG [X Y WIDTH HEIGHT]"
    );
    let a = image::open(Path::new(&args[0]))?.into_rgb8();
    let b = image::open(Path::new(&args[1]))?.into_rgb8();
    ensure!(a.dimensions() == b.dimensions(), "image dimensions differ");
    let region = if args.len() == 6 {
        let coords = args[2..]
            .iter()
            .map(|v| v.parse::<u32>())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Some(checked_region(
            a.dimensions(),
            [coords[0], coords[1], coords[2], coords[3]],
        )?)
    } else {
        None
    };
    // Evaluate the same original-resolution rectangle in both images.
    // Never resize or use a preview as numerical evidence.
    let (a, b) = if let Some([x, y, w, h]) = region {
        (
            image::imageops::crop_imm(&a, x, y, w, h).to_image(),
            image::imageops::crop_imm(&b, x, y, w, h).to_image(),
        )
    } else {
        (a, b)
    };
    let mut hist = [0u64; 256];
    let mut identical = 0u64;
    let mut within = 0u64;
    for (x, y) in a.pixels().zip(b.pixels()) {
        let e = std::array::from_fn::<_, 3, _>(|i| x.0[i].abs_diff(y.0[i]));
        for &d in &e {
            hist[d as usize] += 1;
        }
        identical += u64::from(e == [0; 3]);
        within += u64::from(e.iter().all(|&d| d <= 2));
    }
    let n = a.width() as u64 * a.height() as u64;
    let abs = hist
        .iter()
        .enumerate()
        .map(|(i, &v)| i as u64 * v)
        .sum::<u64>();
    let sq = hist
        .iter()
        .enumerate()
        .map(|(i, &v)| (i * i) as u64 * v)
        .sum::<u64>();
    let mae = abs as f64 / (n * 3) as f64;
    let rmse = (sq as f64 / (n * 3) as f64).sqrt();
    let psnr = if rmse == 0.0 {
        None
    } else {
        Some(20.0 * (255.0 / rmse).log10())
    };
    let max = hist.iter().rposition(|&v| v > 0).unwrap_or(0);
    let quantile = |q: f64| {
        let mut sum = 0;
        let target = (q * (n * 3) as f64).ceil() as u64;
        for (i, &v) in hist.iter().enumerate() {
            sum += v;
            if sum >= target {
                return i;
            }
        }
        255
    };
    println!(
        "{}",
        serde_json::json!({"width":a.width(),"height":a.height(),"pixels":n,
        "region_xywh":region,"rgb_mae":mae,"rgb_rmse":rmse,"psnr_db":psnr,"exact_pixels_percent":100.0*identical as f64/n as f64,
        "within_2_rgb_levels_percent":100.0*within as f64/n as f64,"max_channel_error":max,
        "p95_channel_error":quantile(0.95),"p99_channel_error":quantile(0.99),"luma_ssim":luma_ssim(&a,&b)})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn region_validation() {
        assert_eq!(
            checked_region((100, 200), [10, 20, 90, 180]).unwrap(),
            [10, 20, 90, 180]
        );
        for bad in [
            [0, 0, 0, 1],
            [100, 0, 1, 1],
            [0, 201, 1, 1],
            [u32::MAX, 0, 2, 1],
            [1, 1, u32::MAX, 1],
        ] {
            assert!(checked_region((100, 200), bad).is_err());
        }
    }
    #[test]
    fn compare_patchified_latent() -> Result<()> {
        let (h, w) = latent_dimensions(64, 32)?;
        let planar: Vec<u8> = (0..24 * h * w)
            .flat_map(|n| (n as f32 + 1.).to_le_bytes())
            .collect();
        let mut patch = vec![];
        for y in (0..h).step_by(2) {
            for x in (0..w).step_by(2) {
                for c in 0..24 {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let n = (c * h + y + dy) * w + x + dx;
                            patch.extend_from_slice(&planar[n * 4..n * 4 + 4]);
                        }
                    }
                }
            }
        }
        let header = format!(
            "{{'descr': '<f4', 'fortran_order': False, 'shape': (1, 24, 1, {h}, {w}, )}}\n"
        );
        let mut npy = b"\x93NUMPY\x01\x00".to_vec();
        npy.extend_from_slice(&(header.len() as u16).to_le_bytes());
        npy.extend_from_slice(header.as_bytes());
        npy.extend_from_slice(&planar);
        let v = latent_metrics(mlx_payload(&npy, h, w)?, &patch, h, w, true)?;
        assert_eq!(v["relative_l2"], 0.0);
        assert_eq!(v["cosine_similarity"], 1.0);
        assert_eq!(
            latent_metrics(&patch, &patch, h, w, false)?["relative_l2"],
            0.0
        );
        let altered: Vec<u8> = patch
            .chunks_exact(4)
            .flat_map(|v| (f32::from_le_bytes(v.try_into().unwrap()) * 2.).to_le_bytes())
            .collect();
        let v = latent_metrics(&patch, &altered, h, w, false)?;
        assert_eq!(v["relative_l2"], 1.0);
        assert_eq!(v["cosine_similarity"], 1.0);
        assert!(mlx_payload(&npy, w, h).is_err());
        assert!(latent_metrics(&planar, &patch[..patch.len() - 4], h, w, true).is_err());
        assert!(latent_dimensions(63, 32).is_err());
        Ok(())
    }
    #[test]
    fn structural_similarity_identity() {
        let a = image::RgbImage::from_fn(19, 20, |x, y| {
            image::Rgb([(x * 13) as u8, (y * 11) as u8, 120])
        });
        assert!((luma_ssim(&a, &a).unwrap() - 1.0).abs() < 1e-12);
        let b = image::RgbImage::from_pixel(19, 20, image::Rgb([255; 3]));
        assert!(luma_ssim(&a, &b).unwrap() < 0.5);
    }
}
