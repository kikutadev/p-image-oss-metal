//! Compare full-resolution RGB output without resizing or color conversion beyond RGB8.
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

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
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
    fn structural_similarity_identity() {
        let a = image::RgbImage::from_fn(19, 20, |x, y| {
            image::Rgb([(x * 13) as u8, (y * 11) as u8, 120])
        });
        assert!((luma_ssim(&a, &a).unwrap() - 1.0).abs() < 1e-12);
        let b = image::RgbImage::from_pixel(19, 20, image::Rgb([255; 3]));
        assert!(luma_ssim(&a, &b).unwrap() < 0.5);
    }
}
