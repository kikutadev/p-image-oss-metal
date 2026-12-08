//! Scheduler regression tests and opt-in actual-weight research.
use super::*;

#[test]
fn head_distance_is_zero_for_equal_and_detects_changes() -> Result<()> {
    let a = vec![bf16(1.0); 195];
    assert_eq!(head_distance(&a, &a)?, 0.);
    let b = vec![bf16(1.25); 195];
    assert_eq!(head_distance(&a, &b)?, 0.25);
    assert!(head_distance(&a, &b[..2]).is_err());
    Ok(())
}
#[test]
fn middle_residual_preserves_fp32_difference_and_bf16_boundary() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        let a = (0..1027)
            .map(|i| bf16((i % 63 - 31) as f32 * 0.125))
            .collect::<Vec<_>>();
        let b = (0..1027)
            .map(|i| bf16((i % 37 - 18) as f32 * 0.03125))
            .collect::<Vec<_>>();
        let x = (0..1027)
            .map(|i| bf16((i % 101 - 50) as f32 * 0.0625))
            .collect::<Vec<_>>();
        let expected = x
            .iter()
            .zip(&a)
            .zip(&b)
            .map(|((&x, &a), &b)| bf16(from_bf16(x) + (from_bf16(b) - from_bf16(a))))
            .collect::<Vec<_>>();
        let aa = gpu.upload(words_as_bytes(&a))?;
        let bb = gpu.upload(words_as_bytes(&b))?;
        let xx = gpu.upload(words_as_bytes(&x))?;
        let n = x.len() as u32;
        gpu.dispatch(
            &gpu.denoiser.apply_delta,
            &[&xx, &aa, &bb],
            Shape { m: n, n: 0, k: 0 },
            groups(n.div_ceil(128)),
            128,
        )?;
        assert_eq!(read_words(&xx), expected);
        Ok(())
    })
}
struct NativeFixture {
    tokens: u32,
    x: Vec<u16>,
    rows: Vec<u32>,
    cos: Vec<u16>,
    sin: Vec<u16>,
}
fn native_fixture(
    gpu: &Runtime,
    cp: &Checkpoint,
    root: &std::path::Path,
    prompt: &str,
    width: u32,
    height: u32,
    seed: u64,
) -> Result<NativeFixture> {
    let ids = Runtime::tokenize_text(root, prompt)?;
    let cond = gpu
        .condition_text(root, &ids, |_| {})?
        .into_iter()
        .map(bf16)
        .collect::<Vec<_>>();
    let text = gpu.refine_text(cp, &cond)?;
    drop(cond);
    let (h, w) = (height / 16, width / 16);
    let (rows, cos, sin) = rotary(ids.len(), h, w);
    let tokens = rows.len() as u32;

    let (video, audio) = gpu.initial_noise(h, w, seed)?;
    let (vp, ap) = (
        gpu.head(cp, "video_patch_proj", H, 96)?,
        gpu.head(cp, "audio_patch_proj", H, 32)?,
    );
    let x = gpu.buffer(tokens as usize * H * 2)?;
    let video = gpu.upload(fbytes(&video))?;
    let audio = gpu.upload(fbytes(&audio))?;
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), x.contents().cast::<u16>(), text.len());
    }
    gpu.submit(|cb| {
        for (sample, head, m, n, k) in [
            (&audio, &ap, 4, 32, ids.len() as u32),
            (&video, &vp, h * w / 4, 96, ids.len() as u32 + 4),
        ] {
            Runtime::encode(
                cb,
                &gpu.denoiser.patch,
                &[sample, &head.w, &head.b, &x],
                Shape { m, n, k },
                groups((m * H as u32).div_ceil(4)),
                128,
            );
        }
    })?;
    let x = read_words(&x).to_vec();
    Ok(NativeFixture {
        tokens,
        x,
        rows,
        cos,
        sin,
    })
}

#[cfg(not(feature = "native-gemm-tuning"))]
mod attention;
#[cfg(not(feature = "native-gemm-tuning"))]
mod projection;
#[cfg(not(feature = "native-gemm-tuning"))]
mod render;
mod residency;

#[test]
fn custom_sigma_schedule_validation_and_mixing() -> Result<()> {
    for valid in [&SIGMAS[..], &[0.8, 0.45, 0.][..], &[0.2, 0.][..]] {
        validate_sigmas(valid)?;
    }
    for invalid in [
        &[][..],
        &[0.][..],
        &[0.8, 0.8, 0.][..],
        &[0.2, 0.3, 0.][..],
        &[f64::NAN, 0.][..],
        &[1.1, 0.][..],
        &[0.8, 0.2][..],
        &[1e-100, 0.][..],
    ] {
        assert!(validate_sigmas(invalid).is_err());
    }
    let mut x = [1., -1.];
    mix_refinement(&mut x, &[0., 0.], 0.25)?;
    assert_eq!(x, [0.25, -0.25]);
    assert!(mix_refinement(&mut x, &[0., 0.], 1.).is_err());
    Ok(())
}
#[test]
fn refinement_noise_schedule_and_validation() -> Result<()> {
    for steps in 1..=7 {
        let mut x = [1.0f32, -1.0, 0.5];
        let original = x;
        let clean = [0.3f32, 0.8, -0.2];
        assert_eq!(prepare_refinement(&mut x, &clean, steps)?, 8 - steps);
        let t = (1. - SIGMAS[8 - steps]) as f32;
        assert_eq!(
            x,
            std::array::from_fn(|i| clean[i] * t + original[i] * (1. - t))
        );
    }
    let mut x = [0.0];
    assert!(prepare_refinement(&mut x, &[1.0], 0).is_err());
    assert!(prepare_refinement(&mut x, &[1.0], 8).is_err());
    assert!(prepare_refinement(&mut x, &[f32::NAN], 1).is_err());
    assert!(prepare_refinement(&mut x, &[1.0, 2.0], 1).is_err());
    Ok(())
}

#[test]
fn rotary_layout_4mp() {
    let (r, c, s) = rotary(83, 152, 104);
    assert_eq!(r.len(), 4039);
    assert_eq!(c.len(), 4039 * 96);
    assert_eq!(s.len(), c.len());
    assert_eq!(&r[83..87], &[2; 4]);
    assert_eq!(r[87], 0);
}
