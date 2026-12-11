//! Bounded joint image/audio x0 prediction protocol for external samplers.
use super::*;
use serde::Deserialize;
use std::io::{BufRead, Read, Write};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    width: u32,
    height: u32,
    tokens: usize,
    sigma: f64,
}
impl Header {
    fn counts(&self) -> Result<(usize, usize)> {
        let (w, h) = (self.width, self.height);
        ensure!(
            (64..=8192).contains(&w)
                && (64..=8192).contains(&h)
                && w % 32 == 0
                && h % 32 == 0
                && u64::from(w) * u64::from(h) <= 2912 * 2912,
            "invalid prediction geometry"
        );
        ensure!(
            (1..=1024).contains(&self.tokens) && self.tokens + 4 + (w * h / 1024) as usize <= 16640,
            "invalid prediction token count"
        );
        p_image_oss_metal::native_metal::validate_sigmas(&[self.sigma, 0.])?;
        Ok((24 * (w / 16 * h / 16) as usize, self.tokens * 5120))
    }
}
fn read_f32(input: &mut impl Read, n: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    input.read_exact(&mut bytes)?;
    let values = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect::<Vec<_>>();
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "nonfinite prediction input"
    );
    Ok(values)
}
fn write_f32(out: &mut impl Write, values: &[f32]) -> Result<()> {
    // Apple Silicon is little endian. Values are plain F32 with no padding.
    let bytes =
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) };
    out.write_all(bytes)?;
    Ok(())
}

pub(crate) fn serve(args: &[String]) -> Result<()> {
    ensure!(
        args.len() >= 3,
        "usage: predict-server MODEL_DIR PRESET [--lora FILE STRENGTH ...]"
    );
    ensure!(
        matches!(args[2].as_str(), "q4-fast" | "q4-low-memory" | "bf16"),
        "unsupported prediction preset"
    );
    let temporary = tempfile::tempdir()?;
    let mut argv = vec![
        "prediction".into(),
        "--model-dir".into(),
        args[1].clone(),
        "--preset".into(),
        args[2].clone(),
        "-o".into(),
        temporary
            .path()
            .join("unused.png")
            .to_string_lossy()
            .into_owned(),
    ];
    let mut flags = args[3..].iter();
    while let Some(flag) = flags.next() {
        ensure!(flag == "--lora", "unsupported prediction option");
        argv.extend([
            flag.clone(),
            flags.next().context("missing LoRA path")?.clone(),
            flags.next().context("missing LoRA strength")?.clone(),
        ]);
    }
    let parsed = native_options::parse(&argv, false)?;
    crate::apply_render_env(parsed.env);
    let mut cp = Checkpoint::open(Path::new(&parsed.args[2]))?;
    p_image_oss_metal::lora::attach(&mut cp, &parsed.loras)?;
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut input = stdin.lock();
    let mut output = stdout.lock();
    objc::rc::autoreleasepool(|| -> Result<()> {
        let gpu = Runtime::new()?;
        // At most two distinct raw contexts (positive/negative). Exact bit
        // comparison avoids accidental cache hits; the model/LoRAs are fixed.
        let mut cache: Vec<(Vec<u16>, Vec<u16>)> = Vec::new();
        let mut session = p_image_oss_metal::native_metal::DenoiseSession::new(&gpu, &cp);
        output.write_all(b"ready\n")?;
        output.flush()?;
        loop {
            let mut line = Vec::new();
            let n = (&mut input).take(4097).read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            ensure!(
                n <= 4096 && line.last() == Some(&b'\n'),
                "invalid prediction header"
            );
            let h: Header = serde_json::from_slice(&line)?;
            let (nv, nc) = h.counts()?;
            let video = read_f32(&mut input, nv)?;
            let audio = read_f32(&mut input, 128)?;
            let ctx = read_f32(&mut input, nc)?
                .into_iter()
                .map(p_image_oss_metal::native_metal::bf16)
                .collect::<Vec<_>>();
            ensure!(
                ctx.iter()
                    .all(|&v| p_image_oss_metal::native_metal::from_bf16(v).is_finite()),
                "context outside BF16 range"
            );
            objc::rc::autoreleasepool(|| -> Result<()> {
                let i = if let Some(i) = cache.iter().position(|(raw, _)| raw == &ctx) {
                    i
                } else {
                    let refined = gpu.refine_text(&cp, &ctx)?;
                    if cache.len() == 2 {
                        cache.remove(0);
                    }
                    cache.push((ctx, refined));
                    cache.len() - 1
                };
                let result = session.predict(DenoiseInput {
                    text: &cache[i].1,
                    video: &video,
                    audio: &audio,
                    height: h.height / 16,
                    width: h.width / 16,
                    resident_blocks: 0,
                    sigmas: &[h.sigma, 0.],
                })?;
                write_f32(&mut output, &result.video)?;
                write_f32(&mut output, &result.audio)?;
                output.flush()?;
                Ok(())
            })?;
        }
        eprintln!(
            "reused predictor workspaces: {}",
            session.reused_evaluations()
        );
        drop(session);
        report_allocation(&gpu, None);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validate_prediction_bounds() -> Result<()> {
        let mut h = Header {
            width: 128,
            height: 192,
            tokens: 7,
            sigma: 0.5,
        };
        assert_eq!(h.counts()?, (24 * 8 * 12, 7 * 5120));
        h.width = 129;
        assert!(h.counts().is_err());
        h.width = 128;
        h.sigma = 0.;
        assert!(h.counts().is_err());
        h.sigma = 1.;
        h.tokens = 1025;
        assert!(h.counts().is_err());
        let mut bytes = &[0, 0, 128, 127][..];
        assert!(read_f32(&mut bytes, 1).is_err());
        Ok(())
    }
}
