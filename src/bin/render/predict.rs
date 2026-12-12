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
    #[serde(default)]
    context_slot: Option<usize>,
    #[serde(default)]
    context_bf16: bool,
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
        ensure!(
            self.context_slot.is_none_or(|slot| slot < 2),
            "invalid context slot"
        );
        p_image_oss_metal::native_metal::validate_sigmas(&[self.sigma, 0.])?;
        Ok((24 * (w / 16 * h / 16) as usize, self.tokens * 5120))
    }
}
fn read_f32(input: &mut impl Read, n: usize) -> Result<Vec<f32>> {
    // Initialized aligned F32 storage; read directly rather than allocate a
    // second byte vector and decode it into another full-size vector.
    let mut values = vec![0.0f32; n];
    let raw = unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), n * 4) };
    input.read_exact(raw)?;
    #[cfg(target_endian = "big")]
    for value in &mut values {
        *value = f32::from_bits(value.to_bits().swap_bytes());
    }
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "nonfinite prediction input"
    );
    Ok(values)
}

fn read_context(input: &mut impl Read, n: usize) -> Result<Vec<u16>> {
    use p_image_oss_metal::native_metal::{bf16, from_bf16};
    let mut result = Vec::with_capacity(n);
    let mut scratch = [0u8; 65536];
    while result.len() < n {
        let count = (n - result.len()).min(scratch.len() / 4);
        input.read_exact(&mut scratch[..count * 4])?;
        for raw in scratch[..count * 4].as_chunks::<4>().0 {
            let v = bf16(f32::from_le_bytes(*raw));
            ensure!(from_bf16(v).is_finite(), "context outside BF16 range");
            result.push(v);
        }
    }
    Ok(result)
}

fn read_context_bf16(input: &mut impl Read, n: usize) -> Result<Vec<u16>> {
    let mut words = vec![0u16; n];
    let raw = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), n * 2) };
    input.read_exact(raw)?;
    #[cfg(target_endian = "big")]
    for word in &mut words {
        *word = word.swap_bytes();
    }
    ensure!(
        words.iter().all(|w| w & 0x7f80 != 0x7f80),
        "context outside BF16 range"
    );
    Ok(words)
}

// Two-entry MRU: a hit keeps the current conditioning resident and evicts
// the least recently used entry instead of the oldest insertion.
fn cache_index<T: PartialEq, U>(cache: &mut Vec<(T, U)>, key: &T) -> bool {
    if let Some(i) = cache.iter().position(|(raw, _)| raw == key) {
        let entry = cache.remove(i);
        cache.insert(0, entry);
        true
    } else {
        false
    }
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
        let mut hits = 0usize;
        let mut omitted_context_bytes = 0usize;
        let mut compact_context_bytes = 0usize;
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
            let ctx = if let Some(slot) = h.context_slot {
                ensure!(
                    cache.get(slot).is_some_and(|(raw, _)| raw.len() == nc),
                    "missing or mismatched cached context"
                );
                None
            } else {
                Some(if h.context_bf16 {
                    read_context_bf16(&mut input, nc)?
                } else {
                    read_context(&mut input, nc)?
                })
            };
            objc::rc::autoreleasepool(|| -> Result<()> {
                if let Some(ctx) = ctx {
                    if h.context_bf16 {
                        compact_context_bytes += nc * 2;
                    }
                    if cache_index(&mut cache, &ctx) {
                        hits += 1;
                    } else {
                        let refined = gpu.refine_text(&cp, &ctx)?;
                        if cache.len() == 2 {
                            cache.pop();
                        }
                        cache.insert(0, (ctx, refined));
                    }
                } else {
                    let entry = cache.remove(h.context_slot.unwrap());
                    cache.insert(0, entry);
                    hits += 1;
                    omitted_context_bytes += nc * if h.context_bf16 { 2 } else { 4 };
                }
                let result = session.predict(DenoiseInput {
                    text: &cache[0].1,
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
        eprintln!(
            "refined context cache hits: {hits}; omitted context bytes: {omitted_context_bytes}"
        );
        eprintln!("compact context bytes saved: {compact_context_bytes}");
        drop(session);
        report_allocation(&gpu, None);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direct_input_and_context_chunk_boundary() -> Result<()> {
        let words = [-0.0f32, 1.0, -3.25, 0.125];
        let bytes = words
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(
            read_f32(&mut bytes.as_slice(), words.len())?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            words.map(f32::to_bits)
        );
        assert!(read_f32(&mut &bytes[..bytes.len() - 1], words.len()).is_err());
        let count = 16385;
        let raw = (0..count)
            .flat_map(|i| ((i as f32 - 8192.) / 32.).to_le_bytes())
            .collect::<Vec<_>>();
        let expected = (0..count)
            .map(|i| p_image_oss_metal::native_metal::bf16((i as f32 - 8192.) / 32.))
            .collect::<Vec<_>>();
        assert_eq!(read_context(&mut raw.as_slice(), count)?, expected);
        assert!(read_context(&mut &raw[..raw.len() - 1], count).is_err());
        for invalid in [f32::NAN, f32::INFINITY, f32::MAX] {
            assert!(read_context(&mut invalid.to_le_bytes().as_slice(), 1).is_err());
        }
        Ok(())
    }

    #[test]
    fn compact_context_matches_f32_rounding_and_rejects_invalid_words() -> Result<()> {
        let vals = [
            -0.0f32,
            0.,
            1.,
            1. + 1. / 256.,
            1. + 3. / 256.,
            -3.25,
            f32::MIN_POSITIVE,
        ];
        let wide = vals
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        let expected = read_context(&mut wide.as_slice(), vals.len())?;
        let compact = expected
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(
            read_context_bf16(&mut compact.as_slice(), vals.len())?,
            expected
        );
        assert!(read_context_bf16(&mut &compact[..compact.len() - 1], vals.len()).is_err());
        for word in [0x7f80u16, 0xff80, 0x7fc1] {
            assert!(read_context_bf16(&mut word.to_le_bytes().as_slice(), 1).is_err());
        }
        Ok(())
    }
    #[test]
    fn exact_context_cache_retains_recent_entry() {
        let mut cache = vec![(2, 20), (1, 10)];
        assert!(cache_index(&mut cache, &1));
        assert_eq!(cache, vec![(1, 10), (2, 20)]);
        assert!(!cache_index(&mut cache, &3));
        cache.pop();
        cache.insert(0, (3, 30));
        assert!(cache_index(&mut cache, &1));
        assert!(!cache_index(&mut cache, &2));
    }
    #[test]
    fn validate_prediction_bounds() -> Result<()> {
        let mut h = Header {
            width: 128,
            height: 192,
            tokens: 7,
            sigma: 0.5,
            context_slot: None,
            context_bf16: false,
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
