//! Real checkpoint residency and streaming comparisons.
use super::*;

// Exercise the all-cached scheduler at a bounded real-model prefix; no
// streaming weight set is available, so a refill would fail this test.
#[cfg(not(feature = "native-gemm-tuning"))]
#[test]
#[ignore = "requires actual Q4 checkpoint"]
fn q4_all_cached_prefix_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 5;
        let NativeFixture {
            tokens,
            x,
            rows,
            cos,
            sin,
        } = native_fixture(&gpu, &cp, &root, &prompt, 1664, 2432, 42)?;
        let embeddings = time_embedding(&cp, &SIGMAS)?;
        let layers = 8;
        let run = |count: usize| -> Result<(Vec<Vec<u16>>, Vec<f64>, f64)> {
            let start = Instant::now();
            let mods = modulation(&cp, 0, &embeddings[0])?;
            let mut b = gpu.core_block_render(
                &cp,
                BlockInput {
                    tokens,
                    x: &x,
                    rows: &rows,
                    cos: &cos,
                    sin: &sin,
                    modulation: std::array::from_fn(|i| mods[i].as_slice()),
                },
            )?;
            gpu.reserve_cached_workspace(&mut b)?;
            if count > 0 && gpu.device.recommended_working_set_size() <= 32 * (1u64 << 30) {
                ensure!(
                    gpu.cache_core_weights(&cp, &b, 50, 50).is_err(),
                    "oversized full cache should be rejected"
                );
            }
            let resident = gpu.cache_core_weights(&cp, &b, count, layers)?;
            let mut spare = if count == 0 {
                Some(gpu.spare_cpu_weights(&b)?)
            } else {
                None
            };
            let setup = start.elapsed().as_secs_f64();
            let mut outputs = Vec::new();
            let mut times = Vec::new();
            for (i, emb) in embeddings.iter().take(2).enumerate() {
                let start = Instant::now();
                if i > 0 {
                    let mods = modulation(&cp, 0, emb)?;
                    let mods = std::array::from_fn(|i| mods[i].as_slice());
                    if let Some(first) = resident.first() {
                        gpu.select_cached_core(&mut b, first, mods)?;
                    } else {
                        gpu.restart_core_block(&cp, &mut b, mods)?;
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            x.as_ptr(),
                            b.x.contents().cast::<u16>(),
                            x.len(),
                        );
                    }
                }
                gpu.run_denoise_layers(
                    &cp, &mut b, &resident, &mut None, &mut spare, &mut None, emb, layers,
                )?;
                times.push(start.elapsed().as_secs_f64());
                outputs.push(read_words(&b.output).to_vec());
            }
            Ok((outputs, times, setup))
        };
        let (a, at, asetup) = run(0)?;
        let (b, bt, bsetup) = run(layers)?;
        ensure!(a == b, "cached path changed output");
        println!(
            "{}",
            serde_json::json!({"layers":layers,"passes":2,"tokens":tokens,"exact_words":a.iter().map(Vec::len).sum::<usize>(),"stream_seconds":at,"cached_seconds":bt,"stream_setup":asetup,"cached_setup":bsetup,"recommended_bytes":gpu.device.recommended_working_set_size()})
        );
        Ok(())
    })
}

#[cfg(not(feature = "native-gemm-tuning"))]
#[test]
#[ignore = "requires installed Q4 checkpoint; run each cache count in a separate process"]
fn q4_resident_native_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
        let count: usize = std::env::var("P_IMAGE_TEST_RESIDENT")?.parse()?;
        ensure!(matches!(count, 0 | 4 | 8 | 16), "expected 0/4/8/16");
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 3;
        if std::env::var("P_IMAGE_TEST_TILE_LAYOUT").as_deref() == Ok("1") {
            gpu.q4_direct = 4;
        }
        let NativeFixture {
            tokens,
            x,
            rows,
            cos,
            sin,
        } = native_fixture(&gpu, &cp, &root, &prompt, 1664, 2432, 42)?;
        ensure!(tokens == 4039, "expected reference 4MP prompt");
        let emb = time_embedding(&cp, &SIGMAS)?;
        let start = Instant::now();
        let mods = modulation(&cp, 0, &emb[0])?;
        let mut b = gpu.core_block_render(
            &cp,
            BlockInput {
                tokens,
                x: &x,
                rows: &rows,
                cos: &cos,
                sin: &sin,
                modulation: std::array::from_fn(|i| mods[i].as_slice()),
            },
        )?;
        let resident = gpu.cache_core_weights(&cp, &b, count, 20)?;
        let mut streaming = (!resident.is_empty()).then(|| gpu.retain_streaming_weights(&b));
        let mut spare = Some(gpu.spare_cpu_weights(&b)?);
        let setup = start.elapsed().as_secs_f64();
        let mut times = Vec::new();
        let mut hashes = Vec::new();
        for (step, embedding) in emb.iter().take(2).enumerate() {
            let start = Instant::now();
            if step > 0 {
                let mods = modulation(&cp, 0, embedding)?;
                if let Some(first) = resident.first() {
                    gpu.select_cached_core(
                        &mut b,
                        first,
                        std::array::from_fn(|i| mods[i].as_slice()),
                    )?;
                } else {
                    gpu.restart_core_block(
                        &cp,
                        &mut b,
                        std::array::from_fn(|i| mods[i].as_slice()),
                    )?;
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        x.as_ptr(),
                        b.x.contents().cast::<u16>(),
                        x.len(),
                    );
                }
            }
            gpu.run_denoise_layers(
                &cp,
                &mut b,
                &resident,
                &mut streaming,
                &mut spare,
                &mut None,
                embedding,
                20,
            )?;
            times.push(start.elapsed().as_secs_f64());
            let mut hash = 0xcbf29ce484222325u64;
            for &v in read_words(&b.output) {
                for byte in v.to_le_bytes() {
                    hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                }
            }
            hashes.push(format!("{hash:016x}"));
        }
        println!(
            "{}",
            serde_json::json!({"resident_blocks":count,"tile_layout":gpu.q4_direct==4,"tokens":tokens,"layers":20,"setup_seconds":setup,"pass_seconds":times,"output_hashes":hashes,"words_per_pass":tokens as usize*H,"extra_cache_bytes":count as u64*770725376})
        );
        Ok(())
    })
}

#[cfg(feature = "native-gemm-tuning")]
#[test]
#[ignore = "requires installed Q4 checkpoint and real 4MP prompt"]
fn q4_prepared_routes_real_4mp() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let root = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?);
        let prompt = std::env::var("P_IMAGE_TEST_PROMPT")?;
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
        let mut gpu = Runtime::new()?;
        gpu.q4_cpu = true;
        gpu.half_variant = Some(9);
        gpu.q4_direct = 1;
        let NativeFixture {
            tokens,
            x,
            rows,
            cos,
            sin,
        } = native_fixture(&gpu, &cp, &root, &prompt, 1664, 2432, 42)?;
        ensure!(tokens == 4039, "expected reference 4MP prompt");
        let temb = time_embedding(&cp, &SIGMAS)?;
        let mut expected = None;
        // A/B/C/C/B/A, same input and timestep; report setup separately.
        for (mode, resident_count) in [(1, 0), (3, 0), (3, 4), (3, 4), (3, 0), (1, 0)] {
            gpu.q4_direct = mode;
            let (setup, times, outputs) = objc::rc::autoreleasepool(|| -> Result<_> {
                let start = Instant::now();
                let mods = modulation(&cp, 0, &temb[0])?;
                let mut b = gpu.core_block_render(
                    &cp,
                    BlockInput {
                        tokens,
                        x: &x,
                        rows: &rows,
                        cos: &cos,
                        sin: &sin,
                        modulation: std::array::from_fn(|i| mods[i].as_slice()),
                    },
                )?;
                let resident = gpu.cache_core_weights(&cp, &b, resident_count, 8)?;
                let mut streaming =
                    (!resident.is_empty()).then(|| gpu.retain_streaming_weights(&b));
                let mut spare = Some(gpu.spare_cpu_weights(&b)?);
                let setup = start.elapsed().as_secs_f64();
                let mut times = Vec::new();
                let mut outputs = Vec::new();
                for (step, embedding) in temb.iter().take(2).enumerate() {
                    let start = Instant::now();
                    if step > 0 {
                        let mods = modulation(&cp, 0, embedding)?;
                        if let Some(first) = resident.first() {
                            gpu.select_cached_core(
                                &mut b,
                                first,
                                std::array::from_fn(|i| mods[i].as_slice()),
                            )?;
                        } else {
                            gpu.restart_core_block(
                                &cp,
                                &mut b,
                                std::array::from_fn(|i| mods[i].as_slice()),
                            )?;
                        }
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                x.as_ptr(),
                                b.x.contents().cast::<u16>(),
                                x.len(),
                            );
                        }
                    }
                    gpu.run_denoise_layers(
                        &cp,
                        &mut b,
                        &resident,
                        &mut streaming,
                        &mut spare,
                        &mut None,
                        embedding,
                        8,
                    )?;
                    times.push(start.elapsed().as_secs_f64());
                    outputs.push(read_words(&b.output).to_vec());
                }
                Ok((setup, times, outputs))
            })?;
            if let Some(expected) = &expected {
                assert_eq!(expected, &outputs, "mode {mode}, resident {resident_count}");
            } else {
                expected = Some(outputs);
            }
            println!(
                "{}",
                serde_json::json!({"mode":mode,"resident_blocks":resident_count,"tokens":tokens,"layers":8,"setup_seconds":setup,"pass_seconds":times,"exact_elements":tokens as usize*H*2})
            );
        }
        Ok(())
    })
}
#[test]
#[ignore = "requires real 4 MP fixture and installed checkpoint"]
fn resident_real_4mp() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let p = std::path::PathBuf::from(std::env::var("P_IMAGE_NATIVE_4MP_FIXTURE")?);
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        let count = std::env::var("P_IMAGE_TEST_RESIDENT")?.parse::<usize>()?;
        ensure!((1..8).contains(&count), "test cache must hold 1..7 layers");
        let words = |name: &str| -> Result<Vec<u16>> {
            let raw = std::fs::read(p.join(format!("{name}.bf16")))?;
            ensure!(raw.len().is_multiple_of(2), "invalid fixture");
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| u16::from_le_bytes(*v))
                .collect())
        };
        let x = words("x")?;
        let cos = words("cos")?;
        let sin = words("sin")?;
        let raw = std::fs::read(p.join("rows.u32"))?;
        let rows = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect::<Vec<_>>();
        ensure!(rows.len() == 4039, "requires real 4 MP fixture");
        let temb = time_embedding(&cp, &SIGMAS)?;
        let gpu = Runtime::new()?;
        let run = |resident_count: usize| -> Result<(f64, Vec<f64>, Vec<Vec<u16>>)> {
            let start = Instant::now();
            let mods = modulation(&cp, 0, &temb[0])?;
            let mut b = gpu.core_block(
                &cp,
                0,
                BlockInput {
                    tokens: 4039,
                    x: &x,
                    rows: &rows,
                    cos: &cos,
                    sin: &sin,
                    modulation: std::array::from_fn(|i| mods[i].as_slice()),
                },
            )?;
            let resident = gpu.cache_core_weights(&cp, &b, resident_count, 8)?;
            let mut streaming = (!resident.is_empty()).then(|| gpu.retain_streaming_weights(&b));
            let mut spare = if b.uses_cpu_weights() {
                Some(gpu.spare_cpu_weights(&b)?)
            } else {
                None
            };
            let mut packed = if cp.format == (Format::AffineQ4 { group: 64 })
                && std::env::var("P_IMAGE_Q4_PREFETCH").as_deref() == Ok("1")
            {
                Some(gpu.packed_core_weights(&b)?)
            } else {
                None
            };
            let setup = start.elapsed().as_secs_f64();
            let mut times = Vec::new();
            let mut outputs = Vec::new();
            for (step, embedding) in temb.iter().enumerate().take(3) {
                let start = Instant::now();
                if step > 0 {
                    let tables = modulation(&cp, 0, embedding)?;
                    if let Some(first) = resident.first() {
                        gpu.select_cached_core(
                            &mut b,
                            first,
                            std::array::from_fn(|i| tables[i].as_slice()),
                        )?;
                    } else {
                        gpu.restart_core_block(
                            &cp,
                            &mut b,
                            std::array::from_fn(|i| tables[i].as_slice()),
                        )?;
                    }
                    // Same immutable real input for both modes, changing timestep tables.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            x.as_ptr(),
                            b.x.contents().cast::<u16>(),
                            x.len(),
                        );
                    }
                }
                gpu.run_denoise_layers(
                    &cp,
                    &mut b,
                    &resident,
                    &mut streaming,
                    &mut spare,
                    &mut packed,
                    embedding,
                    8,
                )?;
                times.push(start.elapsed().as_secs_f64());
                outputs.push(b.trace().output.to_vec());
            }
            Ok((setup, times, outputs))
        };
        let (a, at, reference) = run(0)?;
        let (b, bt, candidate) = run(count)?;
        assert_eq!(reference, candidate, "cached trajectory differs");
        println!(
            "{}",
            serde_json::json!({"format":format!("{:?}",cp.format),"tokens":4039,"layers":8,"passes":3,"resident_blocks":count,"stream_setup_seconds":a,"cache_setup_seconds":b,"stream_seconds":at,"cache_seconds":bt,"exact_elements":reference.iter().map(Vec::len).sum::<usize>(),"extra_bytes":count as u64*770725376})
        );
        Ok(())
    })
}

#[test]
#[ignore = "requires publisher checkpoint and 4 MP fixture"]
fn weight_prefetch_real_4mp() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        use std::path::PathBuf;
        let p = PathBuf::from(std::env::var("P_IMAGE_NATIVE_4MP_FIXTURE")?);
        let cp = Checkpoint::open(std::path::Path::new(
            &std::env::var("P_IMAGE_TEST_CHECKPOINT")
                .or_else(|_| std::env::var("P_IMAGE_BF16_CHECKPOINT"))?,
        ))?;
        let words = |name: &str| -> Result<Vec<u16>> {
            let raw = std::fs::read(p.join(format!("{name}.bf16")))?;
            ensure!(raw.len().is_multiple_of(2), "invalid fixture");
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| u16::from_le_bytes(*v))
                .collect())
        };
        let x = words("x")?;
        let cos = words("cos")?;
        let sin = words("sin")?;
        let mods = (0..6)
            .map(|i| words(&format!("mod-{i}")))
            .collect::<Result<Vec<_>>>()?;
        let raw = std::fs::read(p.join("rows.u32"))?;
        ensure!(raw.len().is_multiple_of(4), "invalid rows");
        let rows = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect::<Vec<_>>();
        let tokens = u32::try_from(rows.len())?;
        ensure!(
            matches!(tokens, 4039 | 7863),
            "requires real 4MP or 8MP fixture"
        );
        let temb = time_embedding(&cp, &SIGMAS)?;
        let compare_split = std::env::var("P_IMAGE_TEST_SPLIT_BLOCK").as_deref() == Ok("1");
        #[cfg(feature = "native-gemm-tuning")]
        let half_qk_mode = std::env::var("P_IMAGE_TEST_HALF_QK")
            .ok()
            .and_then(|x| x.parse::<u8>().ok())
            .unwrap_or(0);
        #[cfg(feature = "native-gemm-tuning")]
        let compare_half_qk = half_qk_mode != 0;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_half_qk = false;
        #[cfg(feature = "native-gemm-tuning")]
        let compare_groups = std::env::var("P_IMAGE_TEST_GROUP_TILES").as_deref() == Ok("1");
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_groups = false;
        #[cfg(feature = "native-gemm-tuning")]
        let compare_q4 = std::env::var("P_IMAGE_TEST_Q4_CPU")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0);
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_q4 = 0;
        #[cfg(feature = "native-gemm-tuning")]
        let compare_wide = std::env::var("P_IMAGE_TEST_WIDE_ATTENTION").as_deref() == Ok("1");
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_wide = false;
        #[cfg(feature = "native-gemm-tuning")]
        let compare_fusion = std::env::var("P_IMAGE_TEST_FUSION")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0);
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_fusion = 0;
        #[cfg(feature = "native-gemm-tuning")]
        let compare_half = std::env::var("P_IMAGE_TEST_HALF").as_deref() == Ok("1");
        #[cfg(feature = "native-gemm-tuning")]
        let compare_shapes = std::env::var("P_IMAGE_TEST_HALF_SHAPES").as_deref() == Ok("1");
        #[cfg(feature = "native-gemm-tuning")]
        let compare_ping = std::env::var("P_IMAGE_TEST_PING").as_deref() == Ok("1");
        #[cfg(feature = "native-gemm-tuning")]
        let compare_packed = std::env::var("P_IMAGE_TEST_PACKED").as_deref() == Ok("1");
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_half = false;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_shapes = false;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_ping = false;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compare_packed = false;
        #[cfg(feature = "native-gemm-tuning")]
        let mut gpu = Runtime::new()?;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let gpu = Runtime::new()?;
        #[allow(unused_mut)]
        let mut run = |candidate: bool| -> Result<(f64, Vec<u16>)> {
            #[cfg(feature = "native-gemm-tuning")]
            if compare_half {
                ensure!(
                    cp.format == Format::PublisherBf16,
                    "CPU half test needs BF16"
                );
                gpu.half_variant = candidate.then_some(9);
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_ping {
                gpu.ping_variant = candidate;
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_packed {
                gpu.packed_variant = candidate;
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_shapes {
                ensure!(
                    cp.format == Format::PublisherBf16,
                    "half shape test requires BF16"
                );
                gpu.half_variant = Some(9);
                gpu.half_shape_variant = candidate;
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_fusion != 0 {
                gpu.fusion = if candidate { compare_fusion } else { 0 };
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_wide {
                gpu.wide_attention = Some(candidate);
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_q4 != 0 {
                ensure!(
                    cp.format == (Format::AffineQ4 { group: 64 }),
                    "Q4 checkpoint required"
                );
                gpu.q4_cpu = candidate || matches!(compare_q4, 3 | 5);
                gpu.q4_direct = if compare_q4 == 5 {
                    if candidate { 2 } else { 1 }
                } else if candidate && compare_q4 >= 3 {
                    1
                } else {
                    0
                };
                gpu.half_variant =
                    ((candidate && compare_q4 >= 2) || matches!(compare_q4, 3 | 5)).then_some(9);
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_groups {
                gpu.group_variant = candidate;
                gpu.half_variant = Some(9);
            }
            #[cfg(feature = "native-gemm-tuning")]
            if compare_half_qk {
                gpu.half_qk = if candidate {
                    half_qk_mode
                } else if half_qk_mode == 3 {
                    2
                } else {
                    0
                };
                gpu.fusion = 8;
                gpu.wide_attention = Some(true);
                gpu.half_variant = Some(9);
            }
            if compare_split {
                gpu.split_blocks
                    .store(candidate, std::sync::atomic::Ordering::Relaxed);
            }
            let prefetch = compare_split
                || compare_half_qk
                || compare_groups
                || compare_q4 != 0
                || compare_wide
                || compare_fusion != 0
                || compare_shapes
                || compare_half
                || compare_ping
                || compare_packed
                || candidate;
            let mut b = gpu.core_block_render(
                &cp,
                BlockInput {
                    tokens,
                    x: &x,
                    rows: &rows,
                    cos: &cos,
                    sin: &sin,
                    modulation: std::array::from_fn(|i| mods[i].as_slice()),
                },
            )?;
            let mut spare = if prefetch && b.uses_cpu_weights() {
                Some(gpu.spare_cpu_weights(&b)?)
            } else {
                None
            };
            let mut packed = if prefetch
                && !b.uses_cpu_weights()
                && cp.format == (Format::AffineQ4 { group: 64 })
            {
                Some(gpu.packed_core_weights(&b)?)
            } else {
                None
            };
            if std::env::var_os("P_IMAGE_TEST_SINGLE").is_some() {
                println!("activation_capacity_bytes={}", b.activation_capacity());
            }
            let start = Instant::now();
            gpu.run_denoise_layers(
                &cp,
                &mut b,
                &[],
                &mut None,
                &mut spare,
                &mut packed,
                &temb[0],
                8,
            )?;
            Ok((
                start.elapsed().as_secs_f64(),
                read_words(&b.output).to_vec(),
            ))
        };
        if std::env::var_os("P_IMAGE_TEST_SINGLE").is_some() {
            use std::hash::{Hash, Hasher};
            let (seconds, out) = run(true)?;
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            out.hash(&mut hash);
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"seconds":seconds,"elements":out.len(),"output_hash":format!("{:016x}",hash.finish())})
            );
            return Ok(());
        }
        let (a, reference) = run(false)?;
        let (b, candidate) = run(true)?;
        if compare_half_qk {
            let (c, repeat) = run(true)?;
            assert!(candidate == repeat, "candidate not deterministic");
            let (d, repeat) = run(false)?;
            assert!(reference == repeat, "baseline not deterministic");
            let mut norm = 0f64;
            let mut err = 0f64;
            let mut max = 0f64;
            let mut changed = 0usize;
            for (&x, &y) in reference.iter().zip(&candidate) {
                let x1 = from_bf16(x) as f64;
                let y1 = from_bf16(y) as f64;
                ensure!(x1.is_finite() && y1.is_finite(), "nonfinite half QK block");
                norm += x1 * x1;
                let z = (x1 - y1).abs();
                err += z * z;
                max = max.max(z);
                changed += usize::from(x != y);
            }
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"half_qk_seconds":[b,c],"mode":std::env::var("P_IMAGE_TEST_HALF_QK").ok(),"elements":reference.len(),"changed":changed,"relative_l2":(err/norm).sqrt(),"max_abs":max})
            );
            return Ok(());
        }
        assert_eq!(reference, candidate, "prefetched output differs");
        let (c, repeat) = run(true)?;
        assert_eq!(reference, repeat, "prefetched repeat differs");
        let (d, repeat) = run(false)?;
        assert_eq!(reference, repeat, "serial repeat differs");
        if compare_split {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"split_seconds":[b,c],"exact_elements":reference.len()})
            );
            return Ok(());
        }
        if compare_groups {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"group_seconds":[b,c],"exact_elements":reference.len(),"both_cpu_half":true})
            );
            return Ok(());
        }
        if compare_q4 != 0 {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"cpu_seconds":[b,c],"mode":compare_q4,"exact_elements":reference.len(),"both_prefetch":true})
            );
            return Ok(());
        }
        if compare_wide {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"wide_seconds":[b,c],"exact_elements":reference.len(),"both_prefetch":true})
            );
            return Ok(());
        }
        if compare_fusion != 0 {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"fused_seconds":[b,c],"mode":compare_fusion,"exact_elements":reference.len(),"both_prefetch":true})
            );
            return Ok(());
        }
        if compare_shapes {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"shape_seconds":[b,c],"exact_elements":reference.len(),"both_cpu_half":true})
            );
            return Ok(());
        }
        if compare_packed {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"packed_seconds":[b,c],"exact_elements":reference.len(),"both_prefetch":true,"format":format!("{:?}",cp.format)})
            );
            return Ok(());
        }
        if compare_ping {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"ping_seconds":[b,c],"exact_elements":reference.len(),"both_prefetch":true,"format":format!("{:?}",cp.format)})
            );
            return Ok(());
        }
        if compare_half {
            println!(
                "{}",
                serde_json::json!({"tokens":tokens,"layers":8,"baseline_seconds":[a,d],"cpu_half_seconds":[b,c],"exact_elements":reference.len(),"both_prefetch":true})
            );
            return Ok(());
        }
        println!(
            "{}",
            serde_json::json!({"tokens":tokens,"layers":8,"serial_seconds":[a,d],"prefetch_seconds":[b,c],"exact_elements":reference.len(),"format":format!("{:?}",cp.format),"extra_bytes":if cp.format==Format::PublisherBf16 {2u64*(3*7168*5376+5376*7168+2*14336*5376+5376*14336)+2*(2*5376+2*128)} else {(3*7168*5376+5376*7168+2*14336*5376+5376*14336)*9u64/16+2*(2*5376+2*128)}})
        );
        Ok(())
    })
}
