//! GPU and CPU regression fixtures.
use super::*;

#[cfg(all(feature = "native-gemm-tuning", target_arch = "aarch64"))]
#[test]
fn cpu_half_pack_matches_gpu_conversion() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        let mut input = (0..65536u32)
            .filter_map(|x| {
                let exp = (x >> 7) & 255;
                (exp <= 130).then_some(x as u16)
            })
            .collect::<Vec<_>>();
        input.resize(input.len().next_multiple_of(512), 0);
        let k = 512u32;
        let m = (input.len() / 512) as u32;
        let src = gpu.upload(words_as_bytes(&input))?;
        let dest = gpu.buffer(input.len() * 2)?;
        let inv = gpu.buffer(m.div_ceil(64) as usize * 4)?;
        gpu.dispatch(
            &gpu.core.half_pack,
            &[&src, &dest, &inv],
            Shape { m, n: 0, k },
            groups(m.div_ceil(64), 1),
            256,
        )?;
        let mut factors = Vec::new();
        for x in input.chunks_mut(64 * k as usize) {
            factors.push(pack_half_cpu_group(x)?);
        }
        assert_eq!(read_words(&dest), input);
        let expected =
            unsafe { std::slice::from_raw_parts(inv.contents().cast::<f32>(), factors.len()) };
        assert_eq!(expected, factors);
        Ok(())
    })
}
#[cfg(feature = "native-gemm-tuning")]
#[test]
fn group_tiles_preserve_partial_edges() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        for (m, n, k) in [(1u32, 1u32, 64u32), (67, 129, 128), (129, 67, 64)] {
            let pack = |rows: u32, offset: u32| -> Result<(Buffer, Buffer)> {
                let src = fixture(rows as usize, k as usize)
                    .into_iter()
                    .enumerate()
                    .map(|(i, x)| {
                        bf16(
                            from_bf16(x)
                                * 2f32.powi(((i / (64 * k as usize)) as u32 + offset) as i32),
                        )
                    })
                    .collect::<Vec<_>>();
                let src = gpu.upload(words_as_bytes(&src))?;
                let dst = gpu.buffer((rows * k * 2) as usize)?;
                let factors = gpu.buffer(rows.div_ceil(64) as usize * 4)?;
                gpu.dispatch(
                    &gpu.core.half_pack,
                    &[&src, &dst, &factors],
                    Shape { m: rows, n: 0, k },
                    groups(rows.div_ceil(64), 1),
                    256,
                )?;
                Ok((dst, factors))
            };
            let (a, sa) = pack(m, 0)?;
            let (b, sb) = pack(n, 1)?;
            let expected = gpu.buffer((m * n * 2) as usize)?;
            let output = gpu.buffer((m * n * 2) as usize)?;
            for (i, &(bm, bn, threads, name)) in GROUP_TILES.iter().enumerate() {
                let dst = if i == 0 { &expected } else { &output };
                gpu.dispatch(
                    &gpu.core.group_tiles[i],
                    &[&a, &b, dst, &sa, &sb],
                    Shape { m, n, k },
                    groups(n.div_ceil(bn), m.div_ceil(bm)),
                    threads,
                )?;
                if i > 0 {
                    assert_eq!(
                        read_words(&expected),
                        read_words(&output),
                        "group tile {name}, {m}x{n}x{k}"
                    );
                }
            }
        }
        Ok(())
    })
}
#[cfg(target_arch = "aarch64")]
#[test]
fn cpu_q4_expansion_matches_gpu() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        let n = 67u32;
        let k = 128u32;
        let packed = (0..n * k / 2)
            .map(|i| ((i * 137 + 29) % 256) as u8)
            .collect::<Vec<_>>();
        let scales = (0..n * k / 64)
            .map(|i| bf16((i as f32 % 19. - 9.) * 0.0037))
            .collect::<Vec<_>>();
        let biases = (0..n * k / 64)
            .map(|i| bf16((i as f32 % 23. - 11.) * 0.0029))
            .collect::<Vec<_>>();
        let p = gpu.upload(&packed)?;
        let a = gpu.upload(words_as_bytes(&scales))?;
        let b = gpu.upload(words_as_bytes(&biases))?;
        let out = gpu.buffer((n * k * 2) as usize)?;
        gpu.dispatch(
            &gpu.expand,
            &[&p, &a, &b, &out],
            Shape { m: 1, n, k },
            linear_groups(n * k / 8),
            128,
        )?;
        let mut cpu = vec![0u16; (n * k) as usize];
        expand_q4_cpu(
            &packed,
            words_as_bytes(&scales),
            words_as_bytes(&biases),
            &mut cpu,
        )?;
        assert_eq!(read_words(&out), cpu);
        Ok(())
    })
}
#[cfg(target_arch = "aarch64")]
#[test]
fn fused_q4_half_matches_two_pass() -> Result<()> {
    for mode in 0..7 {
        let packed = (0..1024)
            .map(|i| match mode {
                0 => 0,
                1 => 0xff,
                2 => 0x77,
                3 => 0x26,
                _ => ((i * 137 + 29) % 256) as u8,
            })
            .collect::<Vec<_>>();
        let scales = (0..32)
            .map(|i| {
                bf16(if mode == 5 {
                    0.
                } else {
                    (i as f32 % 19. - 9.) * 0.0037
                })
            })
            .collect::<Vec<_>>();
        let biases = (0..32)
            .map(|i| {
                bf16(if mode == 6 {
                    0.
                } else {
                    (i as f32 % 23. - 11.) * 0.0029
                })
            })
            .collect::<Vec<_>>();
        let mut a = vec![0u16; 2048];
        let mut b = a.clone();
        expand_q4_cpu(
            &packed,
            words_as_bytes(&scales),
            words_as_bytes(&biases),
            &mut a,
        )?;
        let sa = pack_half_cpu_group(&mut a)?;
        let sb = expand_q4_half_cpu::<false>(
            &packed,
            words_as_bytes(&scales),
            words_as_bytes(&biases),
            &mut b,
            0,
        )?;
        assert_eq!(sa.to_bits(), sb.to_bits(), "mode {mode}");
        assert_eq!(a, b, "mode {mode}");
    }
    Ok(())
}
#[cfg(target_arch = "aarch64")]
#[test]
fn direct_q4_half_tiles_preserve_every_word_and_scale() -> Result<()> {
    let k = 192usize;
    let n = 64 * k;
    let packed = (0..n / 2)
        .map(|i| ((i * 137 + 29) % 256) as u8)
        .collect::<Vec<_>>();
    let scales = (0..n / 64)
        .map(|i| bf16((i as f32 % 19. - 9.) * 0.0037))
        .collect::<Vec<_>>();
    let biases = (0..n / 64)
        .map(|i| bf16((i as f32 % 23. - 11.) * 0.0029))
        .collect::<Vec<_>>();
    let mut row = vec![0; n];
    let mut tile = vec![0; n];
    let a = expand_q4_half_cpu::<false>(
        &packed,
        words_as_bytes(&scales),
        words_as_bytes(&biases),
        &mut row,
        k,
    )?;
    let b = expand_q4_half_cpu::<true>(
        &packed,
        words_as_bytes(&scales),
        words_as_bytes(&biases),
        &mut tile,
        k,
    )?;
    assert_eq!(a.to_bits(), b.to_bits());
    for r in 0..64 {
        for c in 0..k {
            assert_eq!(row[r * k + c], tile[(c / 8) * 512 + r * 8 + c % 8]);
        }
    }
    Ok(())
}
#[cfg(target_arch = "aarch64")]
#[test]
fn fragment_tile_local_pack_is_exact() -> Result<()> {
    let k = 192usize;
    let n = 64 * k;
    for mode in 0..4 {
        let packed = (0..n / 2)
            .map(|i| match mode {
                0 => 0,
                1 => 255,
                2 => 0x12,
                _ => ((i * 137 + 29) % 256) as u8,
            })
            .collect::<Vec<_>>();
        let scales = (0..n / 64)
            .map(|i| bf16((i as f32 % 19. - 9.) * 0.0037))
            .collect::<Vec<_>>();
        let biases = (0..n / 64)
            .map(|i| bf16((i as f32 % 23. - 11.) * 0.0029))
            .collect::<Vec<_>>();
        let (a, b) = (words_as_bytes(&scales), words_as_bytes(&biases));
        let mut scratch = vec![0; n];
        let mut old = vec![0; n];
        let mut new = vec![0; n];
        let so = expand_q4_half_cpu::<true>(&packed, a, b, &mut scratch, k)?;
        fragment_weight_cpu(&scratch, &mut old)?;
        let sn = expand_q4_fragment_tile_cpu(&packed, a, b, &mut new, k)?;
        assert_eq!(so.to_bits(), sn.to_bits());
        assert_eq!(old, new, "mode {mode}");
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "actual checkpoint, CPU-only, no Metal runtime"]
fn fragment_tile_local_pack_real() -> Result<()> {
    let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
        "P_IMAGE_TEST_CHECKPOINT",
    )?))?;
    ensure!(
        cp.format == (Format::AffineQ4 { group: 64 }),
        "G64 Q4 required"
    );
    for (name, n, k) in PROJECTIONS {
        let (n, k) = (n as usize, k as usize);
        let stem = format!("blocks.0.{name}");
        let weight = cp.view(&format!("{stem}.weight"))?;
        let scale = cp.view(&format!("{stem}.scales"))?;
        let bias = cp.view(&format!("{stem}.biases"))?;
        let (p, a, b) = (weight.data(), scale.data(), bias.data());
        let stripe = 64 * k;
        let mut scratch = vec![0; stripe];
        let mut old = vec![0; stripe];
        let mut new = vec![0; stripe];
        let mut times = [Vec::new(), Vec::new()];
        for order in [false, true, true, false, false, true, true, false] {
            let (mut t0, mut t1) = (0., 0.);
            for row in 0..n / 64 {
                let off = row * stripe;
                let end = off + stripe;
                let (p, a, b) = (
                    &p[off / 2..end / 2],
                    &a[off / 32..end / 32],
                    &b[off / 32..end / 32],
                );
                let mut baseline = || -> Result<f32> {
                    let start = Instant::now();
                    let s = expand_q4_half_cpu::<true>(p, a, b, &mut scratch, k)?;
                    fragment_weight_cpu(&scratch, &mut old)?;
                    t0 += start.elapsed().as_secs_f64();
                    Ok(s)
                };
                let mut candidate = || -> Result<f32> {
                    let start = Instant::now();
                    let s = expand_q4_fragment_tile_cpu(p, a, b, &mut new, k)?;
                    t1 += start.elapsed().as_secs_f64();
                    Ok(s)
                };
                let (s0, s1) = if order {
                    let s1 = candidate()?;
                    (baseline()?, s1)
                } else {
                    (baseline()?, candidate()?)
                };
                assert_eq!(s0.to_bits(), s1.to_bits());
                assert_eq!(old, new, "{name} stripe {row}");
            }
            times[0].push(t0 * 1000.);
            times[1].push(t1 * 1000.);
        }
        println!(
            "{}",
            serde_json::json!({"projection":name,"words":n*k,"trials_per_route":8,"baseline_ms":times[0],"tile_local_ms":times[1],"baseline_scratch_bytes":stripe*2,"tile_scratch_bytes":8192})
        );
    }
    Ok(())
}

// Read the same bounded positional weight stripes as production, without
// allocating GPU buffers or mapping the complete expanded model.
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "reads all actual Q4 DiT projections; CPU-only"]
fn fragment_tile_local_pack_all_layers_real() -> Result<()> {
    let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
        "P_IMAGE_TEST_CHECKPOINT",
    )?))?;
    ensure!(
        cp.format == (Format::AffineQ4 { group: 64 }) && cp.block_count() == 50,
        "50-block G64 checkpoint required"
    );
    let mut words = 0u64;
    let mut factors = 0u64;
    let start = Instant::now();
    for layer in 0..50 {
        for (name, n, k) in PROJECTIONS {
            let (n, k) = (n as usize, k as usize);
            let stem = format!("blocks.{layer}.{name}");
            let keys = [
                format!("{stem}.weight"),
                format!("{stem}.scales"),
                format!("{stem}.biases"),
            ];
            let stripe = 64 * k;
            let mut p = vec![0; stripe / 2];
            let mut a = vec![0; stripe / 32];
            let mut b = vec![0; stripe / 32];
            let mut scratch = vec![0; stripe];
            let mut old = vec![0; stripe];
            let mut new = vec![0; stripe];
            for row in 0..n / 64 {
                cp.read_range_into(&keys[0], row * stripe / 2, &mut p)?;
                cp.read_range_into(&keys[1], row * stripe / 32, &mut a)?;
                cp.read_range_into(&keys[2], row * stripe / 32, &mut b)?;
                let s0 = expand_q4_half_cpu::<true>(&p, &a, &b, &mut scratch, k)?;
                fragment_weight_cpu(&scratch, &mut old)?;
                let s1 = expand_q4_fragment_tile_cpu(&p, &a, &b, &mut new, k)?;
                ensure!(
                    s0.to_bits() == s1.to_bits() && old == new,
                    "{stem} stripe {row} differs"
                );
                words += stripe as u64;
                factors += 1;
            }
        }
        if (layer + 1) % 10 == 0 {
            eprintln!("checked {}/50 blocks", layer + 1);
        }
    }
    println!(
        "{}",
        serde_json::json!({"layers":50,"projections":200,"exact_words":words,"exact_scales":factors,"seconds":start.elapsed().as_secs_f64()})
    );
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "requires actual Q4 checkpoint"]
fn tiled_q4_write_order_real() -> Result<()> {
    let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
        "P_IMAGE_TEST_CHECKPOINT",
    )?))?;
    ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
    for (name, n, k) in PROJECTIONS {
        let key = format!("blocks.0.{name}");
        let n = n as usize;
        let k = k as usize;
        let packed = cp.view(&format!("{key}.weight"))?;
        let scales = cp.view(&format!("{key}.scales"))?;
        let biases = cp.view(&format!("{key}.biases"))?;
        let p = packed.data();
        let a = scales.data();
        let b = biases.data();
        let mut out = vec![0u16; n * k];
        let mut expected = None;
        let mut times = [Vec::new(), Vec::new()];
        for blocked in [false, true, true, false, false, true] {
            let mut factors = Vec::with_capacity(n / 64);
            let start = Instant::now();
            for (i, stripe) in out.chunks_mut(64 * k).enumerate() {
                let off = i * 64 * k;
                let end = off + stripe.len();
                let (p, a, b) = (
                    &p[off / 2..end / 2],
                    &a[off / 32..end / 32],
                    &b[off / 32..end / 32],
                );
                factors.push(if blocked {
                    expand_q4_half_cpu_order::<true, true>(p, a, b, stripe, k)?
                } else {
                    expand_q4_half_cpu_order::<true, false>(p, a, b, stripe, k)?
                });
            }
            times[usize::from(blocked)].push(start.elapsed().as_secs_f64() * 1000.);
            use std::hash::{Hash, Hasher};
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            out.hash(&mut hash);
            for f in factors {
                f.to_bits().hash(&mut hash);
            }
            let h = hash.finish();
            if let Some(e) = expected {
                assert_eq!(e, h, "{name}");
            } else {
                expected = Some(h);
            }
        }
        println!(
            "{}",
            serde_json::json!({"projection":name,"words":n*k,"row_order_ms":times[0],"blocked_order_ms":times[1],"hash":format!("{:016x}",expected.unwrap())})
        );
    }
    Ok(())
}

#[cfg(all(feature = "native-gemm-tuning", target_arch = "aarch64"))]
#[test]
#[ignore = "requires actual Q4 checkpoint; CPU-only weight preparation comparison"]
fn q4_cpu_pack_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
        let mut gpu = Runtime::new()?;
        let norms = [
            gpu.buffer(H as usize * 2)?,
            gpu.buffer(H as usize * 2)?,
            gpu.buffer(D as usize * 2)?,
            gpu.buffer(D as usize * 2)?,
        ];
        let weights = PROJECTIONS
            .iter()
            .map(|&(_, n, k)| gpu.buffer(n as usize * k as usize * 2))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid weights"))?;
        let scales = gpu.allocate_half_scales()?;
        let mut times = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut expected = None;
        use std::hash::{Hash, Hasher};
        for mode in [0usize, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4] {
            gpu.q4_direct = mode.saturating_sub(1) as u8;
            let start = Instant::now();
            if mode == 0 {
                gpu.refill_core_weights(&cp, "blocks.0", &norms, &weights, None, None)?;
                gpu.pack_core_half(&weights, &scales)?;
            } else {
                gpu.refill_core_weights(&cp, "blocks.0", &norms, &weights, None, Some(&scales))?;
            }
            times[mode].push(start.elapsed().as_secs_f64());
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            for w in &weights {
                read_words(w).hash(&mut hash);
            }
            for s in &scales {
                read_words(s).hash(&mut hash);
            }
            let h = hash.finish();
            if let Some(expected) = expected {
                assert_eq!(expected, h);
            } else {
                expected = Some(h);
            }
        }
        println!(
            "{}",
            serde_json::json!({"separate_seconds":times[0],"striped_seconds":times[1],"direct_seconds":times[2],"inplace_seconds":times[3],"fused_seconds":times[4],"weight_elements":PROJECTIONS.iter().map(|&(_,n,k)|n as u64*k as u64).sum::<u64>(),"hash":format!("{:016x}",expected.unwrap())})
        );
        Ok(())
    })
}
#[cfg(all(feature = "native-gemm-tuning", target_arch = "aarch64"))]
#[test]
#[ignore = "requires full local Q4 checkpoint"]
fn q4_cpu_stream_real() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
        let gpu = Runtime::new()?;
        let norms = [
            gpu.buffer(H as usize * 2)?,
            gpu.buffer(H as usize * 2)?,
            gpu.buffer(D as usize * 2)?,
            gpu.buffer(D as usize * 2)?,
        ];
        let weights = PROJECTIONS
            .iter()
            .map(|&(_, n, k)| gpu.buffer(n as usize * k as usize * 2))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid weights"))?;
        let scales = gpu.allocate_half_scales()?;
        use std::hash::{Hash, Hasher};
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        let mut times = Vec::new();
        for i in 0..cp.block_count() {
            let start = Instant::now();
            gpu.refill_core_weights(
                &cp,
                &format!("blocks.{i}"),
                &norms,
                &weights,
                None,
                Some(&scales),
            )?;
            times.push(start.elapsed().as_secs_f64());
            // Entire scales and a deterministic weight sample in every layer.
            for w in &weights {
                let data = read_words(w);
                for v in data.iter().step_by(997) {
                    v.hash(&mut hash);
                }
            }
            for s in &scales {
                read_words(s).hash(&mut hash);
            }
        }
        println!(
            "{}",
            serde_json::json!({"mode":gpu.q4_direct,"layers":times.len(),"prepare_seconds":times.iter().sum::<f64>(),"layer_seconds":times,"sample_hash":format!("{:016x}",hash.finish())})
        );
        Ok(())
    })
}
#[cfg(all(target_arch = "aarch64", not(feature = "native-gemm-tuning")))]
#[test]
fn fragment_stripes_cover_partial_final_workgroups() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        let opts = CompileOptions::new();
        opts.set_language_version(MTLLanguageVersion::V3_1);
        opts.set_fast_math_enabled(false);
        let lib = gpu
            .device
            .new_library_with_source(
                concat!("#define NATIVE_GEMM_TUNING 1\n", projection_source!()),
                &opts,
            )
            .map_err(anyhow::Error::msg)?;
        let candidates = [
            ("gemm_fragment_packed", 128),
            ("gemm_fragment_packed_stripe1", 128),
            ("gemm_fragment_packed_stripe8", 128),
            ("gemm_fragment_packed_stripe16", 128),
            ("gemm_fragment_packed_wide_n_pair", 64),
            ("gemm_fragment_packed_wide_n_walk", 64),
            ("gemm_fragment_packed_wide_n_prefetch", 64),
            ("gemm_fragment_wide_n_specialized", 64),
        ]
        .into_iter()
        .map(|(name, threads)| {
            let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
            let p = gpu
                .device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(anyhow::Error::msg)?;
            Ok((name, p, threads))
        })
        .collect::<Result<Vec<_>>>()?;
        let s = Shape {
            m: 1025,
            n: 192,
            k: 128,
        };
        let x = gpu.upload(words_as_bytes(&fixture(s.m as usize, s.k as usize)))?;
        let w = gpu.upload(words_as_bytes(&fixture(s.n as usize, s.k as usize)))?;
        let a = gpu.buffer((s.m.div_ceil(64) * 64 * s.k * 2) as usize)?;
        let sa = gpu.buffer((s.m.div_ceil(64) * 4) as usize)?;
        let tiled = gpu.buffer((s.n * s.k * 2) as usize)?;
        let sb = gpu.buffer((s.n.div_ceil(64) * 4) as usize)?;
        gpu.dispatch(
            &gpu.core.half_fragment_pack,
            &[&x, &a, &sa],
            Shape {
                m: s.m,
                n: 0,
                k: s.k,
            },
            groups(s.m.div_ceil(64), 1),
            256,
        )?;
        gpu.dispatch(
            &gpu.core.half_tile_pack,
            &[&w, &tiled, &sb],
            Shape {
                m: s.n,
                n: 0,
                k: s.k,
            },
            groups(s.n.div_ceil(64), 1),
            256,
        )?;
        let mut packed = vec![0u16; (s.n * s.k) as usize];
        fragment_weight_cpu(read_words(&tiled), &mut packed)?;
        let packed = gpu.upload(words_as_bytes(&packed))?;
        let expected = gpu.buffer((s.m * s.n * 2) as usize)?;
        let actual = gpu.buffer((s.m * s.n * 2) as usize)?;
        gpu.dispatch(
            &gpu.core.half_fragment_gemm,
            &[&a, &packed, &expected, &sa, &sb],
            s,
            groups(s.n.div_ceil(64), s.m.div_ceil(64)),
            gpu.core.fragment_threads,
        )?;
        for (name, p, threads) in candidates {
            unsafe {
                std::ptr::write_bytes(
                    actual.contents().cast::<u8>(),
                    0xff,
                    actual.length() as usize,
                );
            }
            gpu.dispatch(
                &p,
                &[&a, &packed, &actual, &sa, &sb],
                s,
                groups(s.n.div_ceil(64), s.m.div_ceil(64)),
                threads,
            )?;
            assert_eq!(read_words(&expected), read_words(&actual), "{name}");
        }
        Ok(())
    })
}
#[test]
fn half_projection_row_slices_match_original() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let mut gpu = Runtime::new()?;
        // Real 8MP token count and partial final group. Narrow synthetic
        // projection tests exact recovery arithmetic, not throughput.
        let s = Shape {
            m: 7995,
            n: 128,
            k: 128,
        };
        let x = fixture(s.m as usize, s.k as usize);
        let w = fixture(s.n as usize, s.k as usize);
        let x = gpu.upload(words_as_bytes(&x))?;
        let w = gpu.upload(words_as_bytes(&w))?;
        let a = gpu.buffer((s.m.div_ceil(64) * 64 * s.k * 2) as usize)?;
        let sa = gpu.buffer((s.m.div_ceil(64) * 4) as usize)?;
        let workspace = HalfWorkspace {
            a,
            sa,
            fragment_weight: None,
            #[cfg(feature = "native-gemm-tuning")]
            b: gpu.buffer(2)?,
            #[cfg(feature = "native-gemm-tuning")]
            sb: gpu.buffer(4)?,
        };
        let wh = gpu.buffer((s.n * s.k * 2) as usize)?;
        let sb = gpu.buffer((s.n.div_ceil(64) * 4) as usize)?;
        let full = gpu.buffer((s.m * s.n * 2) as usize)?;
        let sliced = gpu.buffer((s.m * s.n * 2) as usize)?;
        gpu.dispatch(
            &gpu.core.half_pack,
            &[&w, &wh, &sb],
            Shape {
                m: s.n,
                n: 0,
                k: s.k,
            },
            groups(s.n.div_ceil(64), 1),
            256,
        )?;
        gpu.submit(|cb| {
            gpu.encode_half_projection_slice(cb, (&x, &wh, &full), (&workspace, &sb), s, 0, false)
        })?;
        let tw = gpu.buffer((s.n * s.k * 2) as usize)?;
        let ts = gpu.buffer((s.n.div_ceil(64) * 4) as usize)?;
        gpu.dispatch(
            &gpu.core.half_tile_pack,
            &[&w, &tw, &ts],
            Shape {
                m: s.n,
                n: 0,
                k: s.k,
            },
            groups(s.n.div_ceil(64), 1),
            256,
        )?;
        assert_eq!(read_words(&sb), read_words(&ts));
        let fragment = {
            let data = read_words(&tw);
            let mut words = vec![0; data.len()];
            #[cfg(target_arch = "aarch64")]
            fragment_weight_cpu(data, &mut words)?;
            gpu.upload(words_as_bytes(&words))?
        };
        for mode in [0, 4, 5] {
            gpu.q4_direct = mode;
            let tiled = mode != 0;
            let (weights, scales) = match mode {
                5 => (&fragment, &ts),
                4 => (&tw, &ts),
                _ => (&wh, &sb),
            };
            for chunk in [512u32, 64] {
                for first in (0..s.m).step_by(chunk as usize) {
                    let sub = Shape {
                        m: (s.m - first).min(chunk),
                        ..s
                    };
                    gpu.submit(|cb| {
                        gpu.encode_half_projection_slice(
                            cb,
                            (&x, weights, &sliced),
                            (&workspace, scales),
                            sub,
                            first,
                            tiled,
                        )
                    })?;
                }
                assert_eq!(read_words(&full), read_words(&sliced), "chunk {chunk}");
            }
        }
        Ok(())
    })
}
#[test]
fn publisher_and_quantized_qkv_layouts_are_equivalent() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        let opts = CompileOptions::new();
        opts.set_language_version(MTLLanguageVersion::V3_1);
        opts.set_fast_math_enabled(false);
        let lib = gpu
            .device
            .new_library_with_source(
                concat!(
                    "#define NATIVE_GEMM_TUNING 1\n",
                    projection_source!(),
                    block_source!()
                ),
                &opts,
            )
            .map_err(anyhow::Error::msg)?;
        let f = lib
            .get_function("qkv_norm_rope_scalar")
            .map_err(anyhow::Error::msg)?;
        let baseline = gpu
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(anyhow::Error::msg)?;
        for m in [1u32, 3, 4, 9, 17] {
            let heads = 2u32;
            let interleaved = fixture(m as usize, (heads * 3 * D) as usize);
            let mut contiguous = vec![0u16; interleaved.len()];
            for t in 0..m as usize {
                for h in 0..heads as usize {
                    for qkv in 0..3 {
                        let src = ((t * heads as usize + h) * 3 + qkv) * D as usize;
                        let dst = ((t * 3 + qkv) * heads as usize + h) * D as usize;
                        contiguous[dst..dst + D as usize]
                            .copy_from_slice(&interleaved[src..src + D as usize]);
                    }
                }
            }
            let norm = gpu.upload(words_as_bytes(&vec![bf16(1.0); D as usize]))?;
            let cos = gpu.upload(words_as_bytes(&vec![bf16(0.75); (m * 96) as usize]))?;
            let sin = gpu.upload(words_as_bytes(&vec![bf16(0.5); (m * 96) as usize]))?;
            let run = |x: &[u16], stride: u32, grouped: bool| -> Result<[Vec<u16>; 3]> {
                let input = gpu.upload(words_as_bytes(x))?;
                let q = gpu.buffer((m * heads * D * 2) as usize)?;
                let k = gpu.buffer((m * heads * D * 2) as usize)?;
                let v = gpu.buffer((m * heads * D * 2) as usize)?;
                gpu.dispatch(
                    if grouped { &gpu.core.qkv } else { &baseline },
                    &[&input, &norm, &norm, &cos, &sin, &q, &k, &v],
                    Shape {
                        m,
                        n: heads,
                        k: stride,
                    },
                    groups(if grouped { m.div_ceil(4) } else { m }, heads),
                    if grouped { 128 } else { 32 },
                )?;
                Ok([
                    read_words(&q).to_vec(),
                    read_words(&k).to_vec(),
                    read_words(&v).to_vec(),
                ])
            };
            let a = run(&interleaved, D, true)?;
            let b = run(&contiguous, heads * D, true)?;
            assert_eq!(a, run(&interleaved, D, false)?);
            assert_eq!(b, run(&contiguous, heads * D, false)?);
            assert_eq!(a, b);
            for h in 0..heads as usize {
                for t in 0..m as usize {
                    let src = ((t * heads as usize + h) * 3 + 2) * D as usize;
                    let dst = (h * m as usize + t) * D as usize;
                    assert_eq!(
                        &a[2][dst..dst + D as usize],
                        &interleaved[src..src + D as usize]
                    );
                }
            }
        }
        Ok(())
    })
}

#[cfg(feature = "native-gemm-tuning")]
#[test]
fn tiled_qk_all_bf16_patterns_match_roundtrip() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        let m = 1u32;
        let heads = 512u32;
        let words = (0..=u16::MAX).collect::<Vec<_>>();
        let q = gpu.upload(words_as_bytes(&words))?;
        let k = gpu.upload(words_as_bytes(&words))?;
        let a = gpu.buffer(words.len() * 2)?;
        let b = gpu.buffer(words.len() * 2)?;
        let c = gpu.buffer(words.len() * 2)?;
        let d = gpu.buffer(words.len() * 2)?;
        let flags = gpu.buffer(heads as usize * 4)?;
        let tiles = gpu.buffer(heads as usize * 4)?;
        let sh = Shape { m, n: heads, k: D };
        gpu.dispatch(
            &gpu.core.attention_pack_checked,
            &[&q, &k, &a, &b, &flags],
            sh,
            groups(heads, 1),
            256,
        )?;
        let expected =
            unsafe { std::slice::from_raw_parts(flags.contents().cast::<u32>(), heads as usize) }
                .to_vec();
        gpu.dispatch(
            &gpu.core.attention_check_tiles,
            &[&q, &k, &tiles],
            sh,
            groups(1, heads),
            256,
        )?;
        gpu.dispatch(
            &gpu.core.attention_pack_tiles,
            &[&q, &k, &c, &d, &tiles, &flags],
            sh,
            groups(1, heads),
            256,
        )?;
        assert_eq!(
            unsafe { std::slice::from_raw_parts(flags.contents().cast::<u32>(), heads as usize) },
            expected
        );
        assert_eq!(read_words(&a), read_words(&c));
        assert_eq!(read_words(&b), read_words(&d));
        Ok(())
    })
}
#[cfg(feature = "native-gemm-tuning")]
#[test]
fn tiled_qk_checks_all_tiles_before_overwriting() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        for m in [129u32, 257, 513] {
            let heads = 4u32;
            let count = (m * D) as usize;
            let nt = (m * 32).div_ceil(4096);
            let mut q = (0..count * heads as usize)
                .map(|i| bf16((i as i32 % 31 - 15) as f32 / 16.0))
                .collect::<Vec<_>>();
            let mut k = q.iter().rev().copied().collect::<Vec<_>>();
            q[2 * count - 1] = bf16(2f32.powi(-40));
            k[3 * count - 1] = bf16(128.0);
            let qb = gpu.upload(words_as_bytes(&q))?;
            let kb = gpu.upload(words_as_bytes(&k))?;
            let a = gpu.buffer(count * heads as usize * 2)?;
            let b = gpu.buffer(count * heads as usize * 2)?;
            let flags = gpu.buffer(heads as usize * 4)?;
            let tiles = gpu.buffer((heads * nt * 4) as usize)?;
            let sh = Shape { m, n: heads, k: D };
            gpu.dispatch(
                &gpu.core.attention_pack_checked,
                &[&qb, &kb, &a, &b, &flags],
                sh,
                groups(heads, 1),
                256,
            )?;
            let expected_a = read_words(&a).to_vec();
            let expected_b = read_words(&b).to_vec();
            let expected_flags = unsafe {
                std::slice::from_raw_parts(flags.contents().cast::<u32>(), heads as usize)
            }
            .to_vec();
            assert_eq!(expected_flags, &[1, 0, 0, 1]);
            gpu.dispatch(
                &gpu.core.attention_check_tiles,
                &[&qb, &kb, &tiles],
                sh,
                groups(nt, heads),
                256,
            )?;
            gpu.dispatch(
                &gpu.core.attention_pack_tiles,
                &[&qb, &kb, &qb, &kb, &tiles, &flags],
                sh,
                groups(nt, heads),
                256,
            )?;
            assert_eq!(read_words(&qb), expected_a);
            assert_eq!(read_words(&kb), expected_b);
            assert_eq!(
                unsafe {
                    std::slice::from_raw_parts(flags.contents().cast::<u32>(), heads as usize)
                },
                expected_flags
            );
        }
        Ok(())
    })
}
#[test]
fn checked_qk_handles_precision_fallback_and_partial_tiles() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        for m in [1u32, 17, 65, 129] {
            let count = (m * D) as usize;
            let heads = 4u32;
            let mut q = (0..count * heads as usize)
                .map(|i| bf16((i as i32 % 31 - 15) as f32 / 16.0))
                .collect::<Vec<_>>();
            let mut k = q.iter().rev().copied().collect::<Vec<_>>();
            q[count] = bf16(2f32.powi(-40)); // not representable in scaled half
            k[count * 2] = bf16(128.0); // exceeds scaled FP16 range
            let v = fixture((m * heads) as usize, D as usize);
            let qb = gpu.upload(words_as_bytes(&q))?;
            let kb = gpu.upload(words_as_bytes(&k))?;
            let vb = gpu.upload(words_as_bytes(&v))?;
            let a = gpu.buffer(count * heads as usize * 2)?;
            let b = gpu.buffer(count * heads as usize * 2)?;
            let flags = gpu.buffer(heads as usize * 4)?;
            let sh = Shape { m, n: 2, k: D }; // two batches, two heads each
            gpu.dispatch(
                &gpu.core.attention_wide,
                &[&qb, &kb, &vb, &a],
                sh,
                groups(m.div_ceil(64), heads),
                256,
            )?;
            gpu.dispatch(
                &gpu.core.attention_pack_checked,
                &[&qb, &kb, &qb, &kb, &flags],
                sh,
                groups(heads, 1),
                256,
            )?;
            let got = unsafe {
                std::slice::from_raw_parts(flags.contents().cast::<u32>(), heads as usize)
            };
            assert_eq!(got, &[1, 0, 0, 1], "fallback at {m} tokens");
            for i in [1, 2] {
                assert_eq!(
                    &read_words(&qb)[i * count..(i + 1) * count],
                    &q[i * count..(i + 1) * count]
                );
                assert_eq!(
                    &read_words(&kb)[i * count..(i + 1) * count],
                    &k[i * count..(i + 1) * count]
                );
            }
            gpu.dispatch(
                &gpu.core.attention_checked,
                &[&qb, &kb, &vb, &b, &flags],
                sh,
                groups(m.div_ceil(64), heads),
                256,
            )?;
            assert_eq!(read_words(&a), read_words(&b), "attention fallback at {m}");
        }
        Ok(())
    })
}
#[test]
fn register_attention_preserves_partial_tiles_and_heads() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        if gpu
            .core
            .attention_register8
            .max_total_threads_per_threadgroup()
            < 256
        {
            return Ok(());
        }
        for m in [1u32, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129] {
            let heads = 2;
            let batches = 2;
            let count = (m * heads * batches * D) as usize;
            let q = fixture((m * heads * batches) as usize, D as usize);
            let k = q.iter().rev().copied().collect::<Vec<_>>();
            let v = q
                .iter()
                .enumerate()
                .map(|(i, &v)| bf16(from_bf16(v) * 0.5 + (i % 13) as f32 * 0.03125))
                .collect::<Vec<_>>();
            let qb = gpu.upload(words_as_bytes(&q))?;
            let kb = gpu.upload(words_as_bytes(&k))?;
            let vb = gpu.upload(words_as_bytes(&v))?;
            let a = gpu.buffer(count * 2)?;
            let b = gpu.buffer(count * 2)?;
            let shape = Shape { m, n: heads, k: D };
            gpu.dispatch(
                &gpu.core.attention_shared4,
                &[&qb, &kb, &vb, &a],
                shape,
                groups(m.div_ceil(32), heads * batches),
                128,
            )?;
            gpu.dispatch(
                &gpu.core.attention_register8,
                &[&qb, &kb, &vb, &b],
                shape,
                groups(m.div_ceil(64), heads * batches),
                256,
            )?;
            assert_eq!(
                read_words(&a),
                read_words(&b),
                "register attention mismatch at {m} tokens"
            );
            if gpu
                .core
                .attention_float_stage
                .max_total_threads_per_threadgroup()
                >= 256
            {
                gpu.dispatch(
                    &gpu.core.attention_float_stage,
                    &[&qb, &kb, &vb, &b],
                    shape,
                    groups(m.div_ceil(64), heads * batches),
                    256,
                )?;
                assert_eq!(
                    read_words(&a),
                    read_words(&b),
                    "float-stage attention mismatch at {m} tokens"
                );
            }
            if gpu.core.attention_wide.max_total_threads_per_threadgroup() >= 256 {
                gpu.dispatch(
                    &gpu.core.attention_wide,
                    &[&qb, &kb, &vb, &b],
                    shape,
                    groups(m.div_ceil(64), heads * batches),
                    256,
                )?;
                assert_eq!(
                    read_words(&a),
                    read_words(&b),
                    "wide attention mismatch at {m} tokens"
                );
            }
        }
        Ok(())
    })
}

#[test]
fn lane_attention_preserves_padded_keys_and_batches() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        let opts = CompileOptions::new();
        opts.set_language_version(MTLLanguageVersion::V3_1);
        opts.set_fast_math_enabled(false);
        let lib = gpu
            .device
            .new_library_with_source(
                concat!(
                    "#define NATIVE_GEMM_TUNING 1\n",
                    projection_source!(),
                    "\n",
                    block_source!()
                ),
                &opts,
            )
            .map_err(anyhow::Error::msg)?;
        let p = |name: &str| -> Result<ComputePipelineState> {
            let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
            gpu.device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(anyhow::Error::msg)
        };
        let pack = p("attention_pack_lane")?;
        let trials: [(ComputePipelineState, u32, u32, bool); 12] = [
            (p("attention_lane8")?, 8, 64, false),
            (p("attention_lane4")?, 4, 32, false),
            (p("attention_global_lane8")?, 8, 64, true),
            (p("attention_global_lane4")?, 4, 32, true),
            (p("attention_direct_lane8")?, 8, 64, true),
            (p("attention_direct_lane4")?, 4, 32, true),
            (p("attention_query_pair4")?, 4, 64, false),
            (p("attention_query_pair8")?, 8, 128, false),
            (p("attention_reuse_stage8")?, 8, 64, false),
            (p("attention_reuse_stage4")?, 4, 32, false),
            (p("attention_float_stage12_skip")?, 12, 96, false),
            (p("attention_float_stage16_skip")?, 16, 128, false),
        ];
        for m in [1u32, 15, 16, 17, 31, 33, 65, 129] {
            let heads = 2;
            let batches = 2;
            let n = heads * batches;
            let q = fixture((m * n) as usize, D as usize);
            let k = q.iter().rev().copied().collect::<Vec<_>>();
            let v = q
                .iter()
                .enumerate()
                .map(|(i, &v)| bf16(from_bf16(v) * 0.5 + (i % 13) as f32 * 0.03125))
                .collect::<Vec<_>>();
            let qb = gpu.upload(words_as_bytes(&q))?;
            let kb = gpu.upload(words_as_bytes(&k))?;
            let vb = gpu.upload(words_as_bytes(&v))?;
            let a = gpu.buffer((m * n * D * 2) as usize)?;
            let b = gpu.buffer((m * n * D * 2) as usize)?;
            let bytes = u64::from(m.div_ceil(16) * 16 * n * D * 2);
            let scratch = gpu.buffer((bytes * 2) as usize)?;
            let shape = Shape { m, n: heads, k: D };
            gpu.dispatch(
                &gpu.core.attention_float_stage,
                &[&qb, &kb, &vb, &a],
                shape,
                groups(m.div_ceil(64), n),
                256,
            )?;
            gpu.submit(|cb| {
                Runtime::encode_offsets(
                    cb,
                    &pack,
                    (&[&kb, &vb, &scratch, &scratch], &[0, 0, 0, bytes]),
                    shape,
                    groups((m.div_ceil(16) * 16 * 64).div_ceil(256), n),
                    256,
                )
            })?;
            for (p, g, queries, global) in &trials {
                if p.max_total_threads_per_threadgroup() < u64::from(g * 32) {
                    continue;
                }
                if *global {
                    gpu.submit(|cb| {
                        Runtime::encode_offsets(
                            cb,
                            p,
                            (&[&qb, &scratch, &scratch, &b], &[0, 0, bytes, 0]),
                            shape,
                            groups(m.div_ceil(*queries), n),
                            u64::from(g * 32),
                        )
                    })?;
                } else {
                    gpu.dispatch(
                        p,
                        &[&qb, &kb, &vb, &b],
                        shape,
                        groups(m.div_ceil(*queries), n),
                        u64::from(g * 32),
                    )?;
                }
                assert_eq!(
                    read_words(&a),
                    read_words(&b),
                    "lane attention mismatch {m}, {g}, {queries}, {global}"
                );
            }
        }
        Ok(())
    })
}

#[test]
fn online_attention_partial_tiles() -> Result<()> {
    objc::rc::autoreleasepool(|| {
        let gpu = Runtime::new()?;
        let m = 37u32;
        let q = fixture(m as usize, D as usize);
        let k = fixture(m as usize, D as usize)
            .into_iter()
            .rev()
            .collect::<Vec<_>>();
        let v = fixture(m as usize, D as usize)
            .into_iter()
            .map(|x| bf16(from_bf16(x) * 0.5))
            .collect::<Vec<_>>();
        let qb = gpu.upload(words_as_bytes(&q))?;
        let kb = gpu.upload(words_as_bytes(&k))?;
        let vb = gpu.upload(words_as_bytes(&v))?;
        let y = gpu.buffer((m * D * 2) as usize)?;
        gpu.dispatch(
            &gpu.core.attention,
            &[&qb, &kb, &vb, &y],
            Shape { m, n: 1, k: D },
            groups(m.div_ceil(8), 1),
            32,
        )?;
        let direct = read_words(&y).to_vec();
        gpu.dispatch(
            &gpu.core.attention_shared4,
            &[&qb, &kb, &vb, &y],
            Shape { m, n: 1, k: D },
            groups(m.div_ceil(32), 1),
            128,
        )?;
        // The two stable online algorithms use different key-tile
        // sizes and reduction orders, so bit equality is not required.
        // Both must meet the same independent FP64 accuracy criterion.
        let actual = read_words(&y);
        let mut max_err = 0f32;
        for r in 0..m as usize {
            let mut p = Vec::new();
            for c in 0..m as usize {
                let dot = (0..D as usize)
                    .map(|d| {
                        f64::from(from_bf16(q[r * D as usize + d]))
                            * f64::from(from_bf16(k[c * D as usize + d]))
                    })
                    .sum::<f64>();
                p.push((dot / (D as f64).sqrt()).exp());
            }
            let sum = p.iter().sum::<f64>();
            for d in 0..D as usize {
                let expected = p
                    .iter()
                    .enumerate()
                    .map(|(c, w)| w * f64::from(from_bf16(v[c * D as usize + d])))
                    .sum::<f64>()
                    / sum;
                let error = (from_bf16(actual[r * D as usize + d]) - expected as f32).abs();
                max_err = max_err.max(error);
                assert!(error < 0.001, "attention error {error} at {r},{d}");
                let direct_error = (from_bf16(direct[r * D as usize + d]) - expected as f32).abs();
                assert!(
                    direct_error < 0.001,
                    "direct attention error {direct_error} at {r},{d}"
                );
            }
        }
        eprintln!("attention max abs vs FP64: {max_err}");
        Ok(())
    })
}
