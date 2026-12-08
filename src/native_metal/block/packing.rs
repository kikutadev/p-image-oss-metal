//! CPU conversion and SIMD-fragment weight layout.
use super::*;

#[cfg(target_arch = "aarch64")]
pub(in crate::native_metal) fn pack_half_cpu_group(words: &mut [u16]) -> Result<f32> {
    pack_half_cpu_group_impl(words, None)
}
#[cfg(target_arch = "aarch64")]
pub(in crate::native_metal) fn pack_half_cpu_group_tiled(
    words: &mut [u16],
    scratch: &mut [u16],
    columns: usize,
) -> Result<f32> {
    ensure!(
        columns.is_multiple_of(8)
            && columns > 0
            && words.len() == 64 * columns
            && scratch.len() >= words.len(),
        "invalid decoder tile stripe"
    );
    pack_half_cpu_group_impl(words, Some((scratch, columns)))
}
#[cfg(target_arch = "aarch64")]
#[inline]
fn pack_half_cpu_group_impl(words: &mut [u16], tile: Option<(&mut [u16], usize)>) -> Result<f32> {
    use std::arch::aarch64::*;
    ensure!(
        !words.is_empty() && words.len().is_multiple_of(8),
        "invalid half packing group"
    );
    unsafe {
        let mut mx = vdupq_n_u16(0);
        let mask = vdupq_n_u16(0x7fff);
        for v in words.as_chunks::<8>().0 {
            mx = vmaxq_u16(mx, vandq_u16(vld1q_u16(v.as_ptr()), mask));
        }
        let max = vmaxvq_u16(mx);
        ensure!(max < 0x7f80, "nonfinite BF16 weight");
        let exponent = i32::from(max >> 7) - 127;
        let shift = if max == 0 {
            0
        } else {
            (14 - exponent).clamp(-32, 32)
        };
        ensure!(exponent + shift <= 14, "half packing range overflow");
        let factor = f32::from_bits(((shift + 127) as u32) << 23);
        let convert = |ptr: *const u16| {
            let x = vld1q_u16(ptr);
            let lo = vmulq_n_f32(
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(x))),
                factor,
            );
            let hi = vmulq_n_f32(
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(x))),
                factor,
            );
            let packed: uint16x8_t;
            std::arch::asm!(
                "fcvtn {out:v}.4h, {lo:v}.4s",
                "fcvtn2 {out:v}.8h, {hi:v}.4s",
                out=out(vreg) packed, lo=in(vreg)lo, hi=in(vreg)hi,
                options(nomem,nostack,preserves_flags)
            );
            packed
        };
        if let Some((scratch, k)) = tile {
            // Eight rows fill a 128-byte cache line in the destination.
            // Limit the source working set to eight rows and avoid a
            // division/modulo for every vector.
            for row_base in (0..64).step_by(8) {
                for c in (0..k).step_by(8) {
                    for r in row_base..row_base + 8 {
                        let v = convert(words.as_ptr().add(r * k + c));
                        vst1q_u16(scratch.as_mut_ptr().add(c * 64 + r * 8), v);
                    }
                }
            }
            words.copy_from_slice(&scratch[..words.len()]);
        } else {
            for v in words.as_chunks_mut::<8>().0 {
                let packed = convert(v.as_ptr());
                vst1q_u16(v.as_mut_ptr(), packed);
            }
        }
        Ok(f32::from_bits(((127 - shift) as u32) << 23))
    }
}

// Decode one G64 group using a 16-entry BF16 lookup and NEON byte
// shuffles. The lookup preserves the exact GPU affine FMA rounding.
#[cfg(target_arch = "aarch64")]
pub(super) fn expand_q4_cpu(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: &mut [u16],
) -> Result<()> {
    use std::arch::aarch64::*;
    ensure!(
        out.len().is_multiple_of(64)
            && packed.len() == out.len() / 2
            && scales.len() == out.len() / 32
            && biases.len() == scales.len(),
        "invalid Q4 CPU shape"
    );
    unsafe {
        let mask = vdupq_n_u8(15);
        let quant = [0f32, 1., 2., 3.];
        let base = vld1q_f32(quant.as_ptr());
        let round_mask = vdupq_n_u32(0x7fff);
        let one = vdupq_n_u32(1);
        for (g, dst) in out.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let a = from_bf16(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let b = from_bf16(u16::from_le_bytes([biases[g * 2], biases[g * 2 + 1]]));
            ensure!(a.is_finite() && b.is_finite(), "nonfinite Q4 group");
            let mut table = [0u16; 16];
            for i in 0..4 {
                let q = vaddq_f32(base, vdupq_n_f32((i * 4) as f32));
                let z = vfmaq_n_f32(vdupq_n_f32(b), q, a);
                let bits = vreinterpretq_u32_f32(z);
                let round = vaddq_u32(round_mask, vandq_u32(vshrq_n_u32::<16>(bits), one));
                vst1_u16(
                    table.as_mut_ptr().add(i * 4),
                    vshrn_n_u32::<16>(vaddq_u32(bits, round)),
                );
            }
            let t0 = vreinterpretq_u8_u16(vld1q_u16(table.as_ptr()));
            let t1 = vreinterpretq_u8_u16(vld1q_u16(table.as_ptr().add(8)));
            let low = vuzp1q_u8(t0, t1);
            let high = vuzp2q_u8(t0, t1);
            for j in 0..2 {
                let q = vld1q_u8(packed.as_ptr().add(g * 32 + j * 16));
                let a = vandq_u8(q, mask);
                let b = vshrq_n_u8::<4>(q);
                for (k, idx) in [vzip1q_u8(a, b), vzip2q_u8(a, b)].into_iter().enumerate() {
                    let lo = vqtbl1q_u8(low, idx);
                    let hi = vqtbl1q_u8(high, idx);
                    let ptr = dst.as_mut_ptr().add(j * 32 + k * 16).cast::<u8>();
                    vst1q_u8(ptr, vzip1q_u8(lo, hi));
                    vst1q_u8(ptr.add(16), vzip2q_u8(lo, hi));
                }
            }
        }
    }
    Ok(())
}

// Fuse Q4 decoding and FP16 packing. Determine the same BF16 maximum from
// the actual minimum/maximum nibble of each affine group (monotonic FMA
// and BF16 rounding), then convert only its 16 possible values to half.
// No expanded BF16 stripe is written or scanned by this path.
#[cfg(target_arch = "aarch64")]
pub(super) fn expand_q4_half_cpu<const TILED: bool>(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: &mut [u16],
    columns: usize,
) -> Result<f32> {
    expand_q4_half_cpu_order::<TILED, false>(packed, scales, biases, out, columns)
}

#[cfg(target_arch = "aarch64")]
pub(super) fn expand_q4_half_cpu_order<const TILED: bool, const BLOCKED: bool>(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: &mut [u16],
    columns: usize,
) -> Result<f32> {
    expand_q4_half_cpu_layout::<TILED, BLOCKED, false>(packed, scales, biases, out, columns)
}

// Emit a whole 64x64 tile in a cache-local scratch before the lane
// transpose. The existing full-stripe path remains the reference.
#[cfg(target_arch = "aarch64")]
pub(super) fn expand_q4_fragment_tile_cpu(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: &mut [u16],
    columns: usize,
) -> Result<f32> {
    expand_q4_half_cpu_layout::<true, false, true>(packed, scales, biases, out, columns)
}

#[cfg(target_arch = "aarch64")]
fn expand_q4_half_cpu_layout<const TILED: bool, const BLOCKED: bool, const FRAGMENT: bool>(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: &mut [u16],
    columns: usize,
) -> Result<f32> {
    use std::arch::aarch64::*;
    ensure!(
        !out.is_empty()
            && out.len().is_multiple_of(64)
            && packed.len() == out.len() / 2
            && scales.len() == out.len() / 32
            && biases.len() == scales.len(),
        "invalid fused Q4 shape"
    );
    ensure!(
        !TILED || (columns.is_multiple_of(64) && columns.checked_mul(64) == Some(out.len())),
        "invalid tiled stripe"
    );
    let base_ptr = out.as_mut_ptr();
    unsafe {
        let mask = vdupq_n_u8(15);
        let mut max = 0u16;
        for (g, p) in packed.as_chunks::<32>().0.iter().enumerate() {
            let a = from_bf16(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let b = from_bf16(u16::from_le_bytes([biases[g * 2], biases[g * 2 + 1]]));
            ensure!(a.is_finite() && b.is_finite(), "nonfinite Q4 group");
            // Affine FMA and BF16 rounding are monotonic in q. The
            // endpoint bound can only increase the current maximum if
            // this group contains a larger actual magnitude.
            let bound = (bf16(0f32.mul_add(a, b)) & 0x7fff).max(bf16(15f32.mul_add(a, b)) & 0x7fff);
            if bound <= max {
                continue;
            }
            let x = vld1q_u8(p.as_ptr());
            let y = vld1q_u8(p.as_ptr().add(16));
            let lx = vandq_u8(x, mask);
            let ly = vandq_u8(y, mask);
            let hx = vshrq_n_u8::<4>(x);
            let hy = vshrq_n_u8::<4>(y);
            let min_q = vminvq_u8(vminq_u8(vminq_u8(lx, ly), vminq_u8(hx, hy)));
            let max_q = vmaxvq_u8(vmaxq_u8(vmaxq_u8(lx, ly), vmaxq_u8(hx, hy)));
            max = max
                .max(bf16((min_q as f32).mul_add(a, b)) & 0x7fff)
                .max(bf16((max_q as f32).mul_add(a, b)) & 0x7fff);
        }
        ensure!(max < 0x7f80, "nonfinite BF16 weight");
        let exponent = i32::from(max >> 7) - 127;
        let shift = if max == 0 {
            0
        } else {
            (14 - exponent).clamp(-32, 32)
        };
        ensure!(exponent + shift <= 14, "half packing range overflow");
        let factor = f32::from_bits(((shift + 127) as u32) << 23);
        let base = vld1q_f32([0f32, 1., 2., 3.].as_ptr());
        let round_mask = vdupq_n_u32(0x7fff);
        let one = vdupq_n_u32(1);
        let emit = |g: usize, row: usize, col_base: usize, dest: *mut u16| {
            let a = from_bf16(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let b = from_bf16(u16::from_le_bytes([biases[g * 2], biases[g * 2 + 1]]));
            let mut table = [0u16; 16];
            for i in 0..4 {
                let q = vaddq_f32(base, vdupq_n_f32((i * 4) as f32));
                let z = vfmaq_n_f32(vdupq_n_f32(b), q, a);
                let bits = vreinterpretq_u32_f32(z);
                let round = vaddq_u32(round_mask, vandq_u32(vshrq_n_u32::<16>(bits), one));
                let bf = vshrn_n_u32::<16>(vaddq_u32(bits, round));
                let scaled = vmulq_n_f32(vreinterpretq_f32_u32(vshll_n_u16::<16>(bf)), factor);
                let h: uint16x4_t;
                std::arch::asm!("fcvtn {out:v}.4h, {x:v}.4s",out=out(vreg)h,x=in(vreg)scaled,options(nomem,nostack,preserves_flags));
                vst1_u16(table.as_mut_ptr().add(i * 4), h);
            }
            let t0 = vreinterpretq_u8_u16(vld1q_u16(table.as_ptr()));
            let t1 = vreinterpretq_u8_u16(vld1q_u16(table.as_ptr().add(8)));
            let low = vuzp1q_u8(t0, t1);
            let high = vuzp2q_u8(t0, t1);
            for j in 0..2 {
                let q = vld1q_u8(packed.as_ptr().add(g * 32 + j * 16));
                let a = vandq_u8(q, mask);
                let b = vshrq_n_u8::<4>(q);
                for (k, idx) in [vzip1q_u8(a, b), vzip2q_u8(a, b)].into_iter().enumerate() {
                    let lo = vqtbl1q_u8(low, idx);
                    let hi = vqtbl1q_u8(high, idx);
                    if TILED {
                        let col = col_base + j * 32 + k * 16;
                        let ptr = dest.add((col / 8) * 512 + row * 8).cast::<u8>();
                        vst1q_u8(ptr, vzip1q_u8(lo, hi));
                        vst1q_u8(ptr.add(1024), vzip2q_u8(lo, hi));
                    } else {
                        let ptr = dest.add(g * 64 + j * 32 + k * 16).cast::<u8>();
                        vst1q_u8(ptr, vzip1q_u8(lo, hi));
                        vst1q_u8(ptr.add(16), vzip2q_u8(lo, hi));
                    }
                }
            }
        };
        if FRAGMENT {
            let groups_per_row = columns / 64;
            let mut tile = [0u16; 64 * 64];
            for c in 0..groups_per_row {
                for r in 0..64 {
                    emit(r * groups_per_row + c, r, 0, tile.as_mut_ptr());
                }
                fragment_weight_cpu(&tile, &mut out[c * 4096..(c + 1) * 4096])?;
            }
        } else if TILED {
            let groups_per_row = columns / 64;
            if BLOCKED {
                // Eight rows fill each 128-byte cache line of an 8-value tile.
                for first in (0..64).step_by(8) {
                    for c in 0..groups_per_row {
                        for r in first..first + 8 {
                            emit(r * groups_per_row + c, r, c * 64, base_ptr);
                        }
                    }
                }
            } else {
                for r in 0..64 {
                    for c in 0..groups_per_row {
                        emit(r * groups_per_row + c, r, c * 64, base_ptr);
                    }
                }
            }
        } else {
            for g in 0..out.len() / 64 {
                emit(g, 0, 0, base_ptr);
            }
        }
        Ok(f32::from_bits(((127 - shift) as u32) << 23))
    }
}

// Transform one 64-row K8-tiled stripe into the lane-major B operands.
// Each pair of rows is interleaved, then four pairs transpose into
// 128-bit vectors. No replication and no change to half bits.
#[cfg(target_arch = "aarch64")]
pub(super) fn fragment_weight_cpu(src: &[u16], dst: &mut [u16]) -> Result<()> {
    use std::arch::aarch64::*;
    ensure!(
        src.len() == dst.len() && src.len().is_multiple_of(512),
        "invalid fragment stripe"
    );
    unsafe {
        for (src, dst) in src
            .as_chunks::<512>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<512>().0.iter_mut())
        {
            for side in 0..2 {
                for fn_ in (0..8).step_by(2) {
                    let row = side * 8 + fn_;
                    let pairs = std::array::from_fn::<_, 4, _>(|i| {
                        let a = vld1q_u16(src.as_ptr().add((row + i * 16) * 8));
                        let b = vld1q_u16(src.as_ptr().add((row + i * 16 + 1) * 8));
                        [
                            vreinterpretq_u32_u16(vzip1q_u16(a, b)),
                            vreinterpretq_u32_u16(vzip2q_u16(a, b)),
                        ]
                    });
                    for half in 0..2 {
                        let [a, b, c, d] = pairs.map(|p| p[half]);
                        let ab0 = vzip1q_u32(a, b);
                        let ab1 = vzip2q_u32(a, b);
                        let cd0 = vzip1q_u32(c, d);
                        let cd1 = vzip2q_u32(c, d);
                        let v = [
                            vzip1q_u64(vreinterpretq_u64_u32(ab0), vreinterpretq_u64_u32(cd0)),
                            vzip2q_u64(vreinterpretq_u64_u32(ab0), vreinterpretq_u64_u32(cd0)),
                            vzip1q_u64(vreinterpretq_u64_u32(ab1), vreinterpretq_u64_u32(cd1)),
                            vzip2q_u64(vreinterpretq_u64_u32(ab1), vreinterpretq_u64_u32(cd1)),
                        ];
                        for (j, z) in v.into_iter().enumerate() {
                            let fm = half * 4 + j;
                            let lane = (fm & 4) * 4 + (fm & 3) * 2 + (fn_ & 4) * 2 + (fn_ & 2) / 2;
                            vst1q_u16(
                                dst.as_mut_ptr().add((side * 32 + lane) * 8),
                                vreinterpretq_u16_u64(z),
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
