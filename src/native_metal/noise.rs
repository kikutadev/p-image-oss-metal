//! Deterministic seed handling for the native renderer. Threefry2x32
//! follows the checkpoint reference's counter layout. See MLX-LICENSE
//! for the corresponding reference implementation and erfinv polynomial.
use super::*;

fn threefry(key: [u32; 2], count: [u32; 2]) -> [u32; 2] {
    let k = [key[0], key[1], key[0] ^ key[1] ^ 0x1bd11bda];
    let mut a = count[0].wrapping_add(k[0]);
    let mut b = count[1].wrapping_add(k[1]);
    let rotations = [[13, 15, 26, 6], [17, 29, 16, 24]];
    for i in 0..5 {
        for r in rotations[i % 2] {
            a = a.wrapping_add(b);
            b = b.rotate_left(r) ^ a;
        }
        a = a.wrapping_add(k[(i + 1) % 3]);
        b = b.wrapping_add(k[(i + 2) % 3]).wrapping_add(i as u32 + 1);
    }
    [a, b]
}
fn split(state: [u32; 2]) -> ([u32; 2], [u32; 2]) {
    let a = threefry(state, [0, 2]);
    let b = threefry(state, [1, 3]);
    ([a[0], b[0]], [a[1], b[1]])
}
fn bits(key: [u32; 2], len: usize) -> Vec<u32> {
    let half = len.div_ceil(2);
    let mut out = vec![0; len];
    for i in 0..half {
        let j = i + half;
        let h = threefry(key, [i as u32, if j < len { j as u32 } else { 0 }]);
        out[i] = h[0];
        if j < len {
            out[j] = h[1];
        }
    }
    out
}

impl Runtime {
    fn normal(&self, key: [u32; 2], len: usize) -> Result<Vec<f32>> {
        ensure!(len > 0 && len <= u32::MAX as usize, "invalid random length");
        let b = bits(key, len);
        let input =
            self.upload(unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<u8>(), len * 4) })?;
        let output = self.buffer(len * 4)?;
        self.dispatch(
            &self.normal,
            &[&input, &output],
            Shape {
                m: len as u32,
                n: 0,
                k: 0,
            },
            MTLSize {
                width: (len as u64).div_ceil(128),
                height: 1,
                depth: 1,
            },
            128,
        )?;
        let values =
            unsafe { std::slice::from_raw_parts(output.contents().cast::<f32>(), len) }.to_vec();
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "nonfinite initial noise"
        );
        Ok(values)
    }
    /// P-Image-OSS initial image/audio noise, already in patch order.
    pub fn initial_noise(&self, h: u32, w: u32, seed: u64) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(
            (2..=512).contains(&h)
                && (2..=512).contains(&w)
                && h.is_multiple_of(2)
                && w.is_multiple_of(2),
            "invalid latent shape"
        );
        let (state, vkey) = split([(seed >> 32) as u32, seed as u32]);
        let (_, akey) = split(state);
        let (h, w) = (h as usize, w as usize);
        let raw = self.normal(vkey, 24 * h * w)?;
        let mut video = Vec::with_capacity(raw.len());
        for y in (0..h).step_by(2) {
            for x in (0..w).step_by(2) {
                for c in 0..24 {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            video.push(raw[(c * h + y + dy) * w + x + dx]);
                        }
                    }
                }
            }
        }
        Ok((video, self.normal(akey, 128)?))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_seed_42() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let (_, key) = split([0, 42]);
            let x = gpu.normal(key, 128)?;
            let b = x[..16].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                b,
                [
                    0x3ef45780, 0x3f2f53fb, 0xbd09b688, 0x3f814d26, 0x3eaa6abe, 0x3de220e2,
                    0xbef0d359, 0x3f6deee7, 0x3d2cab4d, 0x3f709737, 0x3fcacbe9, 0xbd960fc3,
                    0xbf81d7f5, 0xbf48ed99, 0xbf6e39e2, 0x3e349e59
                ]
            );
            Ok(())
        })
    }
}
