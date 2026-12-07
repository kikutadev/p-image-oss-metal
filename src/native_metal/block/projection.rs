//! Projection preparation and dispatch, shared by complete and sliced blocks.
use super::*;

impl Runtime {
    pub fn half_workspace(&self, b: &CoreBlock) -> Result<HalfWorkspace> {
        Ok(HalfWorkspace {
            #[cfg(test)]
            fragment_weight: if self.core.fragment_pipelines.is_some() {
                Some(self.buffer((2 * F * H * 2) as usize)?)
            } else {
                None
            },
            a: self.buffer(
                ((if matches!(self.q4_direct, 4 | 5) {
                    b.tokens.div_ceil(64) * 64
                } else {
                    b.tokens
                }) * F
                    * 2) as usize,
            )?,
            #[cfg(feature = "native-gemm-tuning")]
            b: self.buffer(if b.weight_scales.is_some() {
                2
            } else {
                (2 * F * H * 2) as usize
            })?,
            sa: self.buffer(b.tokens.div_ceil(64) as usize * 4)?,
            #[cfg(feature = "native-gemm-tuning")]
            sb: self.buffer((2 * F).div_ceil(64) as usize * 4)?,
        })
    }

    pub(super) fn encode_half_projection_slice(
        &self,
        cb: &CommandBufferRef,
        operands: (&BufferRef, &BufferRef, &BufferRef),
        workspace: (&HalfWorkspace, &BufferRef),
        s: Shape,
        first: u32,
        tiled: bool,
    ) {
        debug_assert_eq!(first % 64, 0);
        let (x, w, y) = operands;
        let (workspace, sb) = workspace;
        let (a, sa) = (&workspace.a, &workspace.sa);
        if tiled && self.q4_direct == 5 {
            Self::encode_offsets(
                cb,
                &self.core.half_fragment_pack,
                (&[x, a, sa], &[u64::from(first) * u64::from(s.k) * 2, 0, 0]),
                Shape {
                    m: s.m,
                    n: 0,
                    k: s.k,
                },
                groups(s.m.div_ceil(64), 1),
                256,
            );
            let threads = self.core.fragment_threads;
            Self::encode_offsets(
                cb,
                &self.core.half_fragment_gemm,
                (
                    &[a, w, y, sa, sb],
                    &[0, 0, u64::from(first) * u64::from(s.n) * 2, 0, 0],
                ),
                s,
                groups(s.n.div_ceil(64), s.m.div_ceil(64)),
                threads,
            );
            return;
        }
        #[cfg(test)]
        if tiled && let Some([gemm, pack_a, pack_b]) = &self.core.fragment_pipelines {
            Self::encode_offsets(
                cb,
                pack_a,
                (&[x, a, sa], &[u64::from(first) * u64::from(s.k) * 2, 0, 0]),
                Shape {
                    m: s.m,
                    n: 0,
                    k: s.k,
                },
                groups(s.m.div_ceil(64), 1),
                256,
            );
            let weight: &BufferRef = {
                let weight = workspace
                    .fragment_weight
                    .as_ref()
                    .expect("fragment workspace");
                Self::encode(
                    cb,
                    pack_b,
                    &[w, weight],
                    Shape {
                        m: s.n,
                        n: 0,
                        k: s.k,
                    },
                    groups((s.n.div_ceil(64) * s.k * 8).div_ceil(128), 1),
                    128,
                );
                weight
            };
            Self::encode_offsets(
                cb,
                gemm,
                (
                    &[a, weight, y, sa, sb],
                    &[0, 0, u64::from(first) * u64::from(s.n) * 2, 0, 0],
                ),
                s,
                groups(s.n.div_ceil(64), s.m.div_ceil(64)),
                128,
            );
            return;
        }

        // Only the input and destination are offset. Scratch is local to
        // this slice, including its per-64-row scale indices.
        Self::encode_offsets(
            cb,
            if tiled {
                &self.core.half_tile_pack
            } else {
                &self.core.half_pack
            },
            (&[x, a, sa], &[u64::from(first) * u64::from(s.k) * 2, 0, 0]),
            Shape {
                m: s.m,
                n: 0,
                k: s.k,
            },
            groups(s.m.div_ceil(64), 1),
            256,
        );
        let (bm, bn, threads) = (64, 64, 128);
        #[cfg(test)]
        let (bm, bn, threads) = if tiled {
            self.core.half_tile_geometry
        } else {
            (bm, bn, threads)
        };
        let pipeline = if tiled {
            &self.core.half_tile_gemm
        } else {
            &self.core.cpu_half_gemm
        };
        #[cfg(test)]
        let pipeline = if tiled && s.k == H && (s.n == 3 * A || s.n == 2 * F) {
            self.core.half_tile_targeted.as_ref().unwrap_or(pipeline)
        } else {
            pipeline
        };
        Self::encode_offsets(
            cb,
            pipeline,
            (
                &[a, w, y, sa, sb],
                &[0, 0, u64::from(first) * u64::from(s.n) * 2, 0, 0],
            ),
            s,
            groups(s.n.div_ceil(bn), s.m.div_ceil(bm)),
            threads,
        );
    }

    // Row slices retain the original scale groups and reduction order.
    // The caller owns the input, output and workspace for the submission.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_core_projection(
        &self,
        cb: &CommandBufferRef,
        b: &CoreBlock,
        operands: (&BufferRef, &BufferRef, &BufferRef),
        s: Shape,
        half: Option<(&HalfWorkspace, usize)>,
        tile: usize,
        tiled: bool,
        row_slice: Option<(u32, u32)>,
    ) {
        let (x, w, y) = operands;
        let Shape { m, n, k } = s;
        if let Some((first, count)) = row_slice {
            // Each aligned row slice preserves the original 64-row
            // activation scaling groups and K accumulation order.
            let s = Shape { m: count, n, k };
            if let Some((h, 9)) = half {
                let index = PROJECTIONS
                    .iter()
                    .position(|&(_, a, b)| a == n && b == k)
                    .expect("projection shape");
                let scales = &b.weight_scales.as_ref().expect("CPU packed weights")[index];
                self.encode_half_projection_slice(cb, (x, w, y), (h, scales), s, first, tiled);
                return;
            }
            Self::encode_offsets(
                cb,
                &self.gemm[tile],
                (
                    &[x, w, y],
                    &[
                        u64::from(first) * u64::from(k) * 2,
                        0,
                        u64::from(first) * u64::from(n) * 2,
                    ],
                ),
                s,
                Self::gemm_groups(s, tile),
                128,
            );
            return;
        }
        if let Some((h, variant)) = half {
            if variant == 9 {
                let index = PROJECTIONS
                    .iter()
                    .position(|&(_, a, b)| a == n && b == k)
                    .expect("projection shape");
                let scales = &b.weight_scales.as_ref().expect("CPU packed weights")[index];
                if tiled {
                    self.encode_half_projection_slice(cb, (x, w, y), (h, scales), s, 0, true);
                    return;
                }
                Self::encode(
                    cb,
                    &self.core.half_pack,
                    &[x, &h.a, &h.sa],
                    Shape { m, n: 0, k },
                    groups(m.div_ceil(64), 1),
                    256,
                );
                let (pipeline, bm, bn) = (&self.core.cpu_half_gemm, 64u32, 64u32);
                #[cfg(feature = "native-gemm-tuning")]
                let (pipeline, bm, bn) = if self.half_shape_variant {
                    let variant = [13, 0, 12, 8][index];
                    let (bm, bn, _) = HALF_SHAPES[variant];
                    (&self.core.half_shapes[variant], bm, bn)
                } else {
                    (pipeline, bm, bn)
                };
                let threads = 128;
                #[cfg(feature = "native-gemm-tuning")]
                let (pipeline, bm, bn, threads) = if self.group_variant {
                    let variant = [3, 0, 3, 4][index];
                    let (bm, bn, threads, _) = GROUP_TILES[variant];
                    (&self.core.group_tiles[variant], bm, bn, threads)
                } else {
                    (pipeline, bm, bn, threads)
                };
                Self::encode(
                    cb,
                    pipeline,
                    &[&h.a, w, y, &h.sa, scales],
                    s,
                    groups(n.div_ceil(bn), m.div_ceil(bm)),
                    threads,
                );
                return;
            }
            #[cfg(feature = "native-gemm-tuning")]
            {
                for (src, dest, factors, rows) in [(x, &h.a, &h.sa, m), (w, &h.b, &h.sb, n)] {
                    let sh = Shape { m: rows, n: 0, k };
                    if !(3..6).contains(&variant) {
                        Self::encode(
                            cb,
                            &self.core.half_pack,
                            &[src, dest, factors],
                            sh,
                            groups(rows.div_ceil(64), 1),
                            256,
                        );
                    } else {
                        Self::encode(
                            cb,
                            &self.core.half_scale,
                            &[src, factors],
                            sh,
                            groups(rows.div_ceil(64), 1),
                            256,
                        );
                    }
                }
                let (a, b) = if !(3..6).contains(&variant) {
                    (&*h.a, &*h.b)
                } else {
                    (x, w)
                };
                Self::encode(
                    cb,
                    &self.core.half_gemm[variant],
                    &[a, b, y, &h.sa, &h.sb],
                    s,
                    groups(n.div_ceil(64), m.div_ceil(64)),
                    128,
                );
                return;
            }
            #[cfg(not(feature = "native-gemm-tuning"))]
            unreachable!("validated CPU half variant");
        }

        #[cfg(feature = "native-gemm-tuning")]
        if self.packed_variant && m >= 2048 {
            let packed = b.packed_workspace.as_ref().expect("packed workspace");
            let (variant, bm, bn) = if n == 3 * A || n == 2 * F {
                (2, 128u32, 64u32)
            } else {
                (0, 64, 64)
            };
            Self::encode(
                cb,
                &self.core.pack_weight,
                &[w, packed],
                Shape { m: bn, n, k },
                linear_groups(n * k / 4),
                128,
            );
            Self::encode(
                cb,
                &self.core.packed_gemm[variant],
                &[x, packed, y],
                s,
                groups(n.div_ceil(bn), m.div_ceil(bm)),
                128,
            );
            return;
        }
        // Mixed policy: the large FC1 and attention output benefit
        // from a wider output tile; retain the existing FC2 tile.
        #[cfg(feature = "native-gemm-tuning")]
        let tile = if self.ping_variant && TILES[tile].3 == "gemm_ping_128_64_8" {
            if n == H && k == F {
                4
            } else if n == 2 * F || (n == H && k == A) {
                TILES
                    .iter()
                    .position(|t| t.3 == "gemm_ping_64_128_8")
                    .expect("wide ping")
            } else {
                tile
            }
        } else {
            tile
        };
        Self::encode(
            cb,
            &self.gemm[tile],
            &[x, w, y],
            s,
            Self::gemm_groups(s, tile),
            128,
        );
    }
}
