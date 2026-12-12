use super::*;
pub struct DecodedImage<P: image::Primitive = u8>
where
    image::Rgb<P>: image::Pixel<Subpixel = P>,
{
    pub rgb: image::ImageBuffer<image::Rgb<P>, Vec<P>>,
    pub seconds: f64,
    pub tiles: usize,
    pub overlap: usize,
    pub precision: &'static str,
    pub batch: usize,
}
pub(super) struct Pipelines {
    dense: ComputePipelineState,
    #[cfg(feature = "native-gemm-tuning")]
    dense_tuned: ComputePipelineState,

    half_pack: ComputePipelineState,

    half_tile_pack: ComputePipelineState,
    half_dense: [ComputePipelineState; 3],
    float: ComputePipelineState,
    short: ComputePipelineState,
    rms: ComputePipelineState,
    rope: ComputePipelineState,
    attention: ComputePipelineState,
    residual: ComputePipelineState,
    residual_to: ComputePipelineState,
    layer_norm: ComputePipelineState,
    registers: ComputePipelineState,
}
impl Pipelines {
    pub(super) fn new(p: &impl Fn(&str) -> Result<ComputePipelineState>) -> Result<Self> {
        Ok(Self {
            dense: p("dense_bf16_bias")?,
            #[cfg(feature = "native-gemm-tuning")]
            dense_tuned: p("dense_bf16_bias_s4")?,

            half_pack: p("half_pack64")?,

            half_tile_pack: p("half_pack64_tiled8")?,
            half_dense: [
                p("dense_prepared_half8")?,
                p("dense_prepared_half32")?,
                p("dense_prepared_tiled8")?,
            ],
            float: p("dense_f32_bias")?,
            short: p("dense_f32_short")?,
            rms: p("vae_rms")?,
            rope: p("vae_qkv_rope")?,
            attention: p("vae_attention")?,
            residual: p("vae_residual")?,
            residual_to: p("vae_residual_to")?,
            layer_norm: p("vae_layer_norm")?,
            registers: p("vae_registers")?,
        })
    }
}

use safetensors::tensor::Dtype as ST;
use std::path::Path;
const DIM: usize = 2048;
const HEADS: u32 = 32;
const INNER: usize = 8192;
const PATCH: usize = 16;
const BATCH: usize = 8;

struct Dense {
    w: Buffer,
    b: Buffer,
    n: usize,
    k: usize,
}
struct Layer {
    qkv: Dense,
    out: Dense,
    up: Dense,
    down: Dense,
    n1: Buffer,
    n2: Buffer,
    s1: Buffer,
    s2: Buffer,
}

struct HalfDecoderScratch {
    a: Buffer,
    scales: Buffer,
}
struct Tile {
    y: usize,
    x: usize,
}
struct TileBatch {
    x: Buffer,
    count: usize,
}
struct Scratch {
    norm: Buffer,
    qkv: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    proj: Buffer,
    up: Buffer,
    gate: Buffer,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LayerPhase {
    Full,
    Attention,
    Mlp,
}

fn retry_layer(mut run: impl FnMut(LayerPhase) -> Result<()>) -> Result<()> {
    match run(LayerPhase::Full) {
        Ok(()) => return Ok(()),
        Err(e) if is_interactivity_error(&e) => {
            eprintln!("VAE interactivity error; retrying layer in two submissions: {e:#}")
        }
        Err(e) => return Err(e),
    }
    // Every attempt rewrites the tentative output from the committed
    // input. Never replay only the MLP after its in-place residual ran.
    for (attempt, backoff) in RETRY_BACKOFF_MS.into_iter().enumerate() {
        match run(LayerPhase::Attention).and_then(|()| run(LayerPhase::Mlp)) {
            Ok(()) => return Ok(()),
            Err(e) if backoff != 0 && is_interactivity_error(&e) => {
                eprintln!(
                    "VAE interactivity error; restarting layer (retry {}/3): {e:#}",
                    attempt + 1
                );
                std::thread::sleep(std::time::Duration::from_millis(backoff));
            }
            Err(e) => return Err(e.context("VAE split layer execution exhausted")),
        }
    }
    unreachable!()
}

fn groups(x: usize, y: usize) -> MTLSize {
    MTLSize {
        width: x as u64,
        height: y as u64,
        depth: 1,
    }
}
fn linear(n: usize) -> MTLSize {
    groups(n.div_ceil(128), 1)
}
fn shape(m: usize, n: usize, k: usize) -> Shape {
    Shape {
        m: m as u32,
        n: n as u32,
        k: k as u32,
    }
}
fn fbytes(x: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}
fn fwords(b: &Buffer) -> &[f32] {
    unsafe { std::slice::from_raw_parts(b.contents().cast(), b.length() as usize / 4) }
}
// Decoder emits planar 16x16 RGB patches. Walk each patch's three
// contiguous planes instead of re-indexing the projection for every pixel.
fn unpack_tile(patches: &[f32], th: usize, tw: usize) -> Result<Vec<f32>> {
    let lw = tw / PATCH;
    let mut tile = vec![0f32; th * tw * 3];
    let mut finite = true;
    for (py, patch_row) in patches.chunks_exact(lw * 768).enumerate() {
        for (px, patch) in patch_row.as_chunks::<768>().0.iter().enumerate() {
            let (r, rest) = patch.split_at(256);
            let (g, b) = rest.split_at(256);
            for y in 0..PATCH {
                let src = y * PATCH;
                let dst = ((py * PATCH + y) * tw + px * PATCH) * 3;
                for (x, rgb) in tile[dst..dst + PATCH * 3]
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    let i = src + x;
                    rgb.copy_from_slice(&[r[i], g[i], b[i]]);
                    finite &= r[i].is_finite() & g[i].is_finite() & b[i].is_finite();
                }
            }
        }
    }
    ensure!(finite, "nonfinite decoded tile");
    Ok(tile)
}

fn tiles(length: usize, overlap: usize) -> (Vec<usize>, Vec<usize>, usize) {
    if length <= 256 {
        return (vec![0], vec![], length);
    }
    let mut n = length.div_ceil(256);
    while 256 * n - overlap * (n - 1) < length {
        n += 1;
    }
    let mut ov = vec![overlap; n - 1];
    let extra = (256 * n - overlap * (n - 1) - length) / 16;
    for i in 0..extra {
        ov[i % (n - 1)] += 16;
    }
    let mut offsets = vec![0];
    for &o in &ov {
        offsets.push(offsets.last().unwrap() + 256 - o);
    }
    (offsets, ov, 256)
}
fn rope(h: usize, w: usize) -> (Vec<f32>, Vec<f32>) {
    let inv = [
        0x3f800000, 0x3f0ff59a, 0x3ea1e89c, 0x3e361887, 0x3dcccccd, 0x3d6655c2, 0x3d0186e3,
        0x3c91ad39,
    ]
    .map(f32::from_bits);
    let mut c = Vec::new();
    let mut s = Vec::new();
    for t in 0..h * w + 5 {
        let p = if t < h * w {
            [
                (2.0 * (0.5 / 7.0) - 1.0) as f32,
                2.0 * ((t / w) as f32 + 0.5) / h as f32 - 1.0,
                2.0 * ((t % w) as f32 + 0.5) / w as f32 - 1.0,
            ]
        } else {
            [0.; 3]
        };
        for _ in 0..2 {
            for a in p {
                for f in inv {
                    let x = (std::f32::consts::TAU * a) * f;
                    c.push(x.cos());
                    s.push(x.sin());
                }
            }
        }
    }
    (c, s)
}
fn tensor<'a>(cp: &'a Checkpoint, key: &str, shape: &[usize]) -> Result<&'a [u8]> {
    let t = cp.view(key)?;
    ensure!(
        t.dtype() == ST::BF16 && t.shape() == shape,
        "unexpected VAE tensor {key}: {:?}",
        t.shape()
    );
    Ok(t.data())
}
impl Runtime {
    // Read into exclusively owned Metal storage without faulting the
    // decoder's mapped weight pages into this process's resident set.
    fn vae_load(&self, cp: &Checkpoint, key: &str, shape: &[usize]) -> Result<Buffer> {
        let len = tensor(cp, key, shape)?.len();
        let dest = self.buffer(len)?;
        let bytes = unsafe { std::slice::from_raw_parts_mut(dest.contents().cast::<u8>(), len) };
        cp.read_into(key, bytes)?;
        Ok(dest)
    }
    fn vae_dense(&self, cp: &Checkpoint, key: &str, n: usize, k: usize) -> Result<Dense> {
        Ok(Dense {
            w: self.vae_load(cp, &format!("{key}.weight"), &[n, k])?,
            b: self.vae_load(cp, &format!("{key}.bias"), &[n])?,
            n,
            k,
        })
    }
    fn vae_layer(&self, cp: &Checkpoint, i: usize) -> Result<Layer> {
        let p = format!("decoder.transformer_blocks.{i}");
        let load = |name: &str, s: &[usize]| self.vae_load(cp, &format!("{p}.{name}"), s);
        // Interleave Q/K/V by head directly into the final buffers.
        let qkv = Dense {
            w: self.buffer(6 * DIM * DIM)?,
            b: self.buffer(6 * DIM)?,
            n: 3 * DIM,
            k: DIM,
        };
        for (j, name) in ["to_q", "to_k", "to_v"].into_iter().enumerate() {
            let w = format!("{p}.attn.{name}.weight");
            let b = format!("{p}.attn.{name}.bias");
            tensor(cp, &w, &[DIM, DIM])?;
            tensor(cp, &b, &[DIM])?;
            // Validate each tensor before reading its head-sized ranges.
            for h in 0..HEADS as usize {
                let bytes = 64 * DIM * 2;
                let wd = unsafe {
                    std::slice::from_raw_parts_mut(
                        qkv.w.contents().cast::<u8>().add((h * 3 + j) * bytes),
                        bytes,
                    )
                };
                let bd = unsafe {
                    std::slice::from_raw_parts_mut(
                        qkv.b.contents().cast::<u8>().add((h * 3 + j) * 128),
                        128,
                    )
                };
                cp.read_range_into(&w, h * bytes, wd)?;
                cp.read_range_into(&b, h * 128, bd)?;
            }
        }
        let reverse_halves = |name: &str, shape: &[usize]| -> Result<Buffer> {
            let key = format!("{p}.{name}");
            let len = tensor(cp, &key, shape)?.len();
            let dest = self.buffer(len)?;
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(dest.contents().cast::<u8>(), len) };
            let (x, y) = bytes.split_at_mut(len / 2);
            cp.read_range_into(&key, len / 2, x)?;
            cp.read_range_into(&key, 0, y)?;
            Ok(dest)
        };
        let up = Dense {
            w: reverse_halves("ff.net.0.proj.weight", &[2 * INNER, DIM])?,
            b: reverse_halves("ff.net.0.proj.bias", &[2 * INNER])?,
            n: 2 * INNER,
            k: DIM,
        };
        Ok(Layer {
            qkv,
            up,
            out: self.vae_dense(cp, &format!("{p}.attn.to_out.0"), DIM, DIM)?,
            down: self.vae_dense(cp, &format!("{p}.ff.net.2"), DIM, INNER)?,
            n1: load("norm1.weight", &[DIM])?,
            n2: load("norm2.weight", &[DIM])?,
            s1: load("scale1", &[DIM])?,
            s2: load("scale2", &[DIM])?,
        })
    }

    fn vae_half_layer(&self, layer: &mut Layer, tiled: bool) -> Result<[Buffer; 4]> {
        #[cfg(not(target_arch = "aarch64"))]
        anyhow::bail!("VAE CPU half packing requires Apple Silicon");
        #[cfg(target_arch = "aarch64")]
        {
            let mut scales = Vec::new();
            let mut tile_scratch = if tiled {
                vec![0u16; 64 * INNER]
            } else {
                Vec::new()
            };
            for d in [
                &mut layer.qkv,
                &mut layer.out,
                &mut layer.up,
                &mut layer.down,
            ] {
                let scale = self.buffer(d.n.div_ceil(64) * 4)?;
                // Fresh layer owned by this loader. No command has used it.
                let w = unsafe {
                    std::slice::from_raw_parts_mut(d.w.contents().cast::<u16>(), d.n * d.k)
                };
                let factors = unsafe {
                    std::slice::from_raw_parts_mut(scale.contents().cast::<f32>(), d.n.div_ceil(64))
                };
                for (words, factor) in w.chunks_mut(64 * d.k).zip(factors) {
                    *factor = if tiled {
                        super::block::pack_half_cpu_group_tiled(words, &mut tile_scratch, d.k)?
                    } else {
                        super::block::pack_half_cpu_group(words)?
                    };
                }
                scales.push(scale);
            }
            scales
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid decoder scales"))
        }
    }
    fn vae_linear(
        &self,
        cb: &CommandBuffer,
        p: &ComputePipelineState,
        x: &Buffer,
        d: &Dense,
        y: &Buffer,
        m: usize,
    ) {
        Self::encode(
            cb,
            p,
            &[x, &d.w, &d.b, y],
            shape(m, d.n, d.k),
            groups(d.n.div_ceil(64), m.div_ceil(64)),
            128,
        );
    }
    /// Decode normalized, patch-ordered FP32 latents into a full resolution RGB image.
    pub fn decode_image(
        &self,
        weights: &Path,
        config: &Path,
        video: &[f32],
        h: usize,
        w: usize,
        on_layer: impl FnMut(usize),
    ) -> Result<DecodedImage> {
        self.decode_image_impl(weights, config, video, (h, w), on_layer, |_, _, _| Ok(()))
    }

    /// Share the decoder layer weights across independent image tile batches.
    /// Tile batch boundaries stay identical to single-image decoding.
    pub fn decode_images(
        &self,
        weights: &Path,
        config: &Path,
        videos: &[&[f32]],
        h: usize,
        w: usize,
        on_layer: impl FnMut(usize),
    ) -> Result<Vec<DecodedImage>> {
        self.decode_images_impl(weights, config, videos, (h, w), on_layer, |_, _, _| Ok(()))
    }

    /// Decode directly to [0,1] RGB F32, preserving the tile blend before
    /// 8-bit quantization. ComfyUI uses this path for its IMAGE socket.
    pub fn decode_images_f32(
        &self,
        weights: &Path,
        config: &Path,
        videos: &[&[f32]],
        h: usize,
        w: usize,
        on_layer: impl FnMut(usize),
    ) -> Result<Vec<DecodedImage<f32>>> {
        self.decode_images_impl(weights, config, videos, (h, w), on_layer, |_, _, _| Ok(()))
    }

    fn decode_image_impl(
        &self,
        weights: &Path,
        config: &Path,
        video: &[f32],
        (h, w): (usize, usize),
        on_layer: impl FnMut(usize),
        after_submit: impl FnMut(usize, usize, LayerPhase) -> Result<()>,
    ) -> Result<DecodedImage> {
        let mut decoded =
            self.decode_images_impl(weights, config, &[video], (h, w), on_layer, after_submit)?;
        Ok(decoded.pop().unwrap())
    }

    fn decode_images_impl<P: StitchPixel>(
        &self,
        weights: &Path,
        config: &Path,
        videos: &[&[f32]],
        (h, w): (usize, usize),
        mut on_layer: impl FnMut(usize),
        mut after_submit: impl FnMut(usize, usize, LayerPhase) -> Result<()>,
    ) -> Result<Vec<DecodedImage<P>>>
    where
        image::Rgb<P>: image::Pixel<Subpixel = P>,
    {
        ensure!(
            !videos.is_empty() && videos.len() <= 8,
            "invalid decode batch count"
        );
        ensure!(
            (2..=512).contains(&h)
                && (2..=512).contains(&w)
                && h.is_multiple_of(2)
                && w.is_multiple_of(2)
                && videos.iter().all(|v| v.len() == h * w * 24),
            "invalid latent geometry"
        );
        ensure!(
            videos
                .iter()
                .all(|video| video.iter().all(|v| v.is_finite())),
            "nonfinite latent"
        );
        ensure!(
            videos.len() == 1 || videos.len() * h * w * 256 <= 2 * 1024 * 1024,
            "VAE batch group exceeds 2 Mi pixels"
        );
        let start = Instant::now();
        let batch = match std::env::var("P_IMAGE_VAE_BATCH") {
            Ok(v) => v.parse::<usize>()?,
            Err(std::env::VarError::NotPresent) => BATCH,
            Err(e) => return Err(e.into()),
        };
        ensure!((1..=32).contains(&batch), "VAE batch must be 1..32");
        let overlap = match std::env::var("P_IMAGE_VAE_OVERLAP") {
            Ok(v) => v.parse::<usize>()?,
            Err(std::env::VarError::NotPresent) => 64,
            Err(e) => return Err(e.into()),
        };
        ensure!(
            matches!(overlap, 32 | 48 | 64),
            "VAE overlap must be 32, 48 or 64"
        );
        let prefetch = std::env::var("P_IMAGE_VAE_PREFETCH").as_deref() == Ok("1");
        let dense = &self.vae.dense;
        #[cfg(feature = "native-gemm-tuning")]
        let dense = if std::env::var("P_IMAGE_VAE_GEMM_TUNING").as_deref() == Ok("1") {
            &self.vae.dense_tuned
        } else {
            dense
        };

        let half = match std::env::var("P_IMAGE_VAE_HALF") {
            Ok(v) if v == "8" => Some(0),
            Ok(v) if v == "32" => Some(1),
            Ok(v) if v == "tiled8" => Some(2),
            Ok(v) if v == "0" => None,
            Err(std::env::VarError::NotPresent) => None,
            _ => anyhow::bail!("P_IMAGE_VAE_HALF must be 0, 8, 32 or tiled8"),
        };
        let cfg: serde_json::Value = serde_json::from_reader(std::fs::File::open(config)?)?;
        for (k, v) in [
            ("decoder_num_layers", 36),
            ("decoder_num_attention_heads", 32),
            ("decoder_attention_head_dim", 64),
            ("decoder_num_register_tokens", 4),
            ("decoder_ffn_mult", 4),
            ("latent_channels", 24),
            ("out_channels", 3),
        ] {
            ensure!(cfg[k] == v, "unsupported decoder configuration: {k}");
        }
        ensure!(
            cfg["decoder_rope_theta"] == 100. && cfg["decoder_rope_dim_ratio"] == 0.75,
            "unsupported RoPE"
        );
        let stat = |k: &str| -> Result<Vec<f32>> {
            let x: Vec<f32> = serde_json::from_value(cfg[k].clone())?;
            ensure!(
                x.len() == 24 && x.iter().all(|v| v.is_finite()),
                "invalid latent statistics"
            );
            Ok(x)
        };
        let mean = stat("latents_mean")?;
        let std = stat("latents_std")?;
        let cp = Checkpoint::open(weights)?;
        let pq = Dense {
            w: self.upload(tensor(&cp, "post_quant_conv.weight", &[24, 24, 1, 1, 1])?)?,
            b: self.upload(tensor(&cp, "post_quant_conv.bias", &[24])?)?,
            n: 24,
            k: 24,
        };
        let embed = self.vae_dense(&cp, "decoder.proj_in", DIM, 24)?;
        let reg = self.upload(tensor(&cp, "decoder.register_tokens", &[1, 4, DIM])?)?;
        let (ys, yo, th) = tiles(h * PATCH, overlap);
        let (xs, xo, tw) = tiles(w * PATCH, overlap);
        let (lh, lw) = (th / PATCH, tw / PATCH);
        let spatial = lh * lw;
        let tokens = spatial + 5;
        let tile_list = ys
            .iter()
            .flat_map(|&y| xs.iter().map(move |&x| Tile { y, x }))
            .collect::<Vec<_>>();
        let (cos, sin) = rope(lh, lw);
        let cos = self.upload(fbytes(&cos))?;
        let sin = self.upload(fbytes(&sin))?;
        let mut batches = Vec::new();
        let rows = batch.min(tile_list.len()) * tokens;
        // Uniform capacity permits a single alternate buffer to circulate
        // even through the partial final tile batch.
        let activation_bytes = rows * DIM * 4;
        // Gather real latent tile pixels in the source patch order.
        for video in videos {
            for chunk in tile_list.chunks(batch) {
                let count = chunk.len();
                let rows = count * spatial;
                let mut z = Vec::with_capacity(rows * 24);
                for tile in chunk {
                    for y in tile.y / PATCH..tile.y / PATCH + lh {
                        for x in tile.x / PATCH..tile.x / PATCH + lw {
                            let patch = (y / 2 * (w / 2) + x / 2) * 96;
                            for c in 0..24 {
                                let value = video[patch + c * 4 + (y % 2) * 2 + x % 2];
                                z.push(value * std[c] + mean[c]);
                            }
                        }
                    }
                }
                let z = self.upload(fbytes(&z))?;
                let p = self.buffer(rows * 24 * 4)?;
                let emb = self.buffer(rows * DIM * 4)?;
                let x = self.buffer(activation_bytes)?;
                self.submit(|cb| {
                    self.vae_linear(cb, &self.vae.short, &z, &pq, &p, rows);
                    self.vae_linear(cb, &self.vae.short, &p, &embed, &emb, rows);
                    Self::encode(
                        cb,
                        &self.vae.registers,
                        &[&emb, &reg, &x],
                        shape(count, spatial, DIM),
                        linear(count * tokens * DIM),
                        128,
                    );
                })?;
                batches.push(TileBatch { x, count });
            }
        }
        drop(pq);
        drop(embed);
        drop(reg);
        let mut tentative = self.buffer(activation_bytes)?;
        let alloc = |n| self.buffer(rows * n * 2);
        let s = Scratch {
            norm: alloc(DIM)?,
            qkv: alloc(3 * DIM)?,
            q: alloc(DIM)?,
            k: alloc(DIM)?,
            v: alloc(DIM)?,
            attn: alloc(DIM)?,
            proj: alloc(DIM)?,
            up: alloc(2 * INNER)?,
            gate: alloc(INNER)?,
        };

        let half_scratch = if half.is_some() {
            Some(HalfDecoderScratch {
                a: self.buffer(if half == Some(2) {
                    rows.div_ceil(64) * 64 * INNER * 2
                } else {
                    rows * INNER * 2
                })?,
                scales: self.buffer(rows.div_ceil(64) * 4)?,
            })
        } else {
            None
        };
        let load_layer = |i| -> Result<_> {
            let mut layer = self.vae_layer(&cp, i)?;

            let scales = if half.is_some() {
                Some(self.vae_half_layer(&mut layer, half == Some(2))?)
            } else {
                None
            };
            Ok((layer, scales))
        };
        let mut next = None;
        for i in 0..36 {
            let (layer, layer_scales) = match next.take() {
                Some(layer) => layer,
                None => load_layer(i)?,
            };
            let mut compute = || -> Result<()> {
                for (batch_index, b) in batches.iter_mut().enumerate() {
                    let m = b.count * tokens;
                    let hs = shape(m, DIM, 0);
                    retry_layer(|phase| {
                        self.submit(|cb| {
                            let linear_layer = |index: usize, x: &Buffer, d: &Dense, y: &Buffer| {
                                if let (Some(variant), Some(scratch), Some(scales)) =
                                    (half, &half_scratch, &layer_scales)
                                {
                                    Self::encode(
                                        cb,
                                        if variant == 2 {
                                            &self.vae.half_tile_pack
                                        } else {
                                            &self.vae.half_pack
                                        },
                                        &[x, &scratch.a, &scratch.scales],
                                        shape(m, 0, d.k),
                                        groups(m.div_ceil(64), 1),
                                        256,
                                    );
                                    Self::encode(
                                        cb,
                                        &self.vae.half_dense[variant],
                                        &[
                                            &scratch.a,
                                            &d.w,
                                            &d.b,
                                            y,
                                            &scratch.scales,
                                            &scales[index],
                                        ],
                                        shape(m, d.n, d.k),
                                        groups(d.n.div_ceil(64), m.div_ceil(64)),
                                        128,
                                    );
                                    return;
                                }
                                let _ = index;
                                self.vae_linear(cb, dense, x, d, y, m);
                            };
                            if phase != LayerPhase::Mlp {
                                Self::encode(
                                    cb,
                                    &self.vae.rms,
                                    &[&b.x, &layer.n1, &s.norm],
                                    hs,
                                    groups(m, 1),
                                    128,
                                );
                                linear_layer(0, &s.norm, &layer.qkv, &s.qkv);
                                Self::encode(
                                    cb,
                                    &self.vae.rope,
                                    &[&s.qkv, &cos, &sin, &s.q, &s.k, &s.v],
                                    shape(tokens, HEADS as usize, 0),
                                    groups(tokens, b.count * HEADS as usize),
                                    32,
                                );
                                Self::encode(
                                    cb,
                                    &self.vae.attention,
                                    &[&s.q, &s.k, &s.v, &s.attn],
                                    shape(tokens, HEADS as usize, 0),
                                    groups(tokens.div_ceil(32), b.count * HEADS as usize),
                                    128,
                                );
                                linear_layer(1, &s.attn, &layer.out, &s.proj);
                                Self::encode(
                                    cb,
                                    &self.vae.residual_to,
                                    &[&b.x, &s.proj, &layer.s1, &tentative],
                                    hs,
                                    linear(m * DIM),
                                    128,
                                );
                            }
                            if phase != LayerPhase::Attention {
                                Self::encode(
                                    cb,
                                    &self.vae.rms,
                                    &[&tentative, &layer.n2, &s.norm],
                                    hs,
                                    groups(m, 1),
                                    128,
                                );
                                linear_layer(2, &s.norm, &layer.up, &s.up);
                                Self::encode(
                                    cb,
                                    &self.swiglu,
                                    &[&s.up, &s.gate, &self.silu_table],
                                    shape(m, INNER, 0),
                                    linear(m * INNER),
                                    128,
                                );
                                linear_layer(3, &s.gate, &layer.down, &s.proj);
                                Self::encode(
                                    cb,
                                    &self.vae.residual,
                                    &[&tentative, &s.proj, &layer.s2],
                                    hs,
                                    linear(m * DIM),
                                    128,
                                );
                            }
                        })?;
                        after_submit(i, batch_index, phase)
                    })
                    .with_context(|| format!("VAE layer {} batch {}", i + 1, batch_index + 1))?;
                    std::mem::swap(&mut b.x, &mut tentative);
                }
                Ok(())
            };
            if prefetch && i + 1 < 36 {
                let load_layer = &load_layer;
                next = Some(std::thread::scope(|scope| -> Result<_> {
                    let loader =
                        scope.spawn(move || objc::rc::autoreleasepool(|| load_layer(i + 1)));
                    let result = compute();
                    let loaded = loader
                        .join()
                        .map_err(|_| anyhow::anyhow!("VAE loader panicked"))?;
                    result?;
                    loaded
                })?);
            } else {
                compute()?;
            }
            on_layer(i + 1);
        }
        drop(tentative);
        drop(s);
        drop(half_scratch);
        let head = self.vae_dense(&cp, "decoder.proj_out", 768, DIM)?;
        let nw = self.upload(tensor(&cp, "decoder.norm_out.weight", &[DIM])?)?;
        let nb = self.upload(tensor(&cp, "decoder.norm_out.bias", &[DIM])?)?;
        let normalized = self.buffer(rows * DIM * 4)?;
        let pixels = self.buffer(rows * 768 * 4)?;
        let mut decoded = Vec::with_capacity(videos.len());
        let mut batches = batches.into_iter();
        let batches_per_image = tile_list.len().div_ceil(batch);
        for _ in videos {
            let mut stitcher = Stitcher::<P>::new(&ys, &xs, &yo, &xo, th, tw, h * 16, w * 16);
            for b in batches.by_ref().take(batches_per_image) {
                let m = b.count * tokens;
                self.submit(|cb| {
                    Self::encode(
                        cb,
                        &self.vae.layer_norm,
                        &[&b.x, &nw, &nb, &normalized],
                        shape(m, DIM, 0),
                        groups(m, 1),
                        128,
                    );
                    self.vae_linear(cb, &self.vae.float, &normalized, &head, &pixels, m);
                })?;
                let p = fwords(&pixels);
                for i in 0..b.count {
                    let start = i * tokens * 768;
                    let t = unpack_tile(&p[start..start + spatial * 768], th, tw)?;
                    stitcher.push(t)?;
                }
            }
            let rgb = stitcher.finish()?;
            decoded.push(DecodedImage {
                rgb,
                seconds: start.elapsed().as_secs_f64(),
                tiles: tile_list.len(),
                overlap,
                batch,
                precision: match half {
                    Some(0) => "half8",
                    Some(1) => "half32",
                    Some(2) => "tiled8",
                    _ => "bf16",
                },
            });
        }
        ensure!(batches.next().is_none(), "unused tile batch");
        let seconds = start.elapsed().as_secs_f64();
        for item in &mut decoded {
            item.seconds = seconds;
        }
        Ok(decoded)
    }
}

// Keep one row of raw tiles. A tile's top neighbour is the previous
// row at the same column; its left neighbour has already replaced the
// previous row in the preceding column. Match the reference's top-then-
// left blend of raw neighbours, then crop trailing overlaps. This
// bounds CPU tile storage by width rather than total image area.
trait StitchPixel: image::Primitive {
    fn from_rgb(v: f32) -> Self;
}
impl StitchPixel for u8 {
    fn from_rgb(v: f32) -> Self {
        (v * 255. + 0.5).clamp(0., 255.) as u8
    }
}
impl StitchPixel for f32 {
    fn from_rgb(v: f32) -> Self {
        v.clamp(0., 1.)
    }
}

struct Stitcher<'a, P: StitchPixel>
where
    image::Rgb<P>: image::Pixel<Subpixel = P>,
{
    ys: &'a [usize],
    xs: &'a [usize],
    yo: &'a [usize],
    xo: &'a [usize],
    th: usize,
    tw: usize,
    next: usize,
    previous: Vec<Option<Vec<f32>>>,
    rgb: image::ImageBuffer<image::Rgb<P>, Vec<P>>,
}
impl<'a, P: StitchPixel> Stitcher<'a, P>
where
    image::Rgb<P>: image::Pixel<Subpixel = P>,
{
    #[allow(clippy::too_many_arguments)]
    fn new(
        ys: &'a [usize],
        xs: &'a [usize],
        yo: &'a [usize],
        xo: &'a [usize],
        th: usize,
        tw: usize,
        h: usize,
        w: usize,
    ) -> Self {
        Self {
            ys,
            xs,
            yo,
            xo,
            th,
            tw,
            next: 0,
            previous: vec![None; xs.len()],
            rgb: image::ImageBuffer::new(w as u32, h as u32),
        }
    }
    fn push(&mut self, tile: Vec<f32>) -> Result<()> {
        ensure!(
            self.next < self.ys.len() * self.xs.len() && tile.len() == self.th * self.tw * 3,
            "invalid decoded tile"
        );
        let (i, j) = (self.next / self.xs.len(), self.next % self.xs.len());
        let (th, tw) = (self.th, self.tw);
        let bh = th - self.yo.get(i).copied().unwrap_or(0);
        let bw = tw - self.xo.get(j).copied().unwrap_or(0);
        let top = if i > 0 {
            Some(self.previous[j].as_ref().context("missing top tile")?)
        } else {
            None
        };
        let left = if j > 0 {
            Some(self.previous[j - 1].as_ref().context("missing left tile")?)
        } else {
            None
        };
        for y in 0..bh {
            for x in 0..bw {
                let mut pixel = [P::from_rgb(0.); 3];
                for c in 0..3 {
                    let mut v = tile[(y * tw + x) * 3 + c];
                    if let Some(t) = top
                        && y < self.yo[i - 1]
                    {
                        let o = self.yo[i - 1];
                        let p = y as f32 / o as f32;
                        v = t[((th - o + y) * tw + x) * 3 + c] * (1. - p) + v * p;
                    }
                    if let Some(t) = left
                        && x < self.xo[j - 1]
                    {
                        let o = self.xo[j - 1];
                        let p = x as f32 / o as f32;
                        v = t[(y * tw + tw - o + x) * 3 + c] * (1. - p) + v * p;
                    }
                    let v = v * [0.229, 0.224, 0.225][c] + [0.485, 0.456, 0.406][c];
                    ensure!(v.is_finite(), "nonfinite stitched VAE pixel");
                    pixel[c] = P::from_rgb(v);
                }
                self.rgb.put_pixel(
                    (self.xs[j] + x) as u32,
                    (self.ys[i] + y) as u32,
                    image::Rgb(pixel),
                );
            }
        }
        self.previous[j] = Some(tile);
        self.next += 1;
        Ok(())
    }
    fn finish(self) -> Result<image::ImageBuffer<image::Rgb<P>, Vec<P>>> {
        ensure!(
            self.next == self.ys.len() * self.xs.len(),
            "incomplete decoded image"
        );
        Ok(self.rgb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vae_fatal_error_is_not_retried() {
        let mut calls = 0;
        let r = retry_layer(|_| {
            calls += 1;
            anyhow::bail!("GPU Hang")
        });
        assert!(r.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    #[ignore = "requires installed VAE and reference latent/PNG"]
    fn vae_transaction_real_recovery() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let root =
                std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_COMPONENTS")?).join("vae");
            let raw = std::fs::read(std::env::var("P_IMAGE_TEST_VAE_LATENT")?)?;
            ensure!(
                raw.len() == 152 * 104 * 24 * 4,
                "expected 4MP reference latent"
            );
            let video: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let reference = image::open(std::env::var("P_IMAGE_TEST_VAE_REFERENCE")?)?.to_rgb8();
            let gpu = Runtime::new()?;
            let mut phases = Vec::new();
            let decoded = gpu.decode_image_impl(
                &root.join("diffusion_pytorch_model.safetensors"),
                &root.join("config.json"),
                &video,
                (152, 104),
                |_| {},
                |layer, batch, phase| {
                    // Last, partial batch: inject after completed GPU writes,
                    // including after MLP's second residual. This is a software
                    // fault injection, not a genuine driver interruption.
                    if layer == 13 && batch == 29 {
                        phases.push(phase);
                        if phases.len() == 1 || phases.len() == 3 {
                            anyhow::bail!(
                                "injected Impacting Interactivity after completed GPU writes"
                            );
                        }
                    }
                    Ok(())
                },
            )?;
            assert_eq!(
                phases,
                [
                    LayerPhase::Full,
                    LayerPhase::Attention,
                    LayerPhase::Mlp,
                    LayerPhase::Attention,
                    LayerPhase::Mlp
                ]
            );
            assert_eq!(decoded.rgb, reference);
            println!(
                "{}",
                serde_json::json!({"decode_seconds":decoded.seconds,"tiles":decoded.tiles,"batch":decoded.batch,"precision":decoded.precision,"exact_rgb_pixels":decoded.rgb.width() as u64 * decoded.rgb.height() as u64,"injected_failures":2,"partial_final_batch":true})
            );
            Ok(())
        })
    }

    #[test]
    fn float_bias_epilogue() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let (m, n, k) = (9usize, 13usize, 24usize);
            let x = (0..m * k)
                .map(|i| (i % 11) as f32 * 0.125 - 0.5)
                .collect::<Vec<_>>();
            let w = (0..n * k)
                .map(|i| bf16((i % 7) as f32 * 0.25 - 0.75))
                .collect::<Vec<_>>();
            let b = (0..n)
                .map(|i| bf16((i % 5) as f32 * 0.125))
                .collect::<Vec<_>>();
            let weights = Dense {
                w: gpu.upload(words_as_bytes(&w))?,
                b: gpu.upload(words_as_bytes(&b))?,
                n,
                k,
            };
            let xf = gpu.upload(fbytes(&x))?;
            let y = gpu.buffer(m * n * 4)?;
            gpu.submit(|cb| gpu.vae_linear(cb, &gpu.vae.short, &xf, &weights, &y, m))?;
            let expected = (0..m * n)
                .map(|i| {
                    let (r, c) = (i / n, i % n);
                    (0..k)
                        .map(|j| x[r * k + j] * from_bf16(w[c * k + j]))
                        .sum::<f32>()
                        + from_bf16(b[c])
                })
                .collect::<Vec<_>>();
            assert_eq!(fwords(&y), expected);
            Ok(())
        })
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "requires actual VAE checkpoint"]
    fn tiled_half_prepare_real() -> Result<()> {
        let cp = Checkpoint::open(Path::new(&std::env::var("P_IMAGE_TEST_VAE")?))?;
        let mut scratch = vec![0u16; 64 * INNER];
        for (key, n, k) in [
            ("attn.to_q.weight", DIM, DIM),
            ("attn.to_out.0.weight", DIM, DIM),
            ("ff.net.0.proj.weight", 2 * INNER, DIM),
            ("ff.net.2.weight", DIM, INNER),
        ] {
            let raw = tensor(&cp, &format!("decoder.transformer_blocks.0.{key}"), &[n, k])?;
            let orig = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| u16::from_le_bytes(*v))
                .collect::<Vec<_>>();
            let mut work = orig.clone();
            let mut times = [Vec::new(), Vec::new()];
            let mut expected = None;
            for mode in [0usize, 1, 1, 0, 0, 1] {
                work.copy_from_slice(&orig);
                let mut factors = Vec::with_capacity(n / 64);
                let start = Instant::now();
                for stripe in work.chunks_mut(64 * k) {
                    factors.push(if mode == 0 {
                        super::super::block::pack_half_cpu_group(stripe)?
                    } else {
                        super::super::block::pack_half_cpu_group_tiled(stripe, &mut scratch, k)?
                    });
                }
                times[mode].push(start.elapsed().as_secs_f64() * 1000.);
                let mut hash = 0xcbf29ce484222325u64;
                for stripe in work.chunks(64 * k) {
                    for r in 0..64 {
                        for c in 0..k {
                            let v = if mode == 0 {
                                stripe[r * k + c]
                            } else {
                                stripe[(c / 8) * 512 + r * 8 + c % 8]
                            };
                            hash = (hash ^ u64::from(v)).wrapping_mul(0x100000001b3);
                        }
                    }
                }
                for f in factors {
                    hash = (hash ^ u64::from(f.to_bits())).wrapping_mul(0x100000001b3);
                }
                if let Some(e) = expected {
                    assert_eq!(e, hash, "{key}");
                } else {
                    expected = Some(hash);
                }
            }
            println!(
                "{}",
                serde_json::json!({"key":key,"words":n*k,"row_ms":times[0],"tile_ms":times[1],"hash":format!("{:016x}",expected.unwrap())})
            );
        }
        Ok(())
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn tiled_biased_half_projection_exact() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let (m, n, k) = (1044usize, 128usize, 192usize);
            let x = fixture(m, k);
            let mut w = fixture(n, k);
            let mut t = w.clone();
            let mut scratch = vec![0; 64 * k];
            let mut sa = Vec::new();
            let mut sb = Vec::new();
            for (a, b) in w.chunks_mut(64 * k).zip(t.chunks_mut(64 * k)) {
                sa.push(super::super::block::pack_half_cpu_group(a)?);
                sb.push(super::super::block::pack_half_cpu_group_tiled(
                    b,
                    &mut scratch,
                    k,
                )?);
                for r in 0..64 {
                    for c in 0..k {
                        assert_eq!(a[r * k + c], b[(c / 8) * 512 + r * 8 + c % 8]);
                    }
                }
            }
            assert_eq!(sa, sb);
            let w = gpu.upload(words_as_bytes(&w))?;
            let t = gpu.upload(words_as_bytes(&t))?;
            let scale = gpu.upload(fbytes(&sa))?;
            let bias = gpu.upload(words_as_bytes(&fixture(1, n)))?;
            let x = gpu.upload(words_as_bytes(&x))?;
            let a = gpu.buffer(m.div_ceil(64) * 64 * k * 2)?;
            let a_scale = gpu.buffer(m.div_ceil(64) * 4)?;
            let old = gpu.buffer(m * n * 2)?;
            let new = gpu.buffer(m * n * 2)?;
            for (variant, weight, out) in [(0, &w, &old), (2, &t, &new)] {
                gpu.submit(|cb| {
                    Runtime::encode(
                        cb,
                        if variant == 2 {
                            &gpu.vae.half_tile_pack
                        } else {
                            &gpu.vae.half_pack
                        },
                        &[&x, &a, &a_scale],
                        shape(m, 0, k),
                        groups(m.div_ceil(64), 1),
                        256,
                    );
                    Runtime::encode(
                        cb,
                        &gpu.vae.half_dense[variant],
                        &[&a, weight, &bias, out, &a_scale, &scale],
                        shape(m, n, k),
                        groups(n.div_ceil(64), m.div_ceil(64)),
                        128,
                    );
                })?;
            }
            assert_eq!(read_words(&old), read_words(&new));
            Ok(())
        })
    }

    #[test]
    fn independent_attention_tiles() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let m = 37usize;
            let d = 64usize;
            let b = 2usize;
            let q = fixture(m * b, d);
            let k = fixture(m * b, d).into_iter().rev().collect::<Vec<_>>();
            let v = fixture(m * b, d)
                .into_iter()
                .enumerate()
                .map(|(i, x)| bf16(from_bf16(x) * 0.25 + if i < m * d { -1.0 } else { 1.0 }))
                .collect::<Vec<_>>();
            let qb = gpu.upload(words_as_bytes(&q))?;
            let kb = gpu.upload(words_as_bytes(&k))?;
            let vb = gpu.upload(words_as_bytes(&v))?;
            let y = gpu.buffer(m * b * d * 2)?;
            gpu.dispatch(
                &gpu.vae.attention,
                &[&qb, &kb, &vb, &y],
                shape(m, 1, 0),
                groups(m.div_ceil(32), b),
                128,
            )?;
            let out = read_words(&y);
            for t in 0..b {
                for r in 0..m {
                    let p = (0..m)
                        .map(|c| {
                            ((0..d)
                                .map(|j| {
                                    f64::from(from_bf16(q[(t * m + r) * d + j]))
                                        * f64::from(from_bf16(k[(t * m + c) * d + j]))
                                })
                                .sum::<f64>()
                                * 0.125)
                                .exp()
                        })
                        .collect::<Vec<_>>();
                    let sum = p.iter().sum::<f64>();
                    for j in 0..d {
                        let expected = p
                            .iter()
                            .enumerate()
                            .map(|(c, w)| w * f64::from(from_bf16(v[(t * m + c) * d + j])))
                            .sum::<f64>()
                            / sum;
                        assert!(
                            (f64::from(from_bf16(out[(t * m + r) * d + j])) - expected).abs()
                                < 0.005,
                            "tile {t}, row {r}, channel {j}"
                        );
                    }
                }
            }
            Ok(())
        })
    }
    #[test]
    fn patch_major_unpack_matches_pixel_indexing() -> Result<()> {
        for (th, tw) in [(32, 48), (256, 256), (16, 256)] {
            let p: Vec<f32> = (0..th * tw * 3).map(|i| (i as f32 * 0.125).sin()).collect();
            let got = unpack_tile(&p, th, tw)?;
            let lw = tw / PATCH;
            for y in 0..th {
                for x in 0..tw {
                    for c in 0..3 {
                        assert_eq!(
                            got[(y * tw + x) * 3 + c].to_bits(),
                            p[((y / 16) * lw + x / 16) * 768 + c * 256 + (y % 16) * 16 + x % 16]
                                .to_bits()
                        );
                    }
                }
            }
            let mut p = p;
            p[0] = f32::NAN;
            assert!(unpack_tile(&p, th, tw).is_err());
        }
        Ok(())
    }
    #[test]
    #[ignore = "CPU-only 216-tile extraction timing"]
    fn patch_major_unpack_benchmark() -> Result<()> {
        const TH: usize = 256;
        const TW: usize = 256;
        let p: Vec<f32> = (0..TH * TW * 3).map(|i| (i as f32 * 0.125).sin()).collect();
        let old = |p: &[f32]| -> Result<Vec<f32>> {
            let mut t = vec![0f32; TH * TW * 3];
            for y in 0..TH {
                for x in 0..TW {
                    for c in 0..3 {
                        t[(y * TW + x) * 3 + c] = p[((y / 16) * (TW / 16) + x / 16) * 768
                            + c * 256
                            + (y % 16) * 16
                            + x % 16];
                    }
                }
            }
            ensure!(t.iter().all(|v| v.is_finite()), "nonfinite decoded tile");
            Ok(t)
        };
        assert_eq!(old(&p)?, unpack_tile(&p, TH, TW)?);
        for tiled in [false, true, true, false] {
            let start = Instant::now();
            for _ in 0..216 {
                let input = std::hint::black_box(&p);
                let t = if tiled {
                    unpack_tile(input, TH, TW)?
                } else {
                    old(input)?
                };
                std::hint::black_box(t);
            }
            println!(
                "{}",
                serde_json::json!({"patch_major":tiled,"tiles":216,"seconds":start.elapsed().as_secs_f64()})
            );
        }
        Ok(())
    }
    #[test]
    fn row_stitch_preserves_raw_neighbour_blend() -> Result<()> {
        let offsets = [0, 2];
        let overlaps = [2];
        let mut s = Stitcher::<u8>::new(&offsets, &offsets, &overlaps, &overlaps, 4, 4, 6, 6);
        for value in [0.0f32, 1.0, 2.0, 3.0] {
            s.push(vec![value; 4 * 4 * 3])?;
        }
        let rgb = s.finish()?;
        let red = |v: f32| ((v * 0.229 + 0.485) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        assert_eq!(rgb.get_pixel(0, 0).0[0], red(0.0));
        assert_eq!(rgb.get_pixel(2, 2).0[0], red(2.0));
        // Top neighbour = 1, new tile = 3, then raw left = 2.
        assert_eq!(rgb.get_pixel(3, 3).0[0], red(2.0));
        assert_eq!(rgb.get_pixel(5, 5).0[0], red(3.0));
        Ok(())
    }
    #[test]
    fn float_stitch_matches_rounded_bytes_and_preserves_precision() -> Result<()> {
        let offsets = [0, 2];
        let overlaps = [2];
        let mut byte = Stitcher::<u8>::new(&offsets, &offsets, &overlaps, &overlaps, 4, 4, 6, 6);
        let mut float = Stitcher::<f32>::new(&offsets, &offsets, &overlaps, &overlaps, 4, 4, 6, 6);
        for i in 0..4 {
            let tile = (0..48)
                .map(|j| (j as f32 / 7. + i as f32 - 4.) * 0.317)
                .collect::<Vec<_>>();
            byte.push(tile.clone())?;
            float.push(tile)?;
        }
        let byte = byte.finish()?;
        let float = float.finish()?;
        assert!(
            float
                .as_raw()
                .iter()
                .any(|v| *v * 255. != (*v * 255.).round())
        );
        for (&b, &f) in byte.as_raw().iter().zip(float.as_raw()) {
            assert_eq!(b, <u8 as StitchPixel>::from_rgb(f));
        }
        Ok(())
    }
    #[test]
    fn coverage() {
        for overlap in [32, 48, 64] {
            for n in (32..=8192).step_by(16) {
                let (offsets, ov, size) = tiles(n, overlap);
                assert_eq!(offsets[0], 0);
                assert_eq!(offsets.last().unwrap() + size, n);
                for (i, &o) in ov.iter().enumerate() {
                    assert!(o >= overlap && o < 256);
                    assert_eq!(offsets[i] + size - o, offsets[i + 1]);
                }
            }
        }
    }
}
