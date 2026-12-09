//! Qwen3-VL text-only conditioning; no language generation or KV cache.
use super::*;
use safetensors::tensor::Dtype as ST;
use std::path::Path;
const H: usize = 2560;
const F: usize = 9728;
const TAPS: [usize; 5] = [13, 19, 25, 31, 36];
const INV: [u32; 64] = [
    0x3f800000, 0x3f492c28, 0x3f1e165e, 0x3ef875a7, 0x3ec33f3b, 0x3e996e52, 0x3e712429, 0x3e3d7efc,
    0x3e14e963, 0x3dea09db, 0x3db7ea1a, 0x3d908687, 0x3d63251b, 0x3d327f50, 0x3d0c44be, 0x3cdc7456,
    0x3cad3d5e, 0x3c882310, 0x3c55f605, 0x3c282311, 0x3c042088, 0x3bcfa8a9, 0x3ba32f3e, 0x3b803c3c,
    0x3b498ad3, 0x3b1e60c3, 0x3af8ea93, 0x3ac39b1c, 0x3a99b686, 0x3a7195a5, 0x3a3dd829, 0x3a152f76,
    0x39ea77fd, 0x39b840a7, 0x3990ca8b, 0x39639000, 0x3932d350, 0x390c86c1, 0x38dcdc16, 0x38ad8ee4,
    0x38886320, 0x38565ab5, 0x38287231, 0x38045eb6, 0x37d00a63, 0x37a37c09, 0x37807896, 0x3749e9ad,
    0x371eab4b, 0x36f95fb8, 0x36c3f72a, 0x3699fedc, 0x36720755, 0x363e3180, 0x361575ac, 0x35eae655,
    0x35b8975c, 0x35910eae, 0x3563fb18, 0x35332777, 0x350cc8e3, 0x34dd4405, 0x34ade091, 0x3488a350,
];

pub(super) struct Pipelines {
    rms: ComputePipelineState,
    rope: ComputePipelineState,
    attention: ComputePipelineState,
    add: ComputePipelineState,
    tap: ComputePipelineState,
    norm: ComputePipelineState,
    connector: ComputePipelineState,
}
impl Pipelines {
    pub(super) fn new(p: &impl Fn(&str) -> Result<ComputePipelineState>) -> Result<Self> {
        Ok(Self {
            rms: p("text_rms")?,
            rope: p("text_rope")?,
            attention: p("text_causal")?,
            add: p("text_add")?,
            tap: p("text_tap")?,
            norm: p("connector_norm")?,
            connector: p("connector_project")?,
        })
    }
}
fn shape(m: usize, n: usize, k: usize) -> Shape {
    Shape {
        m: m as u32,
        n: n as u32,
        k: k as u32,
    }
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
fn tensor<'a>(cp: &'a Checkpoint, key: &str, shape: &[usize], dtype: ST) -> Result<&'a [u8]> {
    let v = cp.view(key)?;
    ensure!(
        v.dtype() == dtype && v.shape() == shape,
        "unexpected text tensor {key}"
    );
    Ok(v.data())
}
struct TextLayer {
    n1: Buffer,
    n2: Buffer,
    qw: Buffer,
    kw: Buffer,
    vw: Buffer,
    ow: Buffer,
    qn: Buffer,
    kn: Buffer,
    gate: Buffer,
    down: Buffer,
}
impl Runtime {
    fn text_layer(&self, cp: &Checkpoint, i: usize) -> Result<TextLayer> {
        let b = |n: usize| self.buffer(n * 2);
        let mut layer = TextLayer {
            n1: b(H)?,
            n2: b(H)?,
            qw: b(4096 * H)?,
            kw: b(1024 * H)?,
            vw: b(1024 * H)?,
            ow: b(H * 4096)?,
            qn: b(128)?,
            kn: b(128)?,
            gate: b(2 * F * H)?,
            down: b(H * F)?,
        };
        Self::load_text_layer(cp, i, &mut layer)?;
        Ok(layer)
    }

    // A slot is exclusively writable only after its prior command buffer
    // completes. No GPU buffer allocation is needed when reusing a slot.
    fn load_text_layer(cp: &Checkpoint, i: usize, layer: &mut TextLayer) -> Result<()> {
        let p = format!("model.language_model.layers.{i}");
        let load = |buffer: &mut Buffer, key: &str, sh: &[usize], offset: usize| {
            let key = format!("{p}.{key}.weight");
            let view = tensor(cp, &key, sh, ST::BF16)?;
            ensure!(
                offset
                    .checked_add(view.len())
                    .is_some_and(|n| n as u64 <= buffer.length()),
                "text weight slot too small"
            );
            let dest = unsafe {
                std::slice::from_raw_parts_mut(
                    buffer.contents().cast::<u8>().add(offset),
                    view.len(),
                )
            };
            cp.read_into(&key, dest)?;
            Ok::<_, anyhow::Error>(())
        };
        load(&mut layer.n1, "input_layernorm", &[H], 0)?;
        load(&mut layer.n2, "post_attention_layernorm", &[H], 0)?;
        load(&mut layer.qw, "self_attn.q_proj", &[4096, H], 0)?;
        load(&mut layer.kw, "self_attn.k_proj", &[1024, H], 0)?;
        load(&mut layer.vw, "self_attn.v_proj", &[1024, H], 0)?;
        load(&mut layer.ow, "self_attn.o_proj", &[H, 4096], 0)?;
        load(&mut layer.qn, "self_attn.q_norm", &[128], 0)?;
        load(&mut layer.kn, "self_attn.k_norm", &[128], 0)?;
        load(&mut layer.gate, "mlp.gate_proj", &[F, H], 0)?;
        load(&mut layer.gate, "mlp.up_proj", &[F, H], F * H * 2)?;
        load(&mut layer.down, "mlp.down_proj", &[H, F], 0)?;
        Ok(())
    }
    pub fn tokenize_text(root: &Path, prompt: &str) -> Result<Vec<u32>> {
        Ok(Self::tokenize_text_batch(root, &[prompt])?.remove(0))
    }
    /// Load the tokenizer once for independent requests, before allocating
    /// a Metal runtime. Limit total tokens rather than just request count.
    pub fn tokenize_text_batch(root: &Path, prompts: &[&str]) -> Result<Vec<Vec<u32>>> {
        let tok = Self::text_tokenizer(root)?;
        Self::tokenize_with(&tok, prompts)
    }
    pub fn text_tokenizer(root: &Path) -> Result<tokenizers::Tokenizer> {
        tokenizers::Tokenizer::from_file(root.join("tokenizer/tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
    pub fn tokenize_with(tok: &tokenizers::Tokenizer, prompts: &[&str]) -> Result<Vec<Vec<u32>>> {
        ensure!((1..=8).contains(&prompts.len()), "expected 1–8 prompts");
        let mut total = 0usize;
        let mut result = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let ids = tok
                .encode(*prompt, false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            ensure!(!ids.get_ids().is_empty(), "empty prompt");
            total = total
                .checked_add(ids.get_ids().len())
                .context("token count overflow")?;
            ensure!(total <= 1024, "expected 1–1024 total tokens");
            result.push(ids.get_ids().to_vec());
        }
        Ok(result)
    }
    pub fn condition_text(
        &self,
        root: &Path,
        ids: &[u32],
        progress: impl FnMut(usize),
    ) -> Result<Vec<f32>> {
        self.condition_packed(root, &[ids], progress)
    }
    /// Pack independent prompts in one token axis. Weights are read once.
    /// The returned rows concatenate the inputs in order (5120 floats/token).
    /// A total-token bound limits activation and attention work.
    pub fn condition_packed(
        &self,
        root: &Path,
        sequences: &[&[u32]],
        mut progress: impl FnMut(usize),
    ) -> Result<Vec<f32>> {
        ensure!((1..=8).contains(&sequences.len()), "expected 1–8 sequences");
        let m = sequences.iter().try_fold(0usize, |n, ids| {
            ensure!(
                !ids.is_empty() && ids.len() <= 1024,
                "invalid sequence length"
            );
            n.checked_add(ids.len()).context("token count overflow")
        })?;
        ensure!((1..=1024).contains(&m), "expected 1–1024 total tokens");
        let mut starts = Vec::with_capacity(m * 4);
        let mut ids = Vec::with_capacity(m);
        for seq in sequences {
            let start = (ids.len() as u32).to_le_bytes();
            for _ in *seq {
                starts.extend_from_slice(&start);
            }
            ids.extend_from_slice(seq);
        }
        let starts = self.upload(&starts)?;

        ensure!(
            (1..=1024).contains(&m) && ids.iter().all(|&x| x < 151936),
            "invalid text ids"
        );
        let dir = root.join("text_encoder");
        let cfg: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(dir.join("config.json"))?)?;
        let c = &cfg["text_config"];
        ensure!(
            c["hidden_size"] == 2560
                && c["num_hidden_layers"] == 36
                && c["num_attention_heads"] == 32
                && c["num_key_value_heads"] == 8
                && c["head_dim"] == 128
                && c["intermediate_size"] == 9728
                && c["rope_parameters"]["rope_theta"] == 5000000
                && c["rope_parameters"]["mrope_section"] == serde_json::json!([24, 20, 20])
                && c["attention_bias"] == false,
            "unsupported Qwen text config"
        );
        let cp = Checkpoint::open_dense_index(&dir)?;
        let prefix = "model.language_model";
        let embed = tensor(
            &cp,
            &format!("{prefix}.embed_tokens.weight"),
            &[151936, H],
            ST::BF16,
        )?;
        let mut input = Vec::with_capacity(m * H * 2);
        for &id in &ids {
            input.extend_from_slice(&embed[id as usize * H * 2..(id as usize + 1) * H * 2]);
        }
        let x = self.upload(&input)?;
        let alloc = |n| self.buffer(m * n * 2);
        let norm = alloc(H)?;
        let q0 = alloc(4096)?;
        let k0 = alloc(1024)?;
        let v = alloc(1024)?;
        let q = alloc(4096)?;
        let k = alloc(1024)?;
        let a = alloc(4096)?;
        let y = alloc(H)?;
        let up = alloc(2 * F)?;
        let g = alloc(F)?;
        let taps = self.buffer(m * 5 * H * 4)?;
        let inv = self.upload(&INV.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
        let gemm = |cb: &CommandBuffer, x: &Buffer, w: &Buffer, y: &Buffer, n: usize, k: usize| {
            let s = shape(m, n, k);
            Self::encode(
                cb,
                &self.gemm[0],
                &[x, w, y],
                s,
                Self::gemm_groups(s, 0),
                128,
            );
        };
        let prefetch = match std::env::var("P_IMAGE_TEXT_PREFETCH") {
            Ok(v) if v == "1" => true,
            Ok(v) if v == "0" => false,
            Ok(_) => anyhow::bail!("P_IMAGE_TEXT_PREFETCH must be 0 or 1"),
            Err(std::env::VarError::NotPresent) => self.device_name() == "Apple M1 Max",
            Err(e) => return Err(e.into()),
        };
        let pipelined = match std::env::var("P_IMAGE_TEXT_PIPELINE").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => anyhow::bail!("P_IMAGE_TEXT_PIPELINE must be 0 or 1"),
        };
        // At most two submitted command buffers; each holds its layer
        // weights through Metal's retained references. CPU never reads or
        // mutates shared activations until the final pending command drains.
        let mut slots: [Option<TextLayer>; 2] = [None, None];
        let mut pending: Option<PendingCommand<'_>> = None;
        let mut next = None;
        for i in 0..36 {
            let owned_layer;
            let layer = if pipelined {
                let slot = &mut slots[i % 2];
                // At this point the command for i-2 has completed.
                match slot {
                    Some(layer) => Self::load_text_layer(&cp, i, layer)?,
                    None => *slot = Some(self.text_layer(&cp, i)?),
                }
                slot.as_ref().unwrap()
            } else {
                owned_layer = match next.take() {
                    Some(layer) => layer,
                    None => self.text_layer(&cp, i)?,
                };
                &owned_layer
            };
            let TextLayer {
                n1,
                n2,
                qw,
                kw,
                vw,
                ow,
                qn,
                kn,
                gate,
                down,
            } = layer;
            let encode_layer = |cb: &CommandBuffer| {
                Self::encode(
                    cb,
                    &self.text.rms,
                    &[&x, n1, &norm],
                    shape(m, H, 0),
                    groups(m, 1),
                    128,
                );
                gemm(cb, &norm, qw, &q0, 4096, H);
                gemm(cb, &norm, kw, &k0, 1024, H);
                gemm(cb, &norm, vw, &v, 1024, H);
                Self::encode(
                    cb,
                    &self.text.rope,
                    &[&q0, qn, &inv, &q, &starts],
                    shape(m, 32, 0),
                    groups(m, 32),
                    32,
                );
                Self::encode(
                    cb,
                    &self.text.rope,
                    &[&k0, kn, &inv, &k, &starts],
                    shape(m, 8, 0),
                    groups(m, 8),
                    32,
                );
                Self::encode(
                    cb,
                    &self.text.attention,
                    &[&q, &k, &v, &a, &starts],
                    shape(m, 32, 0),
                    groups(m, 32),
                    32,
                );
                gemm(cb, &a, ow, &y, H, 4096);
                Self::encode(
                    cb,
                    &self.text.add,
                    &[&x, &y],
                    shape(m, H, 0),
                    linear(m * H),
                    128,
                );
                Self::encode(
                    cb,
                    &self.text.rms,
                    &[&x, n2, &norm],
                    shape(m, H, 0),
                    groups(m, 1),
                    128,
                );
                gemm(cb, &norm, gate, &up, 2 * F, H);
                Self::encode(
                    cb,
                    &self.swiglu,
                    &[&up, &g, &self.silu_table],
                    shape(m, F, 0),
                    linear(m * F),
                    128,
                );
                gemm(cb, &g, down, &y, H, F);
                Self::encode(
                    cb,
                    &self.text.add,
                    &[&x, &y],
                    shape(m, H, 0),
                    linear(m * H),
                    128,
                );
                if let Some(t) = TAPS[..4].iter().position(|&t| t == i + 1) {
                    Self::encode(
                        cb,
                        &self.text.tap,
                        &[&x, &taps],
                        shape(m, H, t),
                        linear(m * H),
                        128,
                    );
                }
            };
            if pipelined {
                // Main thread loads the next layer while the previous
                // command executes. Shared tracked buffers preserve order.
                let command = self.submit_async(encode_layer)?;
                if let Some(previous) = pending.replace(command) {
                    previous.finish()?;
                    progress(i);
                }
                continue;
            }
            let compute = || self.submit(encode_layer);
            if prefetch && i + 1 < 36 {
                let cp = &cp;
                next = Some(std::thread::scope(|scope| -> Result<_> {
                    let loader = scope
                        .spawn(move || objc::rc::autoreleasepool(|| self.text_layer(cp, i + 1)));
                    let result = compute();
                    let loaded = loader
                        .join()
                        .map_err(|_| anyhow::anyhow!("text loader panicked"))?;
                    result?;
                    loaded
                })?);
            } else {
                compute()?;
            }
            progress(i + 1);
        }
        if let Some(last) = pending.take() {
            last.finish()?;
            progress(36);
        }
        drop(slots);
        let nw = self.upload(tensor(
            &cp,
            &format!("{prefix}.norm.weight"),
            &[H],
            ST::BF16,
        )?)?;
        self.submit(|cb| {
            Self::encode(
                cb,
                &self.text.rms,
                &[&x, &nw, &norm],
                shape(m, H, 0),
                groups(m, 1),
                128,
            );
            Self::encode(
                cb,
                &self.text.tap,
                &[&norm, &taps],
                shape(m, H, 4),
                linear(m * H),
                128,
            );
        })?;
        drop(cp);
        let dir = root.join("text_connector");
        let cfg: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(dir.join("config.json"))?)?;
        ensure!(
            cfg["hidden_state_indices"] == serde_json::json!(TAPS)
                && cfg["out_channels"] == 5120
                && cfg["text_hidden_size"] == H,
            "unsupported connector config"
        );
        let cp = Checkpoint::open(&dir.join("diffusion_pytorch_model.safetensors"))?;
        let load = |k: &str, sh: &[usize]| self.upload(tensor(&cp, k, sh, ST::F32)?);
        let im = load("input_mean", &[12800])?;
        let is = load("input_std", &[12800])?;
        let om = load("output_mean", &[5120])?;
        let os = load("output_std", &[5120])?;
        let w = load("proj.weight", &[5120, 12800])?;
        let sink = load("sink_embedding", &[5120])?;
        let out = self.buffer(m * 5120 * 4)?;
        self.submit(|cb| {
            Self::encode(
                cb,
                &self.text.norm,
                &[&taps, &im, &is],
                shape(m, 12800, 0),
                linear(m * 12800),
                128,
            );
            Self::encode(
                cb,
                &self.text.connector,
                &[&taps, &w, &om, &os, &sink, &out, &starts],
                shape(m, 5120, 12800),
                groups((m * 5120).div_ceil(4), 1),
                128,
            );
        })?;
        let data =
            unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>(), m * 5120) }.to_vec();
        ensure!(data.iter().all(|x| x.is_finite()), "nonfinite connector");
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn causal_gqa_matches_fp64_and_does_not_leak_future() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let m = 5usize;
            // Q/K head-major; V token-major, as in the real layer.
            let q = fixture(m * 32, 128);
            let k = fixture(m * 8, 128).into_iter().rev().collect::<Vec<_>>();
            let v = (0..m * 8 * 128)
                .map(|i| bf16(((i / 128) % 40) as f32 * 0.125 - 2.0 + (i % 7) as f32 / 64.0))
                .collect::<Vec<_>>();
            let qb = gpu.upload(words_as_bytes(&q))?;
            let kb = gpu.upload(words_as_bytes(&k))?;
            let vb = gpu.upload(words_as_bytes(&v))?;
            let y = gpu.buffer(m * 4096 * 2)?;
            let starts = gpu.upload(&vec![0u8; m * 4])?;
            gpu.dispatch(
                &gpu.text.attention,
                &[&qb, &kb, &vb, &y, &starts],
                shape(m, 32, 0),
                groups(m, 32),
                32,
            )?;
            let result = read_words(&y).to_vec();
            for t in 0..m {
                for h in 0..32 {
                    let kv = h / 4;
                    let scores = (0..=t)
                        .map(|i| {
                            ((0..128)
                                .map(|d| {
                                    f64::from(from_bf16(q[(h * m + t) * 128 + d]))
                                        * f64::from(from_bf16(k[(kv * m + i) * 128 + d]))
                                })
                                .sum::<f64>()
                                / 128f64.sqrt())
                            .exp()
                        })
                        .collect::<Vec<_>>();
                    let sum = scores.iter().sum::<f64>();
                    for d in 0..128 {
                        let expected = scores
                            .iter()
                            .enumerate()
                            .map(|(i, &p)| p * f64::from(from_bf16(v[(i * 8 + kv) * 128 + d])))
                            .sum::<f64>()
                            / sum;
                        let actual = f64::from(from_bf16(result[(t * 32 + h) * 128 + d]));
                        assert!(
                            (actual - expected).abs() < 0.009,
                            "token {t}, head {h}, channel {d}"
                        );
                    }
                }
            }
            // Change only future values. Earlier output rows must not change.
            let mut changed = v;
            for x in &mut changed[(m - 1) * 8 * 128..] {
                *x = bf16(64.0);
            }
            let vb = gpu.upload(words_as_bytes(&changed))?;
            gpu.dispatch(
                &gpu.text.attention,
                &[&qb, &kb, &vb, &y, &starts],
                shape(m, 32, 0),
                groups(m, 32),
                32,
            )?;
            assert_eq!(&result[..(m - 1) * 4096], &read_words(&y)[..(m - 1) * 4096]);
            assert_ne!(&result[(m - 1) * 4096..], &read_words(&y)[(m - 1) * 4096..]);
            // A second request starts at token 3. Changing every value in
            // the first request cannot affect any second-request output.
            let starts = gpu.upload(
                &[0u32, 0, 0, 3, 3]
                    .iter()
                    .flat_map(|n| n.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            gpu.dispatch(
                &gpu.text.attention,
                &[&qb, &kb, &vb, &y, &starts],
                shape(m, 32, 0),
                groups(m, 32),
                32,
            )?;
            let second = read_words(&y)[3 * 4096..].to_vec();
            changed[..3 * 8 * 128].fill(bf16(-64.0));
            let vb = gpu.upload(words_as_bytes(&changed))?;
            gpu.dispatch(
                &gpu.text.attention,
                &[&qb, &kb, &vb, &y, &starts],
                shape(m, 32, 0),
                groups(m, 32),
                32,
            )?;
            assert_eq!(second, &read_words(&y)[3 * 4096..]);

            Ok(())
        })
    }
}
