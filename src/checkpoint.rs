//! Read the published checkpoints without copying entire shards into memory.
use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use safetensors::{
    SafeTensors,
    tensor::{Dtype, Metadata, TensorView},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    path::Path,
};

pub(crate) struct Shard {
    mapping: Mmap,

    file: File,
    header: Metadata,
    start: usize,
}
impl Shard {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        // Checkpoints are immutable while in use. Do not truncate/replace in-place.
        let file = File::open(path)?;
        let mapping = unsafe { Mmap::map(&file)? };
        let (n, header) = SafeTensors::read_metadata(&mapping)
            .with_context(|| format!("invalid safetensors: {}", path.display()))?;
        Ok(Self {
            mapping,

            file,
            header,
            start: n + 8,
        })
    }
    pub(crate) fn keys(&self) -> Vec<String> {
        self.header.tensors().into_keys().collect()
    }
    pub(crate) fn view(&self, key: &str) -> Result<TensorView<'_>> {
        let info = self
            .header
            .info(key)
            .with_context(|| format!("missing tensor {key}"))?;
        ensure!(
            info.shape.iter().all(|&d| d <= i32::MAX as usize),
            "unsupported dimension for {key}"
        );
        let (a, b) = info.data_offsets;
        Ok(TensorView::new(
            info.dtype,
            info.shape.clone(),
            &self.mapping[self.start + a..self.start + b],
        )?)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    PublisherBf16,
    AffineQ4 { group: i32 },
}
pub struct Checkpoint {
    shards: Vec<Shard>,
    index: BTreeMap<String, usize>,
    pub format: Format,
    pub(crate) loras: Vec<crate::lora::Adapter>,
}
pub(crate) fn read_weight_map(path: &Path) -> Result<BTreeMap<String, String>> {
    #[derive(serde::Deserialize)]
    struct Manifest {
        weight_map: BTreeMap<String, String>,
    }
    let manifest: Manifest = serde_json::from_reader(
        File::open(path.join("model.safetensors.index.json"))
            .context("missing checkpoint index")?,
    )?;
    ensure!(!manifest.weight_map.is_empty(), "empty index");
    for name in manifest.weight_map.values() {
        let p = Path::new(name);
        ensure!(
            p.file_name().and_then(|s| s.to_str()) == Some(name.as_str())
                && p.extension().and_then(|s| s.to_str()) == Some("safetensors"),
            "invalid shard path {name}"
        );
    }
    Ok(manifest.weight_map)
}
impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self> {
        if path.is_file() {
            let shard = Shard::open(path)?;
            let index = shard
                .header
                .tensors()
                .keys()
                .filter(|k| k.as_str() != "rope.inv_freq")
                .map(|k| (k.clone(), 0))
                .collect();
            return Ok(Self {
                shards: vec![shard],
                index,
                format: Format::PublisherBf16,
                loras: Vec::new(),
            });
        }
        let recipe: serde_json::Value =
            serde_json::from_reader(File::open(path.join("quant_config.json"))?)?;
        ensure!(
            recipe["bits"].as_i64() == Some(4) && recipe["quantize_adaln"].as_bool() == Some(false),
            "expected native Q4 without quantized AdaLN"
        );
        let group = recipe["group_size"]
            .as_i64()
            .context("missing Q4 group size")?;
        ensure!(matches!(group, 32 | 64 | 128), "unsupported Q4 group size");
        Self::open_indexed(
            path,
            Format::AffineQ4 {
                group: group as i32,
            },
        )
    }
    /// Indexed, unquantized text tower.
    pub(crate) fn open_dense_index(path: &Path) -> Result<Self> {
        Self::open_indexed(path, Format::PublisherBf16)
    }
    fn open_indexed(path: &Path, format: Format) -> Result<Self> {
        let map = read_weight_map(path)?;
        let mut files = BTreeMap::<String, usize>::new();
        let mut shards = Vec::new();
        let mut index = BTreeMap::new();
        for (key, name) in &map {
            let i = if let Some(i) = files.get(name) {
                *i
            } else {
                let i = shards.len();
                shards.push(Shard::open(&path.join(name))?);
                files.insert(name.to_owned(), i);
                i
            };
            index.insert(key.clone(), i);
        }
        for (i, shard) in shards.iter().enumerate() {
            let actual: BTreeSet<_> = shard.header.tensors().into_keys().collect();
            let expected: BTreeSet<_> = index
                .iter()
                .filter(|(_, v)| **v == i)
                .map(|(k, _)| k.clone())
                .collect();
            ensure!(actual == expected, "shard index mismatch");
        }
        Ok(Self {
            shards,
            index,
            format,
            loras: Vec::new(),
        })
    }
    pub fn has_loras(&self) -> bool {
        !self.loras.is_empty()
    }
    pub fn view(&self, key: &str) -> Result<TensorView<'_>> {
        let i = *self
            .index
            .get(key)
            .with_context(|| format!("missing tensor {key}"))?;
        self.shards[i].view(key)
    }
    /// Read the validated tensor payload straight into caller-owned memory.
    /// No weight pages are faulted into this process's mmap by this path.
    pub(crate) fn read_into(&self, key: &str, dest: &mut [u8]) -> Result<()> {
        let t = self.view(key)?;
        ensure!(
            dest.len() == t.data().len(),
            "tensor destination length mismatch {key}"
        );
        self.read_range_into(key, 0, dest)
    }
    /// Positional read of a bounded tensor subrange. Metadata validation
    /// does not touch mapped payload pages.
    pub(crate) fn read_range_into(&self, key: &str, offset: usize, dest: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let i = *self
            .index
            .get(key)
            .with_context(|| format!("missing tensor {key}"))?;
        let shard = &self.shards[i];
        let info = shard
            .header
            .info(key)
            .with_context(|| format!("missing tensor {key}"))?;
        let (a, b) = info.data_offsets;
        ensure!(
            offset <= b - a && dest.len() <= b - a - offset,
            "tensor range exceeds payload {key}"
        );
        let pos = shard
            .start
            .checked_add(a)
            .and_then(|x| x.checked_add(offset))
            .context("tensor offset overflow")?;
        shard
            .file
            .read_exact_at(dest, pos as u64)
            .with_context(|| format!("read tensor {key}"))?;
        Ok(())
    }
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }
    /// Compare payload bytes, shapes and dtypes, independent of shard layout.
    pub fn compare_exact(&self, other: &Self) -> Result<usize> {
        ensure!(
            self.format == other.format && self.keys().eq(other.keys()),
            "checkpoint formats or keys differ"
        );
        let mut n = 0;
        for key in self.keys() {
            let a = self.view(key)?;
            let b = other.view(key)?;
            ensure!(
                a.dtype() == b.dtype() && a.shape() == b.shape() && a.data() == b.data(),
                "tensor differs: {key}"
            );
            n += 1;
        }
        Ok(n)
    }
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
    pub fn block_count(&self) -> usize {
        self.keys()
            .filter_map(|k| k.strip_prefix("blocks."))
            .filter_map(|k| k.split('.').next()?.parse::<usize>().ok())
            .max()
            .map_or(0, |n| n + 1)
    }
    pub fn verify_projections(&self) -> Result<usize> {
        let blocks = self.block_count();
        ensure!((1..=50).contains(&blocks), "invalid core block count");
        let mut count = 0;
        for i in 0..blocks {
            for suffix in ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"] {
                self.verify_linear(&format!("blocks.{i}.{suffix}"))?;
                count += 1;
            }
        }
        Ok(count)
    }
    pub fn verify_linear(&self, key: &str) -> Result<()> {
        let w = self.view(&format!("{key}.weight"))?;
        ensure!(w.shape().len() == 2, "nonmatrix {key}");
        match self.format {
            Format::PublisherBf16 => ensure!(w.dtype() == Dtype::BF16, "expected BF16 {key}"),
            Format::AffineQ4 { group } => {
                let cols = w.shape()[1].checked_mul(8).context("overflow")?;
                ensure!(
                    w.dtype() == Dtype::U32 && cols % group as usize == 0,
                    "invalid Q4 {key}"
                );
                for suffix in ["scales", "biases"] {
                    let t = self.view(&format!("{key}.{suffix}"))?;
                    ensure!(
                        t.dtype() == Dtype::BF16
                            && t.shape() == [w.shape()[0], cols / group as usize],
                        "invalid Q4 {suffix}: {key}"
                    );
                }
            }
        }
        Ok(())
    }
    /// Compare the complete converted tensor schema against the original.
    pub fn verify_against(&self, original: &Self) -> Result<()> {
        let Format::AffineQ4 { group } = self.format else {
            bail!("expected Q4 target")
        };
        ensure!(
            original.format == Format::PublisherBf16,
            "expected original BF16 source"
        );
        let mut expected = BTreeSet::new();
        for key in original.keys() {
            let source = original.view(key)?;
            let target = self.view(key)?;
            let quantized = (key.starts_with("blocks.")
                || key.starts_with("token_refiner.blocks."))
                && [
                    ".attn.qkv_proj.weight",
                    ".attn.out_proj.weight",
                    ".mlp.fc1.weight",
                    ".mlp.fc2.weight",
                ]
                .iter()
                .any(|s| key.ends_with(s));
            expected.insert(key.to_owned());
            if quantized {
                let stem = key.strip_suffix(".weight").unwrap();
                self.verify_linear(stem)?;
                ensure!(
                    source.dtype() == Dtype::BF16
                        && source.shape().len() == 2
                        && source.shape()[1] % group as usize == 0
                        && target.shape() == [source.shape()[0], source.shape()[1] / 8],
                    "shape mismatch {key}"
                );
                expected.insert(format!("{stem}.scales"));
                expected.insert(format!("{stem}.biases"));
            } else {
                ensure!(
                    source.dtype() == target.dtype() && source.shape() == target.shape(),
                    "schema mismatch {key}"
                );
            }
        }
        ensure!(
            expected == self.keys().map(str::to_owned).collect(),
            "unexpected Q4 tensors"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::serialize_to_file;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn direct_tensor_read_preserves_exact_payload_and_bounds() -> Result<()> {
        let d = tempdir()?;
        let p = d.path().join("direct.safetensors");
        let a = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let b = [9u8, 10, 11, 12];
        serialize_to_file(
            [
                ("a", TensorView::new(Dtype::BF16, vec![2, 2], &a)?),
                ("b", TensorView::new(Dtype::BF16, vec![2], &b)?),
            ],
            None,
            &p,
        )?;
        let cp = Checkpoint::open(&p)?;
        let mut dest = [0u8; 8];
        cp.read_into("a", &mut dest)?;
        assert_eq!(dest, a);
        cp.read_into("b", &mut dest[..4])?;
        assert_eq!(&dest[..4], &b);
        assert_eq!(&dest[4..], &a[4..]);
        assert!(cp.read_into("a", &mut dest[..4]).is_err());
        let original = cp.view("a")?;
        let mut range = [0u8; 3];
        cp.read_range_into("a", 2, &mut range)?;
        assert_eq!(&range, &original.data()[2..5]);
        assert!(cp.read_range_into("a", usize::MAX, &mut range).is_err());
        assert!(
            cp.read_range_into("a", original.data().len(), &mut range)
                .is_err()
        );
        cp.read_range_into("a", original.data().len(), &mut [])?;
        assert!(cp.read_into("absent", &mut dest).is_err());
        Ok(())
    }

    #[test]
    fn exact_payload_compare_rejects_changes() -> Result<()> {
        let d = tempdir()?;
        let a = d.path().join("a.safetensors");
        let b = d.path().join("b.safetensors");
        let write = |p: &Path, bytes: &[u8]| -> Result<()> {
            serialize_to_file(
                [("weight", TensorView::new(Dtype::BF16, vec![2, 2], bytes)?)],
                None,
                p,
            )?;
            Ok(())
        };
        write(&a, &[0; 8])?;
        write(&b, &[0; 8])?;
        assert_eq!(
            Checkpoint::open(&a)?.compare_exact(&Checkpoint::open(&b)?)?,
            1
        );
        write(&b, &[1; 8])?;
        assert!(
            Checkpoint::open(&a)?
                .compare_exact(&Checkpoint::open(&b)?)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn validates_mapped_tensor_and_truncation() -> Result<()> {
        let dir = tempdir()?;
        let p = dir.path().join("source.safetensors");
        let bytes = vec![0u8; 2 * 8 * 64];
        let key = "blocks.0.attn.qkv_proj.weight";
        let t = TensorView::new(Dtype::BF16, vec![8, 64], &bytes)?;
        serialize_to_file([(key, t)], None, &p)?;
        let cp = Checkpoint::open(&p)?;
        assert_eq!(cp.block_count(), 1);
        assert_eq!(cp.view(key)?.data(), bytes);
        cp.verify_linear("blocks.0.attn.qkv_proj")?;
        assert!(cp.view("absent").is_err());
        drop(cp);
        let mut raw = fs::read(&p)?;
        raw.pop();
        fs::write(&p, raw)?;
        assert!(Checkpoint::open(&p).is_err());
        Ok(())
    }

    #[test]
    fn verifies_q4_schema_and_rejects_invalid_index() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path();
        let key = "blocks.0.attn.qkv_proj";
        let original = path.join("original.safetensors");
        let q = path.join("q4");
        fs::create_dir(&q)?;
        let bytes = vec![0u8; 2 * 8 * 64];
        serialize_to_file(
            [(
                format!("{key}.weight"),
                TensorView::new(Dtype::BF16, vec![8, 64], &bytes)?,
            )],
            None,
            &original,
        )?;
        let w = vec![0; 4 * 8 * 8];
        let s = vec![0; 2 * 8];
        let tensors = [
            (
                format!("{key}.weight"),
                TensorView::new(Dtype::U32, vec![8, 8], &w)?,
            ),
            (
                format!("{key}.scales"),
                TensorView::new(Dtype::BF16, vec![8, 1], &s)?,
            ),
            (
                format!("{key}.biases"),
                TensorView::new(Dtype::BF16, vec![8, 1], &s)?,
            ),
        ];
        serialize_to_file(tensors, None, &q.join("model.safetensors"))?;
        fs::write(
            q.join("quant_config.json"),
            r#"{"bits":4,"group_size":64,"quantize_adaln":false}"#,
        )?;
        let index = q.join("model.safetensors.index.json");
        let weights: BTreeMap<_, _> = ["weight", "scales", "biases"]
            .iter()
            .map(|s| (format!("{key}.{s}"), "model.safetensors"))
            .collect();
        fs::write(
            &index,
            serde_json::to_vec(&serde_json::json!({"weight_map":weights}))?,
        )?;
        let cp = Checkpoint::open(&q)?;
        cp.verify_against(&Checkpoint::open(&original)?)?;
        assert_eq!(cp.shard_count(), 1);
        drop(cp);
        fs::write(
            &index,
            r#"{"weight_map":{"invalid":"../original.safetensors"}}"#,
        )?;
        assert!(Checkpoint::open(&q).is_err());
        Ok(())
    }
}
