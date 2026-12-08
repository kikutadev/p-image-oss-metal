//! Bounded latent input and complete-file publication for CLI rendering.
use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::{BufWriter, Read, Write},
    path::Path,
};
use tempfile::NamedTempFile;

pub(super) fn geometry(w: usize, h: usize) -> Result<(usize, usize)> {
    ensure!(
        [w, h]
            .iter()
            .all(|n| (32..=8192).contains(n) && n.is_multiple_of(32)),
        "invalid latent geometry (32..8192 pixels, multiple of 32)"
    );
    Ok((w / 16, h / 16))
}

pub(super) fn read_latent(path: &Path, w: usize, h: usize) -> Result<Vec<f32>> {
    let (w, h) = geometry(w, h)?;
    let count = 24 * w * h;
    ensure!(path.is_file(), "latent input must be a regular file");
    let mut file = File::open(path).with_context(|| format!("open latent {}", path.display()))?;
    let info = file.metadata()?;
    ensure!(
        info.is_file() && info.len() == (count * 4) as u64,
        "invalid latent input length"
    );
    // Decode a bounded chunk at a time. No second full-size byte allocation.
    let mut values = Vec::with_capacity(count);
    let mut chunk = [0u8; 16 * 1024];
    while values.len() < count {
        let bytes = (count - values.len()).min(chunk.len() / 4) * 4;
        file.read_exact(&mut chunk[..bytes])
            .context("latent truncated during read")?;
        for word in chunk[..bytes].as_chunks::<4>().0 {
            let v = f32::from_le_bytes(*word);
            ensure!(v.is_finite(), "nonfinite latent");
            values.push(v);
        }
    }
    ensure!(
        file.read(&mut chunk[..1])? == 0,
        "latent length changed during read"
    );
    Ok(values)
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

pub(super) fn new_output(path: &Path) -> Result<std::path::PathBuf> {
    let name = path.file_name().context("output filename required")?;
    let full = parent(path)
        .canonicalize()
        .context("output directory unavailable")?
        .join(name);
    ensure!(
        full.symlink_metadata()
            .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
        "output already exists or is inaccessible: {}",
        path.display()
    );
    Ok(full)
}

pub(super) fn stage(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<&mut File>) -> Result<()>,
) -> Result<NamedTempFile> {
    let mut temp = tempfile::Builder::new()
        .prefix(".p-image-")
        .tempfile_in(parent(path))?;
    {
        let mut writer = BufWriter::new(temp.as_file_mut());
        write(&mut writer)?;
        writer.flush()?;
    }
    Ok(temp)
}

pub(super) fn stage_f32(path: &Path, values: &[f32]) -> Result<NamedTempFile> {
    stage(path, |writer| {
        for v in values {
            writer.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    })
}

pub(super) fn publish(temp: NamedTempFile, path: &Path) -> Result<()> {
    temp.persist_noclobber(path)
        .map_err(|e| e.error)
        .with_context(|| format!("publish {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_read_and_complete_publication() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = dir.path().join("latent.f32");
        let mut values = vec![0.25f32; 24 * 32 * 32]; // 512x512, multiple read chunks
        values[0] = -0.0;
        *values.last_mut().unwrap() = -3.5;
        let staged = stage_f32(&p, &values)?;
        assert!(!p.exists());
        publish(staged, &p)?;
        let actual = read_latent(&p, 512, 512)?;
        assert!(
            actual
                .iter()
                .zip(&values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(new_output(&p).is_err());
        assert!(read_latent(&p, 0, 512).is_err());
        assert!(read_latent(&p, usize::MAX, 512).is_err());
        assert!(read_latent(&p, 512, 256).is_err());
        let staged = stage_f32(&p, &[99.])?;
        assert!(publish(staged, &p).is_err());
        assert_eq!(read_latent(&p, 512, 512)?, values);
        let failed = dir.path().join("failed.png");
        assert!(
            stage(&failed, |w| {
                w.write_all(b"partial")?;
                anyhow::bail!("injected failure")
            })
            .is_err()
        );
        assert!(!failed.exists());
        assert_eq!(std::fs::read_dir(dir.path())?.count(), 1);
        values[0] = f32::NAN;
        let bad = dir.path().join("bad.f32");
        publish(stage_f32(&bad, &values)?, &bad)?;
        assert!(read_latent(&bad, 512, 512).is_err());
        Ok(())
    }
}
