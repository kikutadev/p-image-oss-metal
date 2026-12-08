//! Local image storage and index. Only registered images can be served by the UI.
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

static SEQUENCE: AtomicU64 = AtomicU64::new(0);
pub(crate) fn unique_id() -> String {
    format!(
        "{:032x}-{:08x}-{:08x}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    )
}

#[derive(Clone, Copy)]
pub(crate) struct ImageFormat {
    pub mime: &'static str,
    image_format: image::ImageFormat,
}
impl ImageFormat {
    pub(crate) fn from_path(path: &Path) -> Option<Self> {
        use image::ImageFormat as I;
        let (mime, image_format) = match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "png" => ("image/png", I::Png),
            "jpg" | "jpeg" => ("image/jpeg", I::Jpeg),
            "webp" => ("image/webp", I::WebP),
            _ => return None,
        };
        Some(Self { mime, image_format })
    }
    pub(crate) fn validate(self, path: &Path) -> Result<()> {
        let actual = image::ImageReader::new(std::io::BufReader::new(fs::File::open(path)?))
            .with_guessed_format()?
            .format();
        ensure!(
            actual == Some(self.image_format),
            "file extension does not match image content"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Source {
    Cli,
    Gui,
    Comfyui,
}
impl Source {
    pub(crate) fn current() -> Self {
        match std::env::var("P_IMAGE_SOURCE").as_deref() {
            Ok("gui") => Self::Gui,
            Ok("comfyui") => Self::Comfyui,
            _ => Self::Cli,
        }
    }
}

// The on-disk record is deliberately separate from the HTTP/CLI response.
// Canonical filesystem paths must never be included in gallery list responses.
#[derive(Serialize, Deserialize)]
struct Record {
    id: String,
    path: PathBuf,
    name: String,
    source: Source,
    created: u64,
    metadata: Value,
}
impl Record {
    fn available_format(&self) -> Result<ImageFormat> {
        ensure!(
            self.path.is_file() && self.path.canonicalize()? == self.path,
            "image unavailable or path changed"
        );
        ImageFormat::from_path(&self.path).context("unsupported image")
    }
    fn public(self) -> GalleryImage {
        GalleryImage {
            url: format!("/images/{}", self.id),
            id: self.id,
            name: self.name,
            source: self.source,
            created: self.created,
            metadata: self.metadata,
        }
    }
}

#[derive(Serialize)]
pub(crate) struct GalleryImage {
    id: String,
    name: String,
    source: Source,
    created: u64,
    metadata: Value,
    url: String,
}

#[derive(Clone)]
pub(crate) struct Gallery {
    root: PathBuf,
}
impl Gallery {
    pub(crate) fn open() -> Result<Self> {
        let root = match std::env::var_os("P_IMAGE_GALLERY_DIR") {
            Some(p) => PathBuf::from(p),
            None => PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?)
                .join("Library/Application Support/P-Image-OSS-Metal/gallery"),
        };
        Self::at(&root)
    }
    pub(crate) fn at(root: &Path) -> Result<Self> {
        fs::create_dir_all(root.join("media"))?;
        fs::create_dir_all(root.join("index"))?;
        Ok(Self {
            root: root.canonicalize()?,
        })
    }
    fn image_dir(&self) -> PathBuf {
        // Existing libraries store images under media; no directory migration is needed.
        self.root.join("media")
    }
    pub(crate) fn default_output(&self, seed: u64) -> PathBuf {
        self.image_dir()
            .join(format!("p-image-{seed}-{}.png", unique_id()))
    }
    pub(crate) fn register(
        &self,
        file: &Path,
        source: Source,
        metadata: Value,
        name: Option<&str>,
    ) -> Result<String> {
        let path = file
            .canonicalize()
            .with_context(|| format!("image not found: {}", file.display()))?;
        ensure!(path.is_file(), "image must be a file");
        let format =
            ImageFormat::from_path(&path).context("unsupported image format (PNG, JPEG, WebP)")?;
        format.validate(&path)?;
        self.write_record(path, source, metadata, name)
    }
    fn write_record(
        &self,
        path: PathBuf,
        source: Source,
        metadata: Value,
        name: Option<&str>,
    ) -> Result<String> {
        let id = unique_id();
        let name = name
            .filter(|n| !n.is_empty())
            .or_else(|| path.file_name()?.to_str())
            .unwrap_or("image")
            .to_owned();
        let entry = Record {
            id: id.clone(),
            path,
            name,
            source,
            created: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
            metadata,
        };
        let index = self.root.join("index");
        let mut tmp = tempfile::NamedTempFile::new_in(&index)?;
        serde_json::to_writer(tmp.as_file_mut(), &entry)?;
        tmp.persist_noclobber(index.join(format!("{id}.json")))?;
        Ok(id)
    }
    fn entry(&self, id: &str) -> Result<Record> {
        ensure!(valid_id(id), "invalid image ID");
        let record: Record = serde_json::from_reader(fs::File::open(
            self.root.join("index").join(format!("{id}.json")),
        )?)?;
        ensure!(record.id == id, "invalid image index");
        Ok(record)
    }
    pub(crate) fn file(&self, id: &str) -> Result<(PathBuf, ImageFormat)> {
        let record = self.entry(id)?;
        let format = record.available_format()?;
        format.validate(&record.path)?;
        Ok((record.path, format))
    }
    pub(crate) fn image(&self, id: &str) -> Result<PathBuf> {
        self.file(id).map(|(path, _)| path)
    }

    pub(crate) fn native_latent(&self, id: &str) -> Result<(PathBuf, u32, u32)> {
        let record = self.entry(id)?;
        ensure!(
            record.metadata["engine"] == "metal" && record.metadata["has_latent"] == true,
            "image has no saved native latent"
        );
        record.available_format()?;
        let dimension = |key: &str| -> Result<u32> {
            let n = u32::try_from(
                record.metadata[key]
                    .as_u64()
                    .context("missing latent dimensions")?,
            )?;
            ensure!(
                (64..=8192).contains(&n) && n.is_multiple_of(32),
                "invalid latent dimensions"
            );
            Ok(n)
        };
        let (w, h) = (dimension("width")?, dimension("height")?);
        let path = latent_sidecar(&record.path);
        ensure!(
            path.is_file()
                && path.canonicalize()? == path
                && fs::metadata(&path)?.len() == u64::from(w) * u64::from(h) * 24 / 64,
            "saved latent missing or changed"
        );
        Ok((path, w, h))
    }
    fn existing_records(&self) -> Result<Vec<Record>> {
        let mut records = Vec::new();
        for f in fs::read_dir(self.root.join("index"))?.flatten() {
            let p = f.path();
            let Some(id) = p.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if p.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            if let Ok(record) = self.entry(id)
                && record.available_format().is_ok()
            {
                records.push(record);
            }
        }
        records.sort_unstable_by(|a, b| b.id.cmp(&a.id));
        Ok(records)
    }
    fn add_existing(&self, file: &Path) -> Result<String> {
        let path = file.canonicalize()?;
        if let Some(record) = self
            .existing_records()?
            .into_iter()
            .find(|record| record.path == path)
        {
            // Re-importing a generated file must not replace its prompt, seed or source.
            return Ok(record.id);
        }
        self.register(&path, Source::Cli, json!({"operation":"import"}), None)
    }
    pub(crate) fn import_image(
        &self,
        reader: impl std::io::Read,
        ext: &str,
        name: Option<&str>,
        max_bytes: u64,
    ) -> Result<String> {
        let ext = ext.to_ascii_lowercase();
        ensure!(
            matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp"),
            "unsupported image format (PNG, JPEG, WebP)"
        );
        let destination = self
            .image_dir()
            .join(format!("import-{}.{ext}", unique_id()));
        let mut temp = tempfile::NamedTempFile::new_in(self.image_dir())?;
        let written = std::io::copy(&mut reader.take(max_bytes + 1), temp.as_file_mut())?;
        ensure!(
            written > 0 && written <= max_bytes,
            "empty file or file exceeds 128 MiB"
        );
        self.commit_image(
            temp,
            &destination,
            Source::Gui,
            json!({"operation":"import"}),
            name,
        )
    }

    fn commit_image(
        &self,
        temp: tempfile::NamedTempFile,
        destination: &Path,
        source: Source,
        metadata: Value,
        name: Option<&str>,
    ) -> Result<String> {
        // Validate before publishing the final filename, then register the validated image.
        let format = ImageFormat::from_path(destination).context("unsupported image format")?;
        format.validate(temp.path())?;
        temp.persist_noclobber(destination)?;
        let result = destination
            .canonicalize()
            .map_err(anyhow::Error::from)
            .and_then(|path| self.write_record(path, source, metadata, name));
        if result.is_err() {
            let _ = fs::remove_file(destination);
        }
        result
    }

    pub(crate) fn list(&self) -> Result<Vec<GalleryImage>> {
        let mut seen = HashSet::new();
        Ok(self
            .existing_records()?
            .into_iter()
            .filter_map(|record| seen.insert(record.path.clone()).then(|| record.public()))
            .collect())
    }
}

pub(crate) fn latent_sidecar(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".f32");
    PathBuf::from(name)
}
fn valid_id(id: &str) -> bool {
    let b = id.as_bytes();
    b.len() == 50
        && b[32] == b'-'
        && b[41] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, c)| i == 32 || i == 41 || c.is_ascii_hexdigit())
}

pub(crate) fn command(args: &[String]) -> Result<()> {
    const HELP: &str = "Usage: p-image-oss-metal gallery add FILE [FILE ...] | gallery list";
    match args {
        [cmd] if cmd == "list" => println!(
            "{}",
            serde_json::to_string_pretty(&Gallery::open()?.list()?)?
        ),
        [cmd, paths @ ..] if cmd == "add" && !paths.is_empty() => {
            let gallery = Gallery::open()?;
            for p in paths {
                println!("{}: {}", gallery.add_existing(Path::new(p))?, p);
            }
        }
        [] => println!("{HELP}"),
        [help] if matches!(help.as_str(), "--help" | "-h") => println!("{HELP}"),
        _ => bail!("{HELP}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_latent_is_registered_and_geometry_checked() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let gallery = Gallery::at(dir.path())?;
        let png = gallery.default_output(42);
        image::RgbImage::new(64, 64).save(&png)?;
        let latent = latent_sidecar(&png);
        fs::write(&latent, vec![0; 64 * 64 * 24 / 64])?;
        let id = gallery.register(
            &png,
            Source::Cli,
            json!({"engine":"metal","has_latent":true,"width":64,"height":64}),
            None,
        )?;
        assert_eq!(gallery.native_latent(&id)?, (latent.clone(), 64, 64));
        fs::write(&latent, [0])?;
        assert!(gallery.native_latent(&id).is_err());
        assert!(gallery.native_latent("../outside").is_err());
        let import = gallery.register(&png, Source::Cli, json!({"operation":"import"}), None)?;
        assert!(gallery.native_latent(&import).is_err());
        Ok(())
    }
    #[test]
    fn media_and_ids() {
        assert!(valid_id(&unique_id()));
        assert!(!valid_id("../secret"));
        assert!(!valid_id(&"-".repeat(50)));
        for ext in ["mp4", "mov", "webm", "m4v", "gif", "html"] {
            assert!(ImageFormat::from_path(Path::new(&format!("file.{ext}"))).is_none());
        }
        assert_eq!(
            ImageFormat::from_path(Path::new("photo.PNG")).unwrap().mime,
            "image/png"
        );
    }

    #[test]
    fn unsupported_legacy_records_are_ignored_without_deletion() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let gallery = Gallery::at(dir.path())?;
        let path = gallery.image_dir().join("old.mp4");
        fs::write(&path, b"legacy file")?;
        let id = unique_id();
        let index = gallery.root.join("index").join(format!("{id}.json"));
        fs::write(
            &index,
            serde_json::to_vec(&json!({
                "id":id,"path":path,"name":"old.mp4","kind":"video","source":"cli","created":0,"metadata":{}
            }))?,
        )?;
        assert!(gallery.list()?.is_empty());
        assert!(gallery.file(&id).is_err());
        assert!(gallery.add_existing(&path).is_err());
        assert!(path.is_file() && index.is_file());
        Ok(())
    }

    #[test]
    fn imports_are_validated_before_publication() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let gallery = Gallery::at(dir.path())?;
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(8, 8).write_to(&mut bytes, image::ImageFormat::Png)?;
        let bytes = bytes.into_inner();
        assert!(gallery.import_image(&bytes[..], "jpg", None, 1024).is_err());
        assert!(gallery.import_image(&bytes[..], "png", None, 1).is_err());
        assert!(
            gallery
                .import_image(&b"invalid"[..], "png", None, 1024)
                .is_err()
        );
        assert_eq!(fs::read_dir(gallery.image_dir())?.count(), 0);
        let id = gallery.import_image(&bytes[..], "png", Some("画像.png"), 1024)?;
        assert_eq!(fs::read(gallery.image(&id)?)?, bytes);
        assert_eq!(gallery.list()?[0].name, "画像.png");
        Ok(())
    }

    #[test]
    fn index_rejects_mismatched_formats_and_replaced_paths() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let gallery = Gallery::at(&dir.path().join("gallery"))?;
        let original = dir.path().join("original.png");
        image::RgbImage::new(8, 8).save(&original)?;
        let id = gallery.register(&original, Source::Cli, json!({}), None)?;
        assert!(gallery.file(&id).is_ok());
        assert_eq!(gallery.add_existing(&original)?, id);
        assert_eq!(fs::read_dir(gallery.root.join("index"))?.count(), 1);
        let wrong = dir.path().join("wrong.jpg");
        fs::copy(&original, &wrong)?;
        assert!(
            gallery
                .register(&wrong, Source::Cli, json!({}), None)
                .is_err()
        );
        fs::write(&original, b"invalid image")?;
        assert!(gallery.file(&id).is_err());
        fs::remove_file(&original)?;
        std::os::unix::fs::symlink(&wrong, &original)?;
        assert!(gallery.file(&id).is_err());
        assert!(gallery.list()?.is_empty());
        Ok(())
    }
}
