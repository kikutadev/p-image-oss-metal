//! Image transfer: bounded imports and file responses.
use super::{fail, header, value};
use crate::gallery::Gallery;
use anyhow::{Result, ensure};
use std::{fs::File, path::Path};
use tiny_http::{Request, Response};

pub(super) fn serve(r: Request, gallery: &Gallery, id: &str) {
    let file = gallery
        .file(id)
        .and_then(|(path, format)| Ok((File::open(path)?, format)));
    let (file, format) = match file {
        Ok(file) => file,
        Err(_) => {
            fail(r, 404, "image unavailable");
            return;
        }
    };
    let response = Response::from_file(file)
        .with_header(header("Content-Type", format.mime))
        .with_header(header("Cross-Origin-Resource-Policy", "same-origin"))
        .with_header(header("X-Content-Type-Options", "nosniff"))
        .with_header(header("Cache-Control", "no-store"));
    let _ = r.respond(response);
}

const MAX_IMPORT: u64 = 128 * 1024 * 1024;
fn original_name(r: &Request) -> Option<String> {
    // The browser URI-encodes the filename so headers remain ASCII. It is used
    // for display only, never as a filesystem path.
    let encoded = value(r, "X-P-Image-Name")?;
    if encoded.len() > 3072 {
        return None;
    }
    let mut out = Vec::new();
    let mut it = encoded.bytes();
    while let Some(b) = it.next() {
        if b == b'%' {
            let a = (it.next()? as char).to_digit(16)?;
            let b = (it.next()? as char).to_digit(16)?;
            out.push((a * 16 + b) as u8);
        } else {
            out.push(b);
        }
    }
    let name = String::from_utf8(out).ok()?;
    if name.is_empty() || name.chars().any(|c| c.is_control()) {
        return None;
    }
    Path::new(&name).file_name()?.to_str().map(str::to_owned)
}
pub(super) fn import(r: &mut Request, gallery: &Gallery, ext: &str) -> Result<String> {
    ensure!(
        r.body_length().is_none_or(|n| n as u64 <= MAX_IMPORT),
        "file exceeds 128 MiB; use gallery add for larger files"
    );
    let name = original_name(r);
    gallery.import_image(r.as_reader(), ext, name.as_deref(), MAX_IMPORT)
}
