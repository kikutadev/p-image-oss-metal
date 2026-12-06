//! Loopback-only HTTP routing for the embedded gallery UI.
mod images;
mod jobs;

use crate::gallery::Gallery;
use anyhow::{Context, Result, bail, ensure};
use jobs::Job;
use serde_json::{Value, json};
use std::{io::Read, process::Command, thread};
use tiny_http::{Header, Method, Request, Response, Server};

pub(crate) const BENCHMARKS: &str = include_str!("../../assets/native-configurations.json");

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name, value).expect("valid header")
}
fn send(r: Request, code: u16, mime: &str, data: impl Into<Vec<u8>>) {
    let mut response = Response::from_data(data.into()).with_status_code(code);
    for (name, value) in [
        ("Content-Type", mime),
        ("Cache-Control", "no-store"),
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "no-referrer"),
        ("Cross-Origin-Resource-Policy", "same-origin"),
        (
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; media-src 'none'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        ),
    ] {
        response.add_header(header(name, value));
    }
    let _ = r.respond(response);
}
fn json_response(r: Request, code: u16, value: Value) {
    send(r, code, "application/json", value.to_string());
}
fn fail(r: Request, code: u16, message: impl std::fmt::Display) {
    json_response(r, code, json!({"error":message.to_string()}));
}
fn value(r: &Request, name: &str) -> Option<String> {
    r.headers()
        .iter()
        .find(|h| h.field.as_str().as_str().eq_ignore_ascii_case(name))
        .map(|h| h.value.as_str().to_owned())
}
fn read_json<T: serde::de::DeserializeOwned>(r: &mut Request) -> Result<T> {
    const MAX: u64 = 64 * 1024;
    ensure!(
        r.body_length().is_none_or(|n| n as u64 <= MAX),
        "request too large"
    );
    let mut bytes = Vec::new();
    r.as_reader().take(MAX + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= MAX, "request too large");
    Ok(serde_json::from_slice(&bytes)?)
}
fn handle(mut r: Request, gallery: &Gallery, job: &Job, host: &str, native: bool) {
    if value(&r, "Host").as_deref() != Some(host) {
        fail(r, 403, "local host required");
        return;
    }
    let url = r.url().to_owned();
    if r.method() == &Method::Post {
        if value(&r, "X-P-Image-Local").as_deref() != Some("1")
            || value(&r, "Origin").is_some_and(|o| o != format!("http://{host}"))
        {
            fail(r, 403, "local UI required");
            return;
        }
        let result = match url.as_str() {
            "/api/generate" => read_json(&mut r)
                .and_then(|v| job.launch(v, gallery))
                .map(|()| json!({"ok":true})),
            "/api/setup" => read_json(&mut r)
                .and_then(|v| job.setup(v))
                .map(|()| json!({"ok":true})),
            "/api/cancel" => {
                job.cancel();
                Ok(json!({"ok":true}))
            }
            _ => {
                if let Some(ext) = url.strip_prefix("/api/import/") {
                    images::import(&mut r, gallery, ext).map(|id| json!({"id":id}))
                } else {
                    fail(r, 404, "not found");
                    return;
                }
            }
        };
        match result {
            Ok(v) => json_response(r, 200, v),
            Err(e) => fail(r, 400, e),
        };
        return;
    }
    if !matches!(r.method(), Method::Get | Method::Head) {
        fail(r, 405, "method not allowed");
        return;
    }
    match url.as_str() {
        "/" => send(
            r,
            200,
            "text/html; charset=utf-8",
            include_str!("../../ui/index.html"),
        ),
        "/style.css" => send(
            r,
            200,
            "text/css; charset=utf-8",
            include_str!("../../ui/style.css"),
        ),
        "/app.js" => send(
            r,
            200,
            "text/javascript; charset=utf-8",
            include_str!("../../ui/app.js"),
        ),
        "/api/gallery" => match gallery.list().and_then(|v| Ok(serde_json::to_value(v)?)) {
            Ok(v) => json_response(r, 200, v),
            Err(e) => fail(r, 500, e),
        },
        "/api/capabilities" => json_response(
            r,
            200,
            json!({"engine":"metal","image_edit":false,"latent_refine":true,"model_setup":true}),
        ),
        "/api/presets" if native => send(
            r,
            200,
            "application/json",
            include_str!("../../assets/native-presets.json"),
        ),
        "/api/benchmarks" if native => send(r, 200, "application/json", BENCHMARKS),
        "/api/models" => match jobs::models(native) {
            Ok(v) => json_response(r, 200, v),
            Err(e) => fail(r, 500, e),
        },
        "/api/job" => match serde_json::to_value(job.snapshot()) {
            Ok(v) => json_response(r, 200, v),
            Err(e) => fail(r, 500, e),
        },
        _ => {
            if let Some(id) = url.strip_prefix("/images/") {
                images::serve(r, gallery, id)
            } else {
                fail(r, 404, "not found")
            }
        }
    }
}
pub(crate) fn run(args: &[String], native: bool) -> Result<()> {
    let mut port = 7868u16;
    let mut open = true;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--no-open" => open = false,
            "--port" => port = it.next().context("missing port")?.parse()?,
            "--help" | "-h" => {
                println!(
                    "Usage: {} ui [--port 7868] [--no-open]",
                    if native {
                        "p-image-oss-metal"
                    } else {
                        "p-image-oss-metal"
                    }
                );
                return Ok(());
            }
            _ => bail!("unknown UI option {a}"),
        }
    }
    ensure!(port > 0, "port must be nonzero");
    let gallery = Gallery::open()?;
    let host = format!("127.0.0.1:{port}");
    let server =
        Server::http(&host).map_err(|e| anyhow::anyhow!("cannot start UI on {host}: {e}"))?;
    let url = format!("http://{host}");
    println!("P-Image-OSS Gallery — {url}");
    if open {
        let _ = Command::new("open").arg(&url).status();
    }
    let job = Job::new(native);
    // Bound simultaneous handlers, while keeping image transfers separate from
    // the inference child. The gallery root is resolved just once.
    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for r in server.incoming_requests() {
                    handle(r, &gallery, &job, &host, native);
                }
            });
        }
    });
    Ok(())
}
