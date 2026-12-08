//! Exercise the shipped loopback server without downloading a model or using the GPU.
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    process::{Child, Command, Stdio},
    thread,
    time::Duration,
};

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn metal_only_http_contract() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    let host = format!("127.0.0.1:{port}");
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_p-image-oss-metal"))
            .args(["ui", "--port", &port.to_string(), "--no-open"])
            .env("P_IMAGE_GALLERY_DIR", dir.path().join("gallery"))
            .env("P_IMAGE_MODEL_DIR", dir.path().join("models"))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?,
    );
    let mut ready = false;
    for _ in 0..100 {
        anyhow::ensure!(server.0.try_wait()?.is_none(), "UI exited before readiness");
        if TcpStream::connect(&host).is_ok() {
            ready = true;
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    anyhow::ensure!(ready, "UI did not bind");
    let request = |method: &str,
                   path: &str,
                   host_header: &str,
                   headers: &str,
                   body: &[u8],
                   expected: u16|
     -> anyhow::Result<Vec<u8>> {
        let mut stream = TcpStream::connect(&host)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        write!(
            stream,
            "{method} {path} HTTP/1.0\r\nHost: {host_header}\r\nConnection: close\r\nContent-Length: {}\r\n{headers}\r\n",
            body.len()
        )?;
        stream.write_all(body)?;
        let mut response = Vec::new();
        stream.read_to_end(&mut response)?;
        let boundary = response
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| anyhow::anyhow!("missing response headers"))?;
        let head = std::str::from_utf8(&response[..boundary])?;
        anyhow::ensure!(
            head.split_whitespace().nth(1) == Some(expected.to_string().as_str()),
            "{method} {path}: {head}"
        );
        Ok(response[boundary + 4..].to_vec())
    };
    let get = |path: &str| request("GET", path, &host, "", &[], 200);
    let local = "X-P-Image-Local: 1\r\nContent-Type: application/json\r\n";
    let models: serde_json::Value = serde_json::from_slice(&get("/api/models")?)?;
    assert_eq!(
        models,
        serde_json::json!([{"model":"q4","installed":false},{"model":"bf16","installed":false}])
    );
    let html = String::from_utf8(get("/")?)?;
    assert!(html.contains("id=\"benchmarks-open\""));
    assert!(!html.contains("id=\"ref-picker\""));
    assert_eq!(
        get("/api/presets")?,
        include_bytes!("../assets/native-presets.json")
    );
    assert_eq!(
        get("/api/benchmarks")?,
        include_bytes!("../assets/native-configurations.json")
    );
    request("GET", "/api/gallery", "invalid.example", "", &[], 403)?;
    request("POST", "/api/cancel", &host, "", &[], 403)?;
    request(
        "POST",
        "/api/cancel",
        &host,
        "X-P-Image-Local: 1\r\nOrigin: https://invalid.example\r\n",
        &[],
        403,
    )?;
    request("POST", "/api/cancel", &host, local, &[], 200)?;
    for extra in [
        serde_json::json!({"operation":"edit"}),
        serde_json::json!({"refs":["bad"]}),
        serde_json::json!({"reference_area":65536}),
        serde_json::json!({"model":"q4-g128"}),
        serde_json::json!({"operation":"refine","input":"../invalid"}),
        serde_json::json!({"preset":"q4-fast","vae_batch":8}),
    ] {
        let mut body = serde_json::json!({"operation":"generate","prompt":"test","model":"q4","profile":"fast"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        request(
            "POST",
            "/api/generate",
            &host,
            local,
            &serde_json::to_vec(&body)?,
            400,
        )?;
    }
    request(
        "POST",
        "/api/setup",
        &host,
        local,
        br#"{"model":"q4-g128","verify":true}"#,
        400,
    )?;
    request(
        "POST",
        "/api/setup",
        &host,
        local,
        br#"{"model":"q4"}"#,
        400,
    )?;
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(2, 2).write_to(&mut png, image::ImageFormat::Png)?;
    let png = png.into_inner();
    let result: serde_json::Value = serde_json::from_slice(&request(
        "POST",
        "/api/import/png",
        &host,
        "X-P-Image-Local: 1\r\nX-P-Image-Name: sample.png\r\n",
        &png,
        200,
    )?)?;
    let id = result["id"].as_str().unwrap();
    assert_eq!(get(&format!("/images/{id}"))?, png);
    request("POST", "/api/import/jpg", &host, local, &png, 400)?;
    let gallery: serde_json::Value = serde_json::from_slice(&get("/api/gallery")?)?;
    assert_eq!(gallery.as_array().unwrap().len(), 1);
    assert!(gallery[0].get("path").is_none());
    let state: serde_json::Value = serde_json::from_slice(&get("/api/job")?)?;
    assert_eq!(state["state"], "idle");
    Ok(())
}
