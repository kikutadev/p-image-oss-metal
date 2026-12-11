//! Bad latent input and output collisions must fail before model/GPU work.
use std::{fs, process::Command};

#[test]
fn latent_commands_validate_before_inference() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.f32");
    let output = dir.path().join("output.f32");
    let data: Vec<u8> = (0..96)
        .flat_map(|i| (i as f32 * 0.25 - 4.).to_le_bytes())
        .collect();
    fs::write(&input, &data)?;
    let run = |args: &[&str]| -> std::io::Result<std::process::Output> {
        Command::new(env!("CARGO_BIN_EXE_p-image-oss-metal"))
            .current_dir(dir.path())
            .args(args)
            .output()
    };
    let resize = [
        "resize-latent",
        "input.f32",
        "32",
        "32",
        "32",
        "32",
        "output.f32",
    ];
    let result = run(&resize)?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(fs::read(&output)?, data);
    assert!(!run(&resize)?.status.success());
    assert_eq!(fs::read(&output)?, data);
    let bad_decode = |w, h| {
        run(&[
            "decode",
            "missing.safetensors",
            "missing.json",
            "input.f32",
            w,
            h,
            "decoded.png",
        ])
    };
    for (w, h) in [("0", "32"), ("8192", "8192"), ("32", "48")] {
        let result = bad_decode(w, h)?;
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("latent"));
    }
    let mut bad = data.clone();
    bad[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&input, &bad)?;
    let result = bad_decode("32", "32")?;
    assert!(String::from_utf8_lossy(&result.stderr).contains("nonfinite latent"));
    fs::write(&input, &data[..data.len() - 1])?;
    let result = bad_decode("32", "32")?;
    assert!(String::from_utf8_lossy(&result.stderr).contains("latent input length"));
    assert!(!dir.path().join("decoded.png").exists());
    assert_eq!(fs::read_dir(dir.path())?.count(), 2);
    Ok(())
}

#[test]
fn render_batch_rejects_invalid_manifests_before_inference() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let manifest = dir.path().join("batch.json");
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_p-image-oss-metal"))
            .current_dir(dir.path())
            .args([
                "render-batch",
                "missing-root",
                "missing-checkpoint",
                "batch.json",
            ])
            .output()
    };
    let entry = serde_json::json!({"prompt":"a blue cup","width":64,"height":64,"seed":42,"output":"out.png"});
    for (value, expected) in [
        (serde_json::json!([]), "expected 1"),
        (
            serde_json::json!([entry.clone(), entry.clone()]),
            "duplicate batch output",
        ),
        (
            serde_json::json!([{"prompt":"x","width":65,"height":64,"seed":42,"output":"out.png"}]),
            "invalid image geometry",
        ),
        (
            serde_json::json!([{"prompt":"x","width":64,"height":64,"seed":42,"output":"out.png","unexpected":true}]),
            "unknown field",
        ),
    ] {
        fs::write(&manifest, serde_json::to_vec(&value)?)?;
        let result = run()?;
        assert!(!result.status.success());
        assert!(
            String::from_utf8_lossy(&result.stderr).contains(expected),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(!dir.path().join("out.png").exists());
    }
    fs::write(&manifest, vec![b' '; 65537])?;
    let result = run()?;
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("64 KiB"));
    Ok(())
}

#[test]
fn public_batch_rejects_unsupported_options_before_gpu() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let gallery = dir.path().join("gallery");
    for (flags, expected) in [
        (vec![], "explicit preset"),
        (vec!["--preset", "unknown"], "unsupported batch preset"),
        (
            vec!["--preset", "q4-fast", "--preset", "q4-fast"],
            "duplicate batch option",
        ),
        (
            vec!["--preset", "q4-fast", "--size", "64x64"],
            "unsupported batch option",
        ),
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_p-image-oss-metal"))
            .current_dir(dir.path())
            .env("P_IMAGE_GALLERY_DIR", &gallery)
            .args(["generate-batch", "absent.json"])
            .args(flags)
            .output()?;
        assert!(!result.status.success());
        assert!(
            String::from_utf8_lossy(&result.stderr).contains(expected),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(!gallery.exists());
    }
    Ok(())
}

#[test]
fn decode_batch_preflight_never_publishes_invalid_requests() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("good.f32"), vec![0; 96 * 4])?;
    fs::write(dir.path().join("short.f32"), vec![0; 96 * 4 - 1])?;
    for (tail, expected) in [
        (
            vec!["good.f32", "a.png", "good.f32", "a.png"],
            "duplicate decode output",
        ),
        (
            vec!["good.f32", "a.png", "short.f32", "b.png"],
            "invalid latent input length",
        ),
        (vec!["good.f32", "a.invalid"], "image format"),
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_p-image-oss-metal"))
            .current_dir(dir.path())
            .args([
                "decode-batch",
                "missing.safetensors",
                "missing.json",
                "32",
                "32",
            ])
            .args(tail)
            .output()?;
        assert!(!result.status.success());
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(error.to_lowercase().contains(expected), "{error}");
        assert!(!dir.path().join("a.png").exists() && !dir.path().join("b.png").exists());
    }
    Ok(())
}
