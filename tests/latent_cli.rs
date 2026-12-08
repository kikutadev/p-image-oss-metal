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
