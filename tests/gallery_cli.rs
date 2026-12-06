use std::process::Command;

#[test]
fn gallery_indexes_external_images_without_copying_or_exposing_paths() {
    let folder = tempfile::tempdir().unwrap();
    let external = folder.path().join("external.png");
    image::RgbImage::new(8, 8).save(&external).unwrap();
    let gallery = folder.path().join("gallery");
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_p-image-oss-metal"))
            .env("P_IMAGE_GALLERY_DIR", &gallery)
            .args(args)
            .output()
            .unwrap()
    };
    let path = external.to_str().unwrap();
    assert!(run(&["gallery", "add", path]).status.success());
    assert!(run(&["gallery", "add", path]).status.success());
    let result = run(&["gallery", "list"]);
    assert!(result.status.success());
    let items: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(items.as_array().unwrap().len(), 1);
    assert_eq!(items[0]["name"], "external.png");
    assert!(items[0]["url"].as_str().unwrap().starts_with("/images/"));
    assert!(items[0].get("kind").is_none());
    assert!(items[0].get("editable").is_none());
    assert!(items[0].get("path").is_none());
    assert!(external.exists());
    assert_eq!(std::fs::read_dir(gallery.join("media")).unwrap().count(), 0);
    std::fs::remove_file(external).unwrap();
    let items: serde_json::Value =
        serde_json::from_slice(&run(&["gallery", "list"]).stdout).unwrap();
    assert_eq!(items.as_array().unwrap().len(), 0);
}
