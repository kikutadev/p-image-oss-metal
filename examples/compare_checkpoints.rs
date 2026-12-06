//! Compare two checkpoint packs independent of shard boundaries and metadata.
use anyhow::{Result, ensure};
use p_image_oss_metal::checkpoint::Checkpoint;
use std::path::Path;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(args.len() == 2, "usage: compare_checkpoints FIRST SECOND");
    let a = Checkpoint::open(Path::new(&args[0]))?;
    let b = Checkpoint::open(Path::new(&args[1]))?;
    println!(
        "{} tensors have identical dtype, shape and payload",
        a.compare_exact(&b)?
    );
    Ok(())
}
