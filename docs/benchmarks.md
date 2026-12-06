# Native benchmark evidence

Measurements from the independent engine before extraction into this repository. Revisions refer to the source repository. No new full-render timing is claimed.

- [4 MP full Quality / Compact / historical Draft](../assets/independent-metal-presets-benchmark.json): same 1664×2432 prompt and seed 42, 8 steps, 400 layers. Exact PNG and latent compared to respective same-precision references; Q4 versus BF16 similarity is not aesthetic evaluation. Variable load and an interactivity retry prevent a controlled speed ranking.
- [8 MP artwork and kernel measurements](../assets/independent-metal-highres-benchmark.json): 3456×2304, seed 173, 8 steps, different prompt and concurrent workloads. No matched MLX render. Actual artwork hash is retained; the artwork itself is not bundled due to territorial license restrictions.
- [Speed qualification](../assets/independent-metal-speed-preset-benchmark.json): historical GPU Q4 route 271.45 s; current named preset failed or was interrupted. Not a qualified current speed result.
- [Configuration matrix](../assets/independent-metal-config-matrix-benchmark.json): distinguish decoder-only, projection-only and full-render results. CLI/UI data in [native-configurations.json](../assets/native-configurations.json).
- [Model similarity](../assets/independent-metal-model-similarity.json): matched reference comparisons, not aesthetic ratings.

Use `p-image-oss-metal benchmarks --json` for the included measured configurations. To run a new end-to-end test, set the model directory and invoke `generate` with a fixed prompt, seed, dimensions, preset, output path, `--save-latent --json`. Record complete wall time, reported footprint and RSS, system memory pressure, output hashes and the current commit. Compare equal-sized output files using `cargo run --release --example native_image_compare -- ...` (see the example's usage).

All memory values in the README are process measurements, not total machine consumption. Weight sizes refer only to the DiT.

## Independent Q4 conversion

[Full conversion evidence](../assets/independent-metal-q4-conversion.json). Local official BF16 → G64 in 167.98 s; 15 shards, 947 tensors all byte-identical to the earlier reference. Peak physical footprint 883,291,896 bytes; peak RSS 11,148,853,248 bytes. This is a one-time conversion, not an inference measurement. Host load was not controlled. Reproduce with the setup command and compare independently using `cargo run --release --example compare_checkpoints -- NEW_Q4 REFERENCE_Q4`.
