# Contributing

Start with the [development guide](docs/DEVELOPMENT.md). Use an Apple silicon Mac with the supported Metal toolchain.

- For a bug report, include macOS version, Mac model, commit, preset, dimensions, seed, reproduction command and relevant error. Remove private paths, prompts and credentials unless you intend to share them.
- For a code change, keep the default and `native-gemm-tuning` builds working. Run formatting, Clippy and tests from the development guide.
- For performance changes, report actual workload timings, peak footprint, RSS, output comparison and host load. Distinguish kernel timings from full generation and exact arithmetic from approximation.
- Keep model weights and generated images out of the repository. Preserve source attribution and use the separate model license when running tests.

Small focused pull requests are easier to review. Include the reason for the change and what was verified.
