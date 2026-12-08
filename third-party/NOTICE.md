# Source notices

Original code: MIT (see [LICENSE](../LICENSE)).

Apple MLX (MIT): reference inverse-error-function polynomial, random counter layout, SIMD fragment mapping and reduction order in `src/native_metal/noise.metal`, `noise.rs`, `shaders/gemm.metal`, and `shaders/attention.metal` (formerly `projection.metal` and `block.metal`). See [MLX-LICENSE](MLX-LICENSE). The affine quantization algorithm in `src/quantize.rs` follows the MLX reference arithmetic. MLX is not linked or required.

Historical implementation references: minimax-h3-mlx and Diffusers ([Apache-2.0](APACHE-2.0)), and Phosphene ([MIT](PHOSPHENE-LICENSE)). Applicable third-party license terms remain in force.

Model rights are separate from code rights. MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved. See the pinned model licenses in the README.
