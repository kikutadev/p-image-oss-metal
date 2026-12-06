# Metal release preparation

Source snapshot: p-image-oss-mlx 13f9709 (2026-12-06). Independent release candidate; the original working repository is unchanged.

Completion gates:
- Default build links no MLX, Python or Node runtime; no MLX-only source or examples.
- Explicit publisher-license acceptance and pinned BF16 installation; native Q4 converter integrated; sampled 37,440 groups across all 208 projections with exact packed words, scales and biases. Full conversion completed in 167.98 s, all 947 tensors match the existing G64 pack in dtype, shape and payload. GUI verification completed. No fresh download or full render in this extracted candidate yet.
- Native CLI, local UI and gallery tests; fresh high-resolution output verification and Speed qualification.
- English/Japanese README with scoped measured memory/time/quality and model license terms. Follow the existing MLX source-only release candidate (cdf8eed, 78e1c45); retain artwork internally.
- Review tracked files, dependency licenses and public model terms. Reuse existing release licensing boundary; do not change visibility as part of this preparation.

Native image editing and arbitrary-image encoding are not part of this candidate.
