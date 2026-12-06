# Metal release preparation

Source snapshot: p-image-oss-mlx a4ec12f (2026-12-06). Independent release candidate; the original working repository is unchanged.

Completion gates:
- Default build links no MLX, Python or Node runtime; no MLX-only source or examples.
- Explicit publisher-license acceptance and pinned BF16 installation; native Q4 converter integrated; verify all converted tensor payloads against the existing MLX-generated G64 pack.
- Native CLI, local UI and gallery tests; fresh high-resolution output verification and Speed qualification.
- English/Japanese README with scoped measured memory/time/quality and model license terms. Follow the existing MLX source-only release candidate (cdf8eed, 78e1c45); retain artwork internally.
- Review tracked files, dependency licenses and public model terms. Reuse existing release licensing boundary; do not change visibility as part of this preparation.

Native image editing and arbitrary-image encoding are not part of this candidate.
