# Metal release preparation

Source snapshot: p-image-oss-mlx e5503c9 (2026-12-06). Independent release candidate; the original working repository is unchanged.

Completion gates:
- Default build links no MLX, Python or Node runtime; no MLX-only source or examples.
- Explicit publisher-license acceptance and pinned BF16 installation; local Q4 converter still needed for a self-contained Compact preset.
- Native CLI, local UI and gallery tests; fresh high-resolution output verification and Speed qualification.
- English/Japanese README with scoped measured memory/time/quality and model license terms. Artwork retained only in original internal gallery: public display of outputs is restricted by Section V.4.
- Review tracked files, dependency licenses and public model terms. Resolve territorial restrictions and applicability to independent engine code before any public push.

Native image editing and arbitrary-image encoding are not part of this candidate.
