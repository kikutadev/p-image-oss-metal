# Metal release preparation

Source snapshot: p-image-oss-mlx 13f9709 (2026-12-06). Independent release candidate; the original working repository is unchanged.

Completion gates:
- Default build links no MLX, Python or Node runtime; no MLX-only source or examples.
- Explicit publisher-license acceptance and pinned BF16 installation; native Q4 converter integrated; sampled 37,440 groups across all 208 projections with exact packed words, scales and biases. Full conversion completed in 167.98 s, all 947 tensors match the existing G64 pack in dtype, shape and payload. GUI verification completed. No fresh download or full render in this extracted candidate yet.
- Native CLI, local UI and gallery tests; fresh high-resolution output verification and Speed qualification.
- English/Japanese README with scoped measured memory/time/quality and model license terms. Follow the existing MLX source-only release candidate (cdf8eed, 78e1c45); retain artwork internally.
- Review tracked files, dependency licenses and public model terms. Reuse existing release licensing boundary; do not change visibility as part of this preparation.

Native image editing and arbitrary-image encoding are not part of this candidate.

## Independent performance work (milestone 34)
This Metal-only repository is now the authoritative development target.
Keep the old MLX working tree unchanged. Reuse installed immutable
weights via --model-dir (do not duplicate checkpoints). Correct
Speed/Compact semantics using measured time and physical footprint;
test fresh 4MP eight-step generation in this release candidate.
Investigate resident CPU-prepared weights as an exact speed candidate,
and record output equality, memory and elapsed time. Do not promote
unmeasured combinations. Keep the small shared CLI/UI preset catalog.

- Milestone 34: Metal-only repository authoritative; standalone
  Q4 CPU/GPU full pair exact to reference, 464.044/373.631 s,
  footprint 2.332/1.710 GiB. Presets renamed Speed CPU and
  Compact GPU; current Compact faster, load varied. Fused CPU
  prepare 43.928→27.558 ms, actual weight hash exact; 8-layer
  real input diagnostic exact, but variable load and no full
  fused render. Keep mode 3 tuning-only. Resident4 adds 2.871
  GiB; not promoted. Next: qualify full fused run and quiet
  matched comparison; consider higher-memory speed only if
  sustained throughput improves. No runtime MLX dependency.

## Milestone 35
Qualify the fused CPU preparation in a production-equivalent full
4MP render. Measure actual 50-layer passes and bounded residency
before choosing a preset. Use exact Q4 parity, elapsed time and
physical footprint; label routes descriptively if fastest is not
established. Clean own jobs and duplicate outputs.
