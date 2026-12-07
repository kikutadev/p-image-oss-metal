# Metal release preparation

Source snapshot: p-image-oss-mlx 13f9709 (2026-12-06). Independent release candidate; the original working repository is unchanged.

## v0.1.0 release-first roadmap (2026-12-07)

Current direction: ship a usable source release first, then continue
research toward the technical limit. Supersedes the earlier requirement
to keep optimizing before publication. Freeze the qualified BF16, Q4 Fast and Q4 Low Memory routes
(BF16 Reuse remains experimental); only fix release
blockers before the first release. Current baseline: c896cbc, 44 passing
standard tests. Source-only publication policy remains unchanged. Name presets by weight
precision and execution tradeoff, not artistic quality; retain all custom
controls. Historical Quality/Speed/Compact/Draft refer to the same routes.
Approved UI wording: Image Size, Model Precision, Inference Mode,
Upscale, Scale, Refinement Steps, VAE Precision, Tile Overlap,
Tile Batch Size, Attention Optimization, Weight Cache. Keep technical
parameters accessible; do not imply artistic quality rankings.

1000-star target (2026-12-07): make the first public source release
competitive and easy to understand. Prioritize a same-workload comparison
with the existing Rust/MLX implementation, record current 4MP evidence,
and qualify full 8MP generation. User explicitly scoped comparisons to
MLX only; no Python baseline, dependencies, or new model downloads. Do not substitute an unrelated model or claim
an isolated speedup from historical timings. Make README lead with measured
benefits and a short install-to-UI path, and set repository metadata. Keep
source-only distribution and approved UI terminology; no extra branches or
unnecessary options. Public visibility stays gated on final approval.

Release gates, in order:
1. **Current-build qualification.** From a fresh source checkout/build,
   verify CLI install, model status/verify, fixed seed 4MP full renders
   for BF16/Q4 Fast/Q4 Low Memory, full 8MP BF16 and Q4 Fast, and saved-latent
   refinement. Compare reference PNG/latent where applicable; inspect
   actual images; record elapsed time, footprint, RSS and resolution.
   Run GPU comparisons sequentially under comparable load; retain older
   results as historical, not current measurements. No optimization
   target or arbitrary speed threshold blocks release if supported
   workloads complete correctly.
2. **New-user onboarding.** Test documented setup, pinned model download,
   native Q4 conversion and error/recovery paths, without deleting or
   duplicating existing weights unnecessarily. Fresh network download
   remains unverified. Check available disk before allocating another
   model copy (89 GiB available at planning); document any untested
   path honestly. No claim about untested Mac configurations.
3. **Product QA.** Actual loopback GUI: model setup/verify, preset
   switching, generation, cancellation, gallery and refine. Verify
   CLI/UI share the measured settings; show only proven configurations
   as defaults. Keep diagnostic kernels and options separate. Confirm
   errors are actionable. Refresh the real GUI screenshot and existing
   performance graphic/table; no research chronology in README.
4. **Release audit and handoff.** Check tracked files and reachable git
   history for secrets, personal paths, weights and unintended artifacts;
   inspect dependency/source notices only for new changes or misplaced
   attribution. Preserve established MIT source-only boundary and
   separate model terms. Clean disposable outputs; retain reproducible
   evidence. Finish tests and release build; prepare v0.1.0 tag and
   concise GitHub release notes. Change repository visibility and publish
   only after explicit final approval; private push until then.

Current acceptance (2026-12-07): fresh source archive install and both
model checks passed; no MLX/Python/Node linkage. Real browser generation,
2× refinement, preset/custom selection, cancellation, gallery and both
model verification actions passed; screenshot refreshed. Pinned HF
revisions resolve and small files downloaded. Full new weight download
not performed. The first 4MP Q4 Fast attempt failed with GPU Hang during H3/Anima;
subsequent 3a83540 rerun completed in 190.807 s, 2.395 GiB footprint,
2.065 GiB RSS, exact PNG and latent. Latest sequential 4MP comparison: MLX 237.70 s wall, Metal 352.52 s
with H3 overlapping steps 4–8. Earlier quiet-start Metal 191.24 s;
1.24x observed throughput across sessions, not matched load. Both backends
exact to their own earlier references, cross-backend SSIM 0.974609.
8MP Q4 pair completed: 3456x2304, seed 173, MLX 516.82 s vs Metal
478.27 s wall, footprints 2.996/3.175 GiB, RSS 1.120/2.165 GiB.
No other known renderer sampled. SSIM 0.858590, latent cosine 0.968935;
visual differences include an additional central column in Metal.
This is usable high-resolution generation, not pixel parity. Same-latent decoder test: SSIM 0.999924, PSNR 63.91 dB, 92.68%
exact RGB pixels; all but five pixels within two RGB levels. Focus further
fidelity investigation on conditioning/noise/DiT rather than VAE.
Do not claim the different 4MP/8MP prompts isolate a resolution effect.
Latest full BF16 retest remains open. main is the only branch.
[QA evidence](assets/independent-metal-v01-qa.json).

Post-release research (not release gates):
- v0.1.x: measured Attention K/V reuse, exact SIMD projection throughput,
  CPU/GPU scheduling, decoder throughput and memory; prioritize real
  4MP/8MP end-to-end gains and repeatable measurements. Keep a small
  Pareto set of presets; no public option for every experiment.
- Later: 8MP+ and 16MP qualification, larger-image refinement, stronger
  quality workflows and model-specific customization, broader device
  testing, distribution improvements driven by user needs. Separate
  exact speed improvements from quality-changing experiments.

Arbitrary-image editing and reference-image encoding are outside v0.1.0.
The old MLX working repository remains reference/model storage only.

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


## 公開準備の引き継ぎ（2026-12-06）

### ゴール・作業の正本

独立した Rust / Metal 実装を、画質を優先しつつ高解像度で実用的な速度まで作り込み、第三者が導入・操作・再現できる形で公開する。速度改善のための実装コストは制約としない。メモリ増加を許容するが、速度・画質・物理メモリ・RSS・画像サイズの実測とトレードオフを示す。

- 正本: `imagen/models/p-image-oss-metal`（GitHub: `kikutadev/p-image-oss-metal`、private、main）。独立実装の変更はここで行う。旧 `p-image-oss-mlx` は参照・既存モデル保存先として扱い、同じ機能を二重開発しない。
- この PLAN.md を引き継ぎの入口とする。現行のユーザー向け操作は README.md / README.ja.md、技術・性能根拠は docs/benchmarks.md と assets の実測 JSON、実際のプリセットは assets/native-presets.json を参照する。会話履歴に依存しない。
- 既存の公開方針は MLX 版の cdf8eed / 78e1c45 を引き継ぐ。コードは MIT、由来のある部分の notice を保持し、モデル重みは同梱しない。同じライセンス論点の再調査を毎回繰り返さず、新たな由来や配布範囲の変更だけ確認する。既存方針では生成サンプルはソース公開候補に同梱しない。公開設定の変更自体は未実施。

### 引き継ぐ成果と根拠

- 9cdf9ed: Metal 専用リポジトリへ分離。テキストエンコーダー、DiT、VAE、ノイズ、重み管理を独立実装。MLX / Python / Node / CMake を推論ビルドに要求しない。
- 7dffe98 / 3686ed6: 独自 G64 Q4 変換器。公式 BF16 から全量変換 167.98 秒、15 シャード、947 テンソル全て既存 Q4 と型・形状・バイト完全一致。ピーク物理メモリ 0.82 GiB、RSS 10.38 GiB。CLI/GUI のモデル導入・検証に統合。既存モデルを用いた検証であり、新規ネットワーク取得は未確認。比較用複製は削除済み。[根拠](assets/independent-metal-q4-conversion.json)
- 47d8a2d / 267e59e: 独立候補で 1664×2432、8 ステップの Q4 CPU/GPU 経路とも基準 PNG・latent 完全一致。実測は上の milestone 34 および [経路比較](assets/independent-metal-route-qualification.json) を参照。旧測定では Compact が速かったが、milestone 35 の同セッション実測では融合 CPU + 8 層常駐の Speed が最短。名称を速度の保証としない。
- milestone 35 は完了。融合 CPU + 8 層常駐で 4MP 全生成・完全一致を確認し、Speed に採用済み。[根拠](assets/independent-metal-fused-qualification.json)。

### 公開までの残作業（優先順）

2026-12-07 の公開優先方針に更新。完了条件・順序は本書冒頭の
v0.1.0 release-first roadmap を正本とする。下記 milestone は技術的な
検証履歴であり、追加の高速化研究は公開の必須条件としない。

### 再開の手順

pj セッションで AGENTS.md を読み、Metal リポジトリの `git status` / `git log` と本書の最新 milestone を確認。既に作業中ならその担当の変更を優先し、完了済み項目は再実装しない。既存モデルは旧リポジトリのルートを `P_IMAGE_MODEL_DIR` に指定して利用できる。

```sh
cargo test --locked -- --test-threads=1
cargo build --release --locked
cargo tree --locked
P_IMAGE_MODEL_DIR=../p-image-oss-mlx target/release/p-image-oss-metal setup --verify-only --model q4
P_IMAGE_MODEL_DIR=../p-image-oss-mlx target/release/p-image-oss-metal presets
```

作業終了時は本書の未完了項目・最新検証のリンク・次の具体的な一手を更新してコミットする。測定記録の詳細は docs/benchmarks.md / JSON に残し、PLAN に重複転記しない。

- Milestone 35: production-equivalent fused CPU + 8 resident
  full render 241.651s, Compact same-session
  260.296s, exact Q4 PNG and latent, 7.16% shorter,
  footprint 8.097/1.711 GiB.
  Speed now uses measured fused8, explicit Custom control.
  No universal ranking; one run per route, no separated fusion
  or cache ablation at full generation. Next: compare fused
  0/4/8/16 resident blocks under matched load; improve DiT
  matrix throughput rather than adding more presets.

## Milestone 36: high-resolution release acceptance
Continue the release handoff above. Qualify the current Speed preset
at 8MP through the actual local UI, with the existing observatory
prompt/seed for comparison. Record measured time, memory, image and
latent validity; distinguish Q4-vs-BF16 similarity from exact parity.
Test fresh BF16 generation if the host remains available. Capture
a real settings/comparison UI screenshot without generated artwork
or private paths; sync README and UI evidence. Preserve private
visibility and the existing licensing boundary.

- Milestone 36: 4MP Quality actual GUI full render exact PNG/latent; model verification and cancellation exercised; README real GUI capture and resolution-aware comparison added. 8MP Speed cancelled due to concurrent memory pressure, no full-run result. Four-layer real 8MP wide-attention/GEMM diagnostic exact but no demonstrated speed gain; retain baseline. Half projection bounded recovery exact regression only. [Evidence](assets/independent-metal-release-acceptance.json). Remaining: quiet-host 8MP full BF16/Q4, final binary full render, GUI latent refine, fresh download path, isolated kernel/cache ablation.

## Milestone 37: resident cache and projection locality
Measure fused Q4 resident 0/4/8/16 with real 4MP input, two
20-layer passes per independent process, per-route peak memory
and exact output hashes; repeat zero as a load control. Do not
extrapolate short stack measurements to full render. Investigate
tile-major FP16 operand layout (contiguous K tiles) against the
current production projection using actual high-resolution
activations/weights; keep changes diagnostic unless a sustained
gain including packing is demonstrated. Preserve current presets
and release gates; avoid overlapping large cache runs with other
generators.

- Milestone 37: direct tiled Q4 CPU/FP16 GPU layout qualified.
  Real 20-layer ABBA 10.531→10.177 s, exact hashes and virtually
  unchanged footprint; 8-resident pair also 3.38% shorter.
  Full 4MP 400-layer CLI 228.108 s / 2.372 GiB, exact Q4
  PNG and latent. Speed now tiled / no resident; old fused
  cache retained in Custom and measured comparison. [Evidence](assets/independent-metal-tiled-layout.json).
  Remaining: 8MP full qualification, GUI latent refine, fresh
  model download. Next low-level focus: 8MP tile layout and
  VAE throughput; no unmeasured preset proliferation.

## Milestone 38: high-resolution decoder locality
Qualify the existing exact 8-element tile layout in the VAE's
biased dense projections, preserving per-64-row scaling, accumulation
and bias rounding. Compare actual 7.74MP latent decode with half8,
including CPU packing, full PNG equality and independent process
memory. Keep presets unchanged until demonstrated. Full 8MP generation
remains a release gate; avoid running it during unrelated GPU pressure.

- Milestone 38: exact VAE biased tile path and five 7.74MP
  decoder runs. All PNGs byte-identical; tile path not promoted
  because no demonstrated speed gain under variable load.
  Half8 batch4/8 lower-load 98.705/47.015 s; expose existing
  batch8 measurement in comparison, keep safe preset default.
  Actual pinned config/license download succeeded, no full weights
  download. [Evidence](assets/independent-metal-vae-tile-layout.json).
  8MP end-to-end BF16/Q4 and actual GUI latent refine still
  outstanding; avoid concurrent heavy generation.

## Milestone 39: high-resolution refinement and tiled throughput
Qualify tiled Q4 refinement through the actual GUI, using a retained
4MP reference image and its real latent, upscale to 2304x3360 with
one full denoising step. Compare with row-major Q4 on the same input,
including exact latent/PNG and per-process memory; distinguish
contended observations from matched speed measurements. Enable
Speed for refinement only after validation. Full 8MP generation
remains separate. Investigate high-resolution tiled GEMM throughput
without changing precision or reducing evaluated layers.

- Milestone 39: actual 7.74MP GUI latent refinement complete,
  50 DiT/36 VAE layers and saved recipe. Tiled/row-major same
  PNG and latent exactly; contended full-run 480.133/367.524 s.
  Speed now supports refinement, tested CLI expansion and real
  GUI selection. Low-load 8MP two-layer row/tile 2.913→2.716 s
  (6.78% shorter, exact), 16-element staging and blocked CPU
  write order rejected. [Evidence](assets/independent-metal-highres-refine.json).
  Remaining release gates: 8MP full eight-step BF16/Q4, fresh full
  model download, final release verification. Next performance
  target: larger output-tile GPU reuse; avoid unverified presets.

## Milestone 40: DiT matrix throughput
Prioritize the dominant DiT projection work, not image postprocessing.
Reuse the existing physical 64-row tile layout with 128×64 and 64×128
output workgroups, varying SIMD group counts without changing the K
accumulation sequence or per-64-row scales. Compare actual high-resolution
Q4 layers in symmetric order with exact output checks, and retain only
measured wins. No new user preset until full-image qualification.

- Milestone 40: 13 additional tiled GEMM variants evaluated on
  actual high-resolution DiT layers. All exact; no reproducible
  material speed improvement. Keep existing Speed route. Evidence:
  [workgroup sweep](assets/independent-metal-dit-workgroup.json).
  Next: instrument actual per-projection GPU time and target the
  dominant projection; evaluate fused gate/activation packing or
  independent SIMD-fragment staging before another broad tile sweep.

## Milestone 41: measured DiT phase bottleneck
Measure each production block phase on real 8MP input and verify the
profiled path against the normal output. Target the largest measured
phase, preserving BF16 rounding and accumulation order. Qualify with
matched real layers; do not add unverified presets.

- Milestone 41: profiled actual 8MP GPU phases; Attention 29.9%,
  FC1 27.4%, QKV 20.6%, other projections 21.0%. Exact shared FP32
  K/V + identity rescale skip improves matched 8-layer 4MP/8MP
  by 3.85%/6.56%. Auto Speed integrated; full 4MP 400 layers
  256.288s, 2.354 GiB footprint, PNG/latent exact. Full speed gain
  over historical 228.108s not established (steps varied). Extra
  native loads/tiled fragments not promoted. [Evidence](assets/independent-metal-attention-stage.json).
  Next focus FC1/QKV projection throughput (48% together), and
  matched 50-layer high-resolution attention comparison before
  claiming whole-render speedup. Keep release gates and presets.

## Milestone 42: projection fragment staging
Target FC1 and QKV (48% of measured 8MP GPU time). Keep the packed
weights and accumulation order, but stage B as paired columns for
32-bit SIMD fragment loads and reduce address arithmetic. Compare
individual projection GPU time and real 8MP layers against current
Speed; qualify before changing default or adding presets.

- Milestone 42: isolated actual QKV/FC1 activations and measured
  paired fragment loads and stores. All revised variants exact, but
  no repeatable speed gain under H3/Anima contention. Tiled FC1+SwiGLU
  fusion exact (29,360,128 hidden words); 168.302 -> 169.155 ms,
  avoids 112 MiB intermediate capacity for 2048 rows. No new default
  or preset. [Evidence](assets/independent-metal-projection-fragments.json).
  Next: fuse QKV layout/normalization only with exact phase validation,
  or investigate a genuinely different projection schedule. Recheck
  complete 50-layer workloads under matched load before promotion.

## Milestone 43: high-resolution exact attention arithmetic
Test checked scaled FP16 Q/K on the actual tiled Q4 renderer, using
current FP32 shared staging as baseline. Measure all 50 layers where
possible, compare output words, and retain full-precision fallback.
Evaluate the cost of checking/packing and do not promote a route
without matched output and timing evidence. No new dependencies.

- Milestone 43: checked Q/K on real tiled Q4, all 56 heads accepted
  in profiled layers, all measured outputs exact. No reproducible
  improvement over current shared FP32 attention. Split and mixed
  staging slower. Same 64x64 tile with five SIMD distributions tested
  on FC1/QKV, including all 7995 rows; no reproducible material win.
  Full 50-layer comparison invalidated by duplicate tool execution;
  both own processes stopped, single-route hash comparison added.
  [Evidence](assets/independent-metal-q4-checked-groups.json).
  Keep Speed/Quality/Compact unchanged. Next prioritize a different
  matrix computation schedule (not additional minor tile sweeps),
  and use separate bounded 50-layer runs for promotion evidence.

## Milestone 44: projection operand lookahead
Replace the synchronous packed GEMM staging loop with register
lookahead of the next reduction tile, overlapping global loads with
MMA while preserving the original accumulation order. Compare exact
real FC1/QKV outputs and measured time; test full layers if faster.

- Milestone 44: four packed GEMM register-lookahead variants; all
  exact. On real 7995-row QKV/FC1, best 350.695 -> 335.149 ms and
  462.524 -> 438.307 ms. Targeted FC1/QKV 8-layer comparisons
  improve 8MP medians (18.2%, 7.76%) but barely change 4MP (0.67%).
  Separate 50-layer tests completed, matching output hashes;
  69.758 vs 100.296 s with H3 concurrent only during candidate.
  Footprints 3.062/3.058 GiB. No controlled end-to-end gain; no
  production change. Read-only CLI/GUI comparison and README updated.
  [Evidence](assets/independent-metal-projection-lookahead.json).
  Next: isolate a matched full 50-layer pair and try persistent
  fragment reuse / fewer synchronization points across multiple
  reduction tiles; avoid another broad sweep of tile dimensions.

## Milestone 45: barrier-free fragment layout
Investigate a physical SIMD-fragment layout of both operands: each
lane loads four half2 fragments in one aligned 128-bit vector, with
no threadgroup staging or synchronization in GEMM. Preserve FP32
accumulation and BF16 rounding. Measure real QKV/FC1 including layout
conversion cost before promotion. Keep README focused on qualified
product features, curated presets and reproducible full renders;
research history belongs in docs/benchmarks.md and raw evidence.

- Milestone 45: barrier-free SIMD fragment GEMM, CPU NEON weight
  layout and direct activation packing. Actual 7995-row FC1/QKV
  19.03%/18.92% shorter; exact output. All four projections integrated:
  matched 8MP 8 layers 8.762→7.521 s; 50 layers 82.222→71.118 s,
  exact output, H3 concurrent during long test. Full 4MP 400 layers
  189.903 s, 2.381 GiB footprint, 4.966 GiB RSS, reference PNG/latent
  SHA-256 identical. Promote to Speed, retain tiled Custom; no new
  preset. [Evidence](assets/independent-metal-simd-fragments.json).
  Curated README shortened; diagnostic history stays in benchmarks.
  Next: qualify Speed fragment refine and full 8MP generation,
  profile new bottleneck, then reduce fragment fetch/Attention cost.
  README should show only useful qualified product metrics, not
  experimental history or failed variants.

## Milestone 46: fragment register reuse
Now that Q4 Speed uses barrier-free lane-major operands, measure
wider per-SIMD output tiles against the qualified 32x32 ownership.
Use the same physical layout and K accumulation order, fewer
redundant operand loads, no additional checkpoint or device buffers.
Keep README unchanged unless a qualified product metric changes.

- Milestone 46: wider per-SIMD output ownership, identical layout and
  arithmetic. At 2048 rows QKV 48.808→47.388 ms, FC1 65.047→63.111 ms;
  real 4MP eight layers 3.453→3.369 s, exact. 8MP trials conflicted
  with H3, insufficient for promotion. No preset or README change.
  [Evidence](assets/independent-metal-fragment-reuse.json).
  Next: profile current Speed when GPU is free, qualify full 8MP and
  refine, then target the largest remaining measured phase rather
  than tuning small variants under competing load.

## Milestone 47: decoder file-backed memory attribution
The Q4 presets differ in footprint but have almost equal peak RSS.
Test direct positional loading of VAE weights into existing Metal
buffers, avoiding faulting the full decoder checkpoint into this
process's mapping. Preserve QKV/gate ordering and exact decoder output.
Compare real 4MP decoder timing and per-process memory, and retain
only a measured useful route. Keep README concise; explain memory
counters in existing benchmark methodology.

- Milestone 47: direct positional VAE weight loading, preserving
  exact QKV and gate order. Decoder-only 4MP RSS 4.663->0.274 GiB,
  footprint 0.600->0.598 GiB, exact PNG; 50.139->42.331 s under
  variable H3 load. Full Compact 4MP RSS 4.947->0.808 GiB,
  footprint 1.711->1.708 GiB, 300.739 s (contended), exact PNG and
  latent. Stage high-water counters identify DiT as remaining
  peak. All presets use the direct loader; no additional switch.
  [Evidence](assets/independent-metal-vae-direct-read.json).
  Next: re-profile Speed DiT and focus on its dominant phase,
  then qualify full 8MP and refine under matched load.

## Milestone 48: profile current Speed and optimize its dominant phase
Measure current fragment GEMM and FP32 attention on real 8MP inputs
with phase-level GPU timestamps. Focus on the largest measured stage,
not historical bottlenecks. Preserve reference arithmetic; compare
matched whole blocks and record memory. Qualify presets only with
credible evidence; no research history in README.

- Milestone 48: actual 8MP Speed phase profiling finds Attention
  347.062 ms (30%), FC1 316.658 ms and QKV 238.028 ms. Implement
  local/global lane-major K/V staging and direct-register variants.
  Exact real outputs and padded-key multi-batch tests. Global lane8
  1494.362->1282.069 ms in contended 8MP sweep, but 4MP regression;
  direct loads much slower. No credible production speed gain or
  new preset. No extra global scratch (reuse dead QKV). Evidence:
  [phase measurements](assets/independent-metal-speed-attention-lanes.json).
  Next: avoid further broad sweeps under competing load; compare
  global lane8 in matched 8MP blocks, investigate reducing K/V
  traffic via reuse across more queries without changing FP32 order.
  Qualify current Speed full 8MP and refine when GPU is available.

## Milestone 49: exact query-tile reuse
User renewed independent technical-limit research after the 8MP MLX
comparison. Keep release-qualified routes until a measured replacement
is ready; no public visibility change. Reuse K/V across two 8-query
SIMD fragments with unchanged K8 MMA and 16-key online-softmax order.
Inspect the existing Metal FlashAttention clone for register/blocking
tradeoffs; implement independently. Compare actual 8MP layer timings,
peak memory and exact BF16 words, including padded query/key tails.
If not faster, keep research-only. MLX remains the sole comparison
backend; no new model downloads.

- Milestone 49: independently implement 16-query SIMD Attention with
  shared K/V fragments. Exact padded tails and 4MP/8MP real block
  output. Slower than baseline: 8MP Attention median 300.577 ms vs
  929.309/926.154 ms; 4MP 105.753 vs 267.578/322.244 ms. No promotion.
  Recheck wide-N fragment GEMM in clean sampled load: 8MP eight layers
  7.51786 -> 7.36336 s (-2.06%), all 42,981,120 output words exact.
  [Evidence](assets/independent-metal-query-reuse.json). Next qualify
  wider-N across full 50-layer timestep and full generation, then focus
  on projection throughput / upstream MLX fidelity. Keep production
  presets and concise README unchanged until end-to-end qualified.

## Milestone 50: fragment FC1 epilogue fusion
Test a barrier-free fused FC1/SwiGLU using the already-qualified physical
fragment layout. Load the activation fragment once for both gate and
value projections, retain FP32 accumulation and BF16 rounding before
SiLU. Compare against the actual fragment baseline on real Q4 weights
and activations. Aim to eliminate the large FC1 intermediate and reduce
projection time; do not promote a route without real exact output.
Wide-N full timestep validation remains a separate gate; avoid long
contended runs. Inspect the existing MLX Steel MMA clone for register
blocking, not runtime dependency or imported code.

- Milestone 50: independent fragment FC1/SwiGLU fusion exact at 2048
  and 7995 rows; GPU median 127.989->122.251 ms / 331.207->342.670 ms
  under H3. Actual 8MP two-layer peak footprint 3.041->2.723 GiB
  (-325.94 MiB), RSS unchanged, separate processes. Quiet-boundary
  ABBA 1.960174->1.964597 s, exact 42,981,120 words. Forced split
  execution matches baseline hash. 4MP first timestep, all 50 layers,
  baseline/wide-N/fused all 22,423,296 words exact; H3 overlap prevents
  speed ranking. [Evidence](assets/independent-metal-fragment-gate.json).
  Keep research-only until full-image qualification. Next: quiet-load
  full 4MP/8MP PNG/latent and memory comparison for fusion, then consider
  promotion without adding a preset. Wide-N remains a speed candidate.

## Milestone 51: end-to-end fragment qualification
Run the existing fused FC1 and wide-N projection candidates through the
production text, noise, all eight timesteps and VAE, using an opt-in
checkpoint test (no new public switch). Compare exact PNG and latent
against the existing 4MP reference. Record per-step and external peak
memory, use the same preset settings, avoid overlapping known renderers.
Consider the two routes separately, not a combined speed attribution.
Reference research: existing ggml/MLX clones, SwiGLU epilogue and MMA
blocking. Retain production defaults until measured qualification.

- Milestone 51: full 4MP original fused candidate completed, exact PNG
  and latent, all 400 layers. Fixed test-only fusion interception of
  short text-refiner blocks; require high-resolution compact Q4 mode5.
  Wall 191.24 -> 209.78 s, footprint 2.395 -> 2.202 GiB; separate
  sessions, VAE varied, no verified speed gain. 8MP FC1 recheck
  separate/original fused 255.678/244.751 ms; split-M 362.200/543.759 ms
  (different sessions), exact 114,616,320 words. Reject split-M.
  Existing ggml and metal-benchmarks clones reviewed. Production
  unchanged. Next: full wide-N quiet-load comparison and 8MP fused
  qualification only if speed/quality remain competitive; investigate
  upstream MLX fidelity and larger projection improvements.

## Milestone 52: wider-N full-render and projection-specific scheduling
Qualify the two-SIMD wide-N route on the fixed 4MP full render. Preserve
all 400 layers and exact PNG/latent. Other Stock rendering is active;
run after its current batch finishes, without stopping it. Compare
phase timings against the prior exact reference, and verify the change
with short paired actual-weight trials before any production promotion.
Inspect existing MLX Steel tile scheduling; test targeted projection
choices rather than assuming one tile geometry wins for every matrix.
No extra public presets or external inference dependencies.

- Milestone 52: wide-N 4MP all 400 DiT layers completed; final latent
  byte-identical to existing reference. Anima overlapped from step 2,
  interactivity retries recovered the DiT but VAE layer14/batch24
  failed with code1; no PNG. No speed claim. Preserve the saved latent
  locally for decoder-only recovery, rather than rerunning the DiT.
  Three exact fragment-layout row-stripe schedules (1/8/16 vs 4) added,
  synthetic GPU tail test passed for all and wide-N. Extend actual
  projection sweep to all four matrices using the direct fragment
  operands, not GPU-repacked comparison. Actual sweep deferred due
  concurrent Anima jobs. [Evidence](assets/independent-metal-fragment-scheduling.json).
  Next: qualify decoder-only recovery with saved latent on a quiet GPU,
  evaluate all four projection timings at 8MP, investigate VAE
  interactivity recovery without changing output. No preset promotion.

## Milestone 53: projection scheduling and decoder recovery
Decode the saved exact 4MP wide-N latent without repeating denoise;
measure the actual four 8MP projections with fragment stripe and wide-N
variants. Preserve exact BF16 outputs. Inspect decoder command boundaries
for safe interactivity retries. Select only measured improvements,
keep public presets until qualification.

- Milestone 53: recovered wide-N 4MP exact PNG from saved latent in
  22.999 s VAE, 0.606 GiB footprint, 0.281 GiB RSS; no known competing
  renderer sampled. Real 8MP all four projections six trials/route:
  wide-N consistently ~3% lower GPU time, sum of medians 634.939 ->
  615.623 ms; stripe1/8/16 indistinguishable from stripe4. All outputs
  exact. Adopt wide-N as the normal fragment kernel (64 threads instead
  of 128); baseline retained only for research. No public preset change.
  Unit tests pass including split-row and stripe tails. New full-render
  timing still open because Anima resumed during development; previous
  end-to-end values remain historical. Automatic VAE retry not added:
  in-place residuals mean naive replay can corrupt output. Next measure
  new CLI full 4MP/8MP and investigate transactional VAE recovery and
  larger DiT speed improvements. See existing scheduling evidence.

## Milestone 54: production wide-N and transactional decoder
Measure the promoted wide-N CLI on fixed 4MP Q4, preserve PNG/latent
identity, record stage time and memory. Make decoder layer submissions
transactional so transient interactivity errors can be retried without
reapplying residuals. Use one reusable alternate FP32 buffer, swap only
after completed command; retry bounded, split at attention/MLP boundary.
Test forced failure after intermediate writes and exact recovery.
Review existing ggml Metal command scheduling. No external dependency.

- Milestone 54: promoted wide-N normal CLI full4MP 288.60 s,
  all 400 layers and PNG exact; memory free 27–88%, no speed claim.
  Transactional VAE added; first residual out-of-place, swap after
  completion; bounded split retry from committed input. Full4MP
  software fault injection twice after GPU writes, exact all pixels.
  Same-latent ordinary CLI before/after 38.18/38.54 s,
  footprints 0.613/0.626 GiB; exact PNG.
  Actual driver interruption and latest combined full render not yet
  verified. [Evidence](assets/independent-metal-vae-recovery.json).
  Next: optimize the dominant DiT projections and Attention with
  matched actual-weight timing, retest full 8MP on quiet load.

## Milestone 55: wide-N register pipeline
Keep the promoted 32x64 SIMD ownership, test paired output stores,
sequential fragment pointers and preloading the next K8 operands before
current MMA. Compare all four real 8MP projections to current wide-N,
then verify complete layers if faster. Preserve every BF16 word. Review
existing MLX Steel fragment loader and MMA scheduling; independent code.

- Milestone 55: paired stores, pointer walk and register prefetch
  independently implemented on wide-N. Exact tail fixture; unsliced
  8MP QKV sweep interrupted by interactivity with Anima. Add test-only
  aligned projection slices, complete all 96 real 7995-row trials, all
  output words exact. Load varied with multiple renderers. No proven
  speed improvement, prefetch not selected, production unchanged.
  [Evidence](assets/independent-metal-wide-pipeline.json). Next favor
  architectural reduction in memory traffic and matched-load full 8MP
  measurements over further minor store-order variants.

## Milestone 56: public-source architecture cleanup
Prioritize maintainability before further experimental kernels. Preserve
all supported CLI/UI options, exact production shader source, arithmetic,
weight packing and execution order. Separate DiT weight preparation,
NEON packing, execution, diagnostic methods and tests; isolate denoise
research from production. Replace opaque phase masks with named phases.
Review MLX Steel's separation of loaders/MMA/epilogues and ggml's Metal
fusion organization without importing a general graph runtime. Run
normal and tuning builds/tests, source-only install and actual reference
render where load permits. Public visibility remains gated on approval.
