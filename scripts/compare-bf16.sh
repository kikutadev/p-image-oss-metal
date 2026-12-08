#!/bin/bash
# Compare the historical memory-heavy MLX profile, streamed MLX Fast,
# and native Metal with the same original BF16 checkpoint.
set -euo pipefail
if [ "$#" -ne 7 ]; then
    echo 'Usage: compare-bf16.sh MLX_BIN METAL_BIN MODEL_DIR WIDTH HEIGHT SEED OUTPUT_DIR' >&2
    exit 2
fi
mlx=$1; metal=$2; model=$3; width=$4; height=$5; seed=$6; out=$7
repo=$(cd "$(dirname "$0")/.." && pwd)
compare="$repo/target/release/examples/native_image_compare"
for bin in "$mlx" "$metal" "$compare"; do
    [ -x "$bin" ] || { echo "Missing executable: $bin" >&2; exit 2; }
done
mlx=$(cd "$(dirname "$mlx")" && pwd)/$(basename "$mlx")
metal=$(cd "$(dirname "$metal")" && pwd)/$(basename "$metal")
model=$(cd "$model" && pwd)
checkpoint="$model/source/comfy/diffusion_models/p-image-oss_bf16.safetensors"
[ -f "$checkpoint" ] && [ -d "$model/source/diffusers" ] || exit 2
prompt=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["artwork_case"]["prompt"])' "$repo/assets/independent-metal-highres-benchmark.json")
mkdir "$out"
out=$(cd "$out" && pwd)
export P_IMAGE_GALLERY_DIR="$out/gallery"
export P_IMAGE_MODEL_DIR="$model"
printf '%s\n' "$prompt" > "$out/prompt.txt"
printf '%s\n' "$width $height $seed BF16 8" > "$out/workload.txt"
snapshot() {
    date -u +%FT%TZ
    memory_pressure -Q
    sysctl vm.swapusage
    ps -axo pid=,etime=,comm= | awk '/h3-metal|anima-metal|p-image-oss|ming-metal|illustrious/ && !/awk/ {n=$NF; sub(/^.*\//,"",n); print $1,$2,n}'
}
{ sw_vers; sysctl -n hw.model hw.memsize; git -C "$repo" rev-parse HEAD; shasum -a 256 "$mlx" "$metal"; stat -f '%z %m' "$checkpoint"; snapshot; } > "$out/context.txt"
(while :; do snapshot; sleep 10; done) > "$out/load.log" & monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
run() {
    local label=$1; shift
    printf '%s\n' "$label" >> "$out/progress.txt"
    local code=0
    /usr/bin/time -l "$@" > "$out/$label.json" 2> "$out/$label.log" || code=$?
    printf '%s\t%s\n' "$label" "$code" >> "$out/exit.tsv"
    snapshot >> "$out/context.txt"
}
# Exactly the historical 12 GiB resident settings, with only workload changed.
fast=(--prefetch-weights --defer-chunks --cache-mib 512 --schedule-decoder --pipeline-blocks 4)
run mlx-stream "$mlx" advanced generate "$model/source/diffusers" "$checkpoint" "$prompt" "$width" "$height" "$seed" "$out/mlx-stream.png" --latent-output "$out/mlx-stream.npy" "${fast[@]}"
run mlx-resident "$mlx" advanced generate "$model/source/diffusers" "$checkpoint" "$prompt" "$width" "$height" "$seed" "$out/mlx-resident.png" --latent-output "$out/mlx-resident.npy" "${fast[@]}" --resident-mib 12288
run metal "$metal" generate "$prompt" --preset bf16 --size "${width}x${height}" --seed "$seed" --latent-output "$out/metal.f32" -o "$out/metal.png" --json
if [ -s "$out/mlx-stream.png" ] && [ -s "$out/mlx-resident.png" ]; then
    "$compare" "$out/mlx-stream.png" "$out/mlx-resident.png" > "$out/resident-quality.json"
    cmp -s "$out/mlx-stream.npy" "$out/mlx-resident.npy" && echo identical > "$out/mlx-latent-parity.txt" || echo different > "$out/mlx-latent-parity.txt"
fi
if [ -s "$out/mlx-stream.png" ] && [ -s "$out/metal.png" ]; then
    "$compare" "$out/mlx-stream.png" "$out/metal.png" > "$out/metal-quality.json"
    "$compare" --latent "$out/mlx-stream.npy" "$out/metal.f32" "$width" "$height" > "$out/metal-latent-quality.json"
fi
grep -E ' real |maximum resident set size|peak memory footprint' "$out"/*.log || true
cat "$out/exit.tsv"
awk '$2 != 0 {bad=1} END {exit bad}' "$out/exit.tsv"
