#!/bin/bash
# Compare full prompt-to-PNG renders with the same G64 Q4 model directory.
set -euo pipefail
if [ "$#" -ne 9 ]; then
    echo 'Usage: compare-mlx.sh MLX_BIN METAL_BIN MODEL_DIR WIDTH HEIGHT SEED PROMPT METAL_PRESET OUTPUT_DIR' >&2
    exit 2
fi
mlx=$1; metal=$2; model=$3; width=$4; height=$5; seed=$6; prompt=$7; preset=$8; out=$9
case "$preset" in q4-fast|q4-low-memory) ;; *) echo 'Choose q4-fast or q4-low-memory.' >&2; exit 2;; esac
repo=$(cd "$(dirname "$0")/.." && pwd)
compare="$repo/target/release/examples/native_image_compare"
for bin in "$mlx" "$metal" "$compare"; do
    [ -x "$bin" ] || { echo "Missing executable: $bin" >&2; exit 2; }
done
[ -d "$model/source/diffusers" ] && [ -d "$model/dit-q4" ] || {
    echo 'Expected the existing shared model layout (source/diffusers and dit-q4).' >&2; exit 2;
}
# Never overwrite another benchmark directory.
mkdir "$out"
out=$(cd "$out" && pwd)
export P_IMAGE_GALLERY_DIR="$out/gallery"
export P_IMAGE_MODEL_DIR="$(cd "$model" && pwd)"
printf '%s\n' "$prompt" > "$out/prompt.txt"
printf '%s\n' "$width $height $seed $preset" > "$out/workload.txt"
snapshot() {
    date -u +%FT%TZ
    memory_pressure -Q
    # Known competing jobs, without machine-specific paths. Not proof of isolation.
    ps -axo pid=,etime=,comm= | awk '/h3-metal|anima-metal|p-image-oss|ming-metal/ && !/awk/ {n=$NF; sub(/^.*\//,"",n); print $1,$2,n}'
}
{ sw_vers; sysctl -n hw.model hw.memsize; shasum -a 256 "$mlx" | awk '{print "MLX", $1}'; shasum -a 256 "$metal" | awk '{print "Metal", $1}'; snapshot; } > "$out/context.txt"
(while :; do snapshot; sleep 10; done) > "$out/load.log" & monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
# Same flags as the existing MLX Fast text-to-image preset.
/usr/bin/time -l "$mlx" advanced generate "$P_IMAGE_MODEL_DIR/source/diffusers" "$P_IMAGE_MODEL_DIR/dit-q4" "$prompt" "$width" "$height" "$seed" "$out/mlx.png" --latent-output "$out/mlx.npy" --prefetch-weights --defer-chunks --cache-mib 512 --schedule-decoder --pipeline-blocks 4 --expand-q4 > "$out/mlx.json" 2> "$out/mlx.log"
snapshot >> "$out/context.txt"
/usr/bin/time -l "$metal" generate "$prompt" --preset "$preset" --size "${width}x${height}" --seed "$seed" --latent-output "$out/metal.f32" -o "$out/metal.png" --json > "$out/metal.json" 2> "$out/metal.log"
snapshot >> "$out/context.txt"
"$compare" "$out/mlx.png" "$out/metal.png" > "$out/quality.json"
"$compare" --latent "$out/mlx.npy" "$out/metal.f32" "$width" "$height" > "$out/latent-quality.json"
(cd "$out" && shasum -a 256 mlx.png metal.png mlx.npy metal.f32) > "$out/hashes.txt"
printf '\nElapsed time, RSS, physical footprint (bytes):\n'
grep -E ' real |maximum resident set size|peak memory footprint' "$out/mlx.log" "$out/metal.log"
cat "$out/quality.json" "$out/latent-quality.json"
