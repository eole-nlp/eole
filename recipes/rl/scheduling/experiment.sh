#!/usr/bin/env bash
# Run from the repository root with a converted Qwen3.5-0.8B-Base checkpoint.
set -euo pipefail
base=${1:?Pass the converted model directory}
out=${2:?Pass an empty output directory}
if [[ -e "$out/double" || -e "$out/single" || -e "$out/matched" ]]; then
    echo "Choose a fresh output directory." >&2
    exit 1
fi
here=recipes/rl/scheduling
python "$here/run.py" "$base" "$out/single" warm --single
python "$here/run.py" "$base" "$out/double" warm
for rate in 1e-6 2e-6 5e-6 2e-5 5e-5; do
    for method in sft grpo all filtered; do
        python "$here/run.py" "$base" "$out/double" "$method" --seed 7 --lr "$rate" --pilot
    done
done
for seed in 11 22 33 44 55; do
    for method in sft grpo all filtered; do
        rate=$(python "$here/report.py" "$out/double" "$method")
        python "$here/run.py" "$base" "$out/double" "$method" --seed "$seed" --lr "$rate"
    done
done
mkdir "$out/matched"
cp "$out/double/warm.safetensors" "$out/matched/"
for seed in 11 22 33 44 55; do
    python "$here/run.py" "$base" "$out/matched" filtered --seed "$seed" --lr 1e-6
done
python "$here/report.py" "$out/double" > "$out/summary.json"
