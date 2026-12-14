#!/usr/bin/env bash
# Run from the repository root. Each process owns one GPU and one resident engine.
set -euo pipefail

: "${TG:?Directory containing hf, eole and ct2 models}"
: "${DATA:?Frozen translation JSON file}"
: "${RESULTS:?New output directory}"
device="${DEVICE:-cuda:0}"
if [[ "$device" != cpu ]]; then
    : "${CUDA_VISIBLE_DEVICES:?Select one GPU index or UUID}"
fi

export EOLE_TORCH_COMPILE=0
read -r -a batches <<< "${BATCH_SIZES:-8 16 32}"
read -r -a engines <<< "${ENGINES:-eole transformers ct2 vllm}"
mkdir "$RESULTS"
for batch in "${batches[@]}"; do
    reports=()
    for engine in "${engines[@]}"; do
        weights=()
        case "$engine" in
            eole) py="${EOLE_PYTHON:-python}"; weights=(--weights "$TG/eole") ;;
            transformers) py="${HF_PYTHON:-python}" ;;
            ct2) py="${CT2_PYTHON:-python}"; weights=(--weights "$TG/ct2") ;;
            vllm) py="${VLLM_PYTHON:-python}" ;;
            *) echo "Unknown engine: $engine" >&2; exit 1 ;;
        esac
        output="$RESULTS/$engine-bs$batch.json"
        "$py" -m benchmarks.translation.run --engine "$engine" --snapshot "$TG/hf" \
            "${weights[@]}" --data "$DATA" --device "$device" --batch-size "$batch" --limit "${MAX_TOKENS:-256}" \
            --warmups "${WARMUPS:-5}" --repeats "${REPEATS:-3}" --output "$output"
        reports+=("$output")
    done
    "${EOLE_PYTHON:-python}" -m benchmarks.translation.report "${reports[@]}" \
        | tee "$RESULTS/bs$batch.md"
done
