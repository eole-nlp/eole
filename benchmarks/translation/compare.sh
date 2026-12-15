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

eole_profile=${EOLE_PROFILE:-}
if [[ -z "$eole_profile" ]]; then
    if [[ "$device" == cpu ]]; then eole_profile=eager; else eole_profile=mode0; fi
fi
case "$eole_profile:$device" in
    eager:* | mode0:cuda:0) ;;
    *) echo "Use EOLE_PROFILE=eager on CPU or eager/mode0 on CUDA" >&2; exit 1 ;;
esac
read -r -a batches <<< "${BATCH_SIZES:-8 16 32}"
read -r -a engines <<< "${ENGINES:-eole transformers ct2 vllm}"
mkdir "$RESULTS"
for batch in "${batches[@]}"; do
    reports=()
    for engine in "${engines[@]}"; do
        weights=()
        eole_options=()
        compile=0
        case "$engine" in
            eole)
                py="${EOLE_PYTHON:-python}"
                weights=(--weights "$TG/eole")
                eole_options=(--eole-context-length "${EOLE_CONTEXT_LENGTH:-4096}")
                if [[ "$eole_profile" == mode0 ]]; then
                    compile=1
                    eole_options+=(--eole-flash)
                fi
                ;;
            transformers) py="${HF_PYTHON:-python}" ;;
            ct2) py="${CT2_PYTHON:-python}"; weights=(--weights "$TG/ct2") ;;
            vllm) py="${VLLM_PYTHON:-python}" ;;
            *) echo "Unknown engine: $engine" >&2; exit 1 ;;
        esac
        output="$RESULTS/$engine-bs$batch.json"
        EOLE_TORCH_COMPILE="$compile" EOLE_COMPILE_MODE=0 "$py" -m benchmarks.translation.run --engine "$engine" --snapshot "$TG/hf" \
            "${weights[@]}" "${eole_options[@]}" --data "$DATA" --device "$device" --batch-size "$batch" --limit "${MAX_TOKENS:-256}" \
            --warmups "${WARMUPS:-5}" --repeats "${REPEATS:-3}" --output "$output"
        reports+=("$output")
    done
    "${EOLE_PYTHON:-python}" -m benchmarks.translation.report "${reports[@]}" \
        | tee "$RESULTS/bs$batch.md"
done
