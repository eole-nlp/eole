#!/usr/bin/env bash
# Run from the repository root with an unused output directory.
set -euo pipefail
: "${MODELS:?Directory containing hf, ct2 and eole}"
: "${RESULTS:?New output directory}"
device=${DEVICE:-cuda:0}
case "$device" in
    cuda:0)
        : "${CUDA_VISIBLE_DEVICES:?Select one GPU}"
        batches=(1 4)
        engines=(transformers ct2 eole vllm)
        export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
        ;;
    cpu)
        batches=(1)
        engines=(ct2 eole)
        export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
        ;;
    *) echo "Use DEVICE=cpu or DEVICE=cuda:0" >&2; exit 1 ;;
esac
options=()
if [[ -n ${PROFILE:-} ]]; then options+=(--profile "$PROFILE"); fi
if [[ -n ${MAX_TOKENS:-} ]]; then options+=(--limit "$MAX_TOKENS"); fi
mkdir "$RESULTS"
reports=()
for batch in "${batches[@]}"; do
    for engine in "${engines[@]}"; do
        compile=0
        engine_options=()
        case "$engine" in
            ct2) py=${CT2_PYTHON:-python} ;;
            transformers) py=${HF_PYTHON:-python} ;;
            vllm) py=${VLLM_PYTHON:-python} ;;
            eole)
                py=${EOLE_PYTHON:-python}
                if [[ $device == cuda:0 ]]; then
                    compile=1
                else
                    engine_options+=(--cpu-backend "${EOLE_CPU_BACKEND:-native}")
                fi
                ;;
        esac
        file="$RESULTS/$engine-bs$batch.json"
        EOLE_TORCH_COMPILE="$compile" EOLE_COMPILE_MODE=0 "$py" -m benchmarks.genai.run \
            --models "$MODELS" --device "$device" --batch "$batch" --engine "$engine" \
            "${options[@]}" "${engine_options[@]}" --repeats "${REPEATS:-3}" --output "$file"
        reports+=("$file")
    done
done
"${EOLE_PYTHON:-python}" -m benchmarks.genai.report "${reports[@]}" | tee "$RESULTS/summary.md"
