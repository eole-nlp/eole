#!/usr/bin/env bash
# Run from the repository root with an unused output directory.
set -euo pipefail
: "${MODELS:?Directory containing hf, ct2 and eole checkpoints}"
: "${DATA:?Frozen manifest from benchmarks.audio.prepare}"
: "${RESULTS:?New output directory}"
language=${LANGUAGE:-en}
model_id=${MODEL_ID:-openai/whisper-small}
device=${DEVICE:-cuda:0}
eole_profile=${EOLE_PROFILE:-}
if [[ -z "$eole_profile" ]]; then
    if [[ "$device" == cpu ]]; then eole_profile=eager; else eole_profile=mode0; fi
fi
case "$eole_profile:$device" in
    eager:* | mode0:cuda:0 | mode2:cuda:0) ;;
    *) echo "Use EOLE_PROFILE=eager on CPU or eager/mode0/mode2 on CUDA" >&2; exit 1 ;;
esac
case "$device" in
    cuda:0)
        : "${CUDA_VISIBLE_DEVICES:?Select one GPU}"
        batches=${BATCHES:-"1 8"}
        engines=${ENGINES:-"transformers ct2 eole vllm"}
        export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
        ;;
    cpu)
        batches=1
        engines=${ENGINES:-"ct2 eole"}
        export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
        ;;
    *) echo "Use DEVICE=cpu or DEVICE=cuda:0" >&2; exit 1 ;;
esac
if [[ ${EOLE_DECODE_GRAPH:-0} == 1 && "$eole_profile" == eager ]]; then
    echo "Explicit replay requires mode0 or mode2" >&2
    exit 1
fi
compile_mode=0
if [[ "$eole_profile" == mode2 ]]; then compile_mode=2; fi
mkdir "$RESULTS"
for batch in $batches; do
    reports=()
    for engine in $engines; do
        engine_options=()
        weights=()
        compile=0
        case "$engine" in
            ct2)
                py=${CT2_PYTHON:-python}
                weights=(--weights "$MODELS/ct2")
                ;;
            transformers) py=${HF_PYTHON:-python} ;;
            vllm) py=${VLLM_PYTHON:-python} ;;
            eole)
                py=${EOLE_PYTHON:-python}
                weights=(--weights "$MODELS/eole")
                if [[ "$eole_profile" == mode[02] ]]; then
                    compile=1
                    engine_options+=(--eole-flash)
                    if [[ ${EOLE_DECODE_GRAPH:-0} == 1 ]]; then
                        engine_options+=(--eole-decode-graph)
                    fi
                fi
                if [[ $device == cpu ]]; then
                    engine_options+=(--cpu-backend "${EOLE_CPU_BACKEND:-native}")
                fi
                ;;
            *) echo "Unknown engine: $engine" >&2; exit 1 ;;
        esac
        file="$RESULTS/$engine-bs$batch.json"
        EOLE_TORCH_COMPILE="$compile" EOLE_COMPILE_MODE="$compile_mode" "$py" -m benchmarks.audio.run \
            --data "$DATA" --snapshot "$MODELS/hf" --engine "$engine" --device "$device" \
            --model "$model_id" \
            --batch-size "$batch" --language "$language" "${weights[@]}" "${engine_options[@]}" \
            --warmups "${WARMUPS:-2}" --repeats "${REPEATS:-3}" --output "$file"
        reports+=("$file")
    done
    "${EOLE_PYTHON:-python}" -m benchmarks.audio.report "${reports[@]}" \
        | tee "$RESULTS/bs$batch.md"
done
