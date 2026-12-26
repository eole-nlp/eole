#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
cd "$(dirname "$0")"
python data.py "$d"
python warm.py "$d" "$src"
python syntax.py "$d" any
python evaluate.py "$d"
bash predict.sh "$d" base base probe -1
python check.py "$d" base
if [[ ${PROBE_ALTERNATIVES:-0} == 1 ]]; then
    python syntax.py "$d" syntax
    bash try.sh "$d" warm 100
    bash try.sh "$d" short 10
    bash try.sh "$d" syntax 40
fi
bash try.sh "$d" any 40
echo any/step_40 > "$d/initial"
python evaluate.py "$d" start
bash worker.sh "$d" grpo-11 filtered-11 filtered-22 grpo-22 filtered-33 grpo-33
python report.py "$d"
