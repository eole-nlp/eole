#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
cd "$(dirname "$0")"
curl -fsSL https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json -o "$d/svamp.json"
echo "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e  $d/svamp.json" | sha256sum -c -
python prepare.py "$src" "$d"
python prompts.py "$d"
eole train -c "$d/warm.yaml" > "$d/warm.log" 2>&1
python arms.py "$d"
bash predict.sh "$d" base base greedy sample
bash predict.sh "$d" warm/step_375 warm candidates greedy sample
python score.py "$d" filter
for arm in sft filtered grpo mixed; do
    bash run.sh "$d" "$arm"
done
python score.py "$d" | tee "$d/results.json"
