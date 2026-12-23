set -eu
d=$1
model=$2
name=$3
for mode in "${@:4}"; do
  k=0
  if [[ $mode != greedy ]]; then k=-1; fi
  eole predict --model_path "$d/$model" --src "$d/$mode.jsonl" --output "$d/$name-$mode.txt" --beam_size 1 --max_length 96 --batch_size 64 --gpu_ranks 0 --top_k "$k" --seed 741 > "$d/$name-$mode.log" 2>&1
done
