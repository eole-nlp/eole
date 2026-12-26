set -eu
d=$1
model=$2
name=$3
split=$4
k=$5
eole predict --model_path "$d/$model" --src "$d/$split-input.jsonl" --output "$d/$name-$split.txt" --beam_size 1 --max_length 24 --batch_size 128 --gpu_ranks 0 --top_k "$k" --seed 741 > "$d/$name-$split.log" 2>&1
