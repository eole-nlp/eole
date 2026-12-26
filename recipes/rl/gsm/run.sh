set -eu
d=$1
name=$2
eole train -c "$d/$name.yaml" > "$d/$name.log" 2>&1
bash predict.sh "$d" "$name/step_16" "$name" greedy sample
