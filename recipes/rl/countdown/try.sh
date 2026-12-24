set -eu
d=$1
name=$2
steps=$3
eole train -c "$d/$name.yaml" > "$d/$name.log" 2>&1
bash predict.sh "$d" "$name/step_$steps" "$name" probe -1
python check.py "$d" "$name"
