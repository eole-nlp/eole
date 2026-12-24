set -eu
d=$1
shift
python run.py "$d" "$(cat "$d/initial")" "$@"
python evaluate.py "$d" "$@"
