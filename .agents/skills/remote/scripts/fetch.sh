#!/bin/bash
# Stage one experiment without changing any existing results or figures.
set -euo pipefail
EXP=${1:?expected NN_name}
HOST=${2:-cenia}
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
REPO=${3:-$(basename "$ROOT")}
cd "$ROOT"
[[ "$EXP" =~ ^[0-9]{2}_[a-zA-Z0-9_]+$ && -d "experiments/$EXP" ]]
mkdir -p .temp
dest=$(mktemp -d ".temp/$EXP.XXXXXXXX")
echo "Staging raw files in $dest"
rsync -a --exclude summary.json --exclude summary.npz "$HOST:$REPO/experiments/$EXP/results/" "$dest/"
