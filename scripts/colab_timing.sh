#!/usr/bin/env bash
# Run scripts/timing_pilot.py on a fresh Colab GPU, fetch the result JSON into
# results/timing/, and release the VM (also on failure or Ctrl-C).
#
# Usage: scripts/colab_timing.sh [timing_pilot.py options]
#   GPU=L4 scripts/colab_timing.sh --configs regular --steps 4 --eval-examples 10
#
# Env: GPU (default A100), SESSION (default jepa-timing),
#      MODEL (default unsloth/Llama-3.2-1B-Instruct, an ungated mirror; padding
#      is forced to the right to match the official tokenizer).
set -euo pipefail

GPU=${GPU:-A100}
SESSION=${SESSION:-jepa-timing}
MODEL=${MODEL:-unsloth/Llama-3.2-1B-Instruct}
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
REMOTE=/content/llm-jepa-compute
STAMP=$(date +%Y%m%d-%H%M%S)
RESULT=results/timing/colab-$GPU-$STAMP.json
STAGE=$(mktemp -d)

cleanup() {
    colab stop -s "$SESSION" >/dev/null 2>&1 || true
    rm -rf "$STAGE"
}
trap cleanup EXIT

# The upload carries no .git, so record the commits it was built from.
(cd "$ROOT" && python3 -m jepa_hpml.env) > "$STAGE/.git-state.json"
if grep -q '"dirty": true' "$STAGE/.git-state.json"; then
    echo "warning: uncommitted changes; the recorded commits do not fully describe this run" >&2
fi
COPYFILE_DISABLE=1 tar -czf "$STAGE/repo.tgz" \
    --exclude .git --exclude __pycache__ --exclude results \
    --exclude upstream/spider_data.zip \
    -C "$ROOT" . -C "$STAGE" .git-state.json

colab new -s "$SESSION" --gpu "$GPU"
colab upload -s "$SESSION" "$STAGE/repo.tgz" /content/repo.tgz

PILOT_ARGS=$(printf '%q ' --model "$MODEL" --force-right-padding --out "$RESULT" "$@")
colab exec -s "$SESSION" <<EOF
import subprocess

def sh(cmd, cwd="$REMOTE"):
    print(f"\$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"failed ({p.returncode}): {cmd}")

sh("mkdir -p $REMOTE && tar -xzf /content/repo.tgz -C $REMOTE", cwd="/content")
sh("pip install -q -r requirements.txt")
sh("python scripts/timing_pilot.py $PILOT_ARGS")
EOF

mkdir -p "$ROOT/results/timing"
colab download -s "$SESSION" "$REMOTE/$RESULT" "$ROOT/$RESULT"
echo "saved $ROOT/$RESULT"
