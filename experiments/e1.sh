#!/usr/bin/env bash
# The whole of experiment 1, in one command: bash experiments/e1.sh out/e1/run <weald checkout>
# Bins on every place, individuals on four contrasting ones, lime's warm-summer rule read each year as a bracket, then
# what inside each switch does the work.
set -euo pipefail
out=$1 weald=$2
some=clay,sandy_heath,wet_west,dry_riverbank
run() { nice -n 10 uv run --with-editable "$weald" python experiments/switches.py "$@" --stores out/e1; }
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-6}
run "$out/bins"
run "$out/individuals" --trees individuals --places "$some"
run "$out/seed" --limits yearly_seed
run "$out/parts" --spec experiments/parts.yaml
uv run --no-sync python experiments/effects.py "$out/bins" "$out/individuals" > "$out/summary.txt"
uv run --no-sync python experiments/effects.py "$out/bins" "$out/seed" > "$out/seed.txt"
