#!/usr/bin/env bash
# The whole of experiment 1, in one command: bash experiments/e1.sh out/e1/run <weald checkout>
# Individuals on seven places, then with lime's warm-summer rule read each year as a bracket; which signal of the weather
# does the work, on three; bins on every place; what inside each switch does the work.
set -euo pipefail
out=$1 weald=$2
some=clay,sandy_heath,wet_west,dry_riverbank,pinewood_glen,upland,chalk
run() { nice -n 10 uv run --with-editable "$weald" python experiments/switches.py "$@" --stores out/e1; }
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-6}
run "$out/individuals" --trees individuals --places "$some"
run "$out/limits" --trees individuals --places clay,upland,pinewood_glen --spec experiments/limits.yaml
run "$out/seed" --trees individuals --places "$some" --limits yearly_seed
run "$out/bins"
run "$out/parts" --spec experiments/parts.yaml
uv run --no-sync python experiments/effects.py "$out/bins" "$out/individuals" > "$out/summary.txt"
uv run --no-sync python experiments/effects.py "$out/individuals" "$out/seed" > "$out/seed.txt"
uv run --no-sync python experiments/limits.py "$out/limits" > "$out/limits.txt"
