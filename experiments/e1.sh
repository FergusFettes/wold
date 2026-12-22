#!/usr/bin/env bash
# The whole of experiment 1, in one command: bash experiments/e1.sh out/e1/run <weald checkout>
# Individuals on seven places; which signal of the weather does the work, on three; bins on every place, then with lime's
# warm-summer rule read each year as a bracket; what inside each switch does the work; the three rules for lime's seed.
set -euo pipefail
out=$1 weald=$2
some=clay,sandy_heath,wet_west,dry_riverbank,pinewood_glen,upland,chalk
run() { nice -n 10 uv run --with-editable "$weald" python experiments/switches.py "$@" --stores out/e1-river; }
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-6}  # and NPROC to cap the trees' threads
run "$out/individuals" --trees individuals --places "$some"
run "$out/limits" --trees individuals --places clay,upland,pinewood_glen --spec experiments/limits.yaml
run "$out/bins"
run "$out/seed" --limits yearly_seed
run "$out/parts" --spec experiments/parts.yaml
for rule in yearly yearly_seed pigott; do
  for trees in bins individuals; do
    run "$out/lime/$rule-$trees" --spec experiments/lime.yaml --limits "$rule" --trees "$trees"
  done
  uv run --no-sync python experiments/effects.py "$out/lime/$rule-bins" "$out/lime/$rule-individuals" > "$out/lime/$rule.txt"
done
uv run --no-sync python experiments/effects.py "$out/bins" "$out/individuals" > "$out/summary.txt"
uv run --no-sync python experiments/effects.py "$out/bins" "$out/seed" > "$out/seed.txt"
uv run --no-sync python experiments/limits.py "$out/limits" > "$out/limits.txt"
