#!/usr/bin/env bash
# The riverbank steps and the dry-year loss with measured soil storage: bash experiments/reruns.sh <out> <weald checkout>
# A run whose output exists is skipped. NPROC caps the trees' threads, NUMBA_NUM_THREADS the water's.
set -euo pipefail
out=$1 weald=$2
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-2} NPROC=${NPROC:-2}
mkdir -p "$out/steps" "$out/storage"
py() { nice -n 10 uv run --with-editable "$weald" python "$@"; }
step() { [ -s "$out/steps/$1-$2.txt" ] || { py experiments/bank_steps.py "$1" "$2" --out "$out/steps" > "$out/steps/$1-$2.tmp" && mv -f "$out/steps/$1-$2.tmp" "$out/steps/$1-$2.txt"; }; echo "$1 $2 done, $SECONDS s"; }
store() { [ -s "$out/storage/$1.txt" ] || { py experiments/storage.py "$1" --stores out/e1-river --factors "$2" > "$out/storage/$1.tmp" && mv -f "$out/storage/$1.tmp" "$out/storage/$1.txt"; }; echo "storage $1 done, $SECONDS s"; }
for p in dry_riverbank pinewood_glen upland; do step bank "$p"; done
step newark_old_areas dry_riverbank
for p in dry_riverbank coast sandy_heath fen; do step cells "$p"; done
for p in upland dry_east clay dry_riverbank sandy_heath coast fen limestone wet_west pennine_moor pinewood_glen; do store "$p" moderate; done
store chalk moderate,silt
