#!/usr/bin/env bash
# The arms of bench_floor.yaml, one place at a time. bench_floor.sh OUT STORES NATION LINES WEALD PLACE...   WOLD_RAW_PATH set
out=$1 stores=$2 nation=$3 lines=$4 weald=$5; shift 5
export OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
for place in "$@"; do
  for arm in one four open soak; do
    extra=(--water-steps 4); [[ $arm == one ]] && extra=(--water-steps 1)
    [[ $arm == open || $arm == soak ]] && extra+=(--open-floor "$lines")
    [[ $arm == soak ]] && extra+=(--flood-soak)
    o=$out/${arm}_$place; mkdir -p "$out"
    [[ -f $o/table.csv ]] && continue
    python3 ~/orchestrator/tree-lib/slot.py uv run --with "$weald" python -u experiments/switches.py "$o" --spec experiments/bench_wet.yaml \
      --sites experiments/places_wet.csv --stores "$stores" --nation "$nation" --places "$place" --seeds 2 "${extra[@]}" > "$o.log" 2>&1
    echo "$arm $place exit $?"
  done
done
