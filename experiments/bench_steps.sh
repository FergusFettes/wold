#!/usr/bin/env bash
# One step a month against four on the places of places.csv (bench_floor.yaml). bench_steps.sh OUT STORES NATION WEALD PLACE...   WOLD_RAW_PATH set
out=$1 stores=$2 nation=$3 weald=$4; shift 4
export OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
for place in "$@"; do
  for steps in one four; do
    extra=(--water-steps 4); [[ $steps == one ]] && extra=(--water-steps 1)
    o=$out/${steps}_$place; mkdir -p "$out"
    [[ -f $o/table.csv ]] && continue
    python3 ~/orchestrator/tree-lib/slot.py uv run --with "$weald" python -u experiments/switches.py "$o" --spec experiments/bench_dry.yaml \
      --stores "$stores" --nation "$nation" --places "$place" --seeds 2 "${extra[@]}" > "$o.log" 2>&1
    echo "$steps $place exit $?"
  done
done
