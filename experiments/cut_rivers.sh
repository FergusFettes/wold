#!/usr/bin/env bash
# The two places whose window cuts off a river that crosses the cell, with the land upstream as context (catchments.py, and OS Terrain 50 at 50 m).
set -euo pipefail
cd "$(dirname "$0")/.."
cut() { uv run wold cut --bbox "$2" "$3" "$4" "$5" --res 1000 --habitats mosaic --water natural --context "$6" "$7" "$8" "$9" --out "$1"; }
cut "$1/dry_riverbank" 465000 340000 486000 361000 380000 280000 500000 400000
cut "$1/pinewood_glen" 209000 813000 230000 834000 195000 805000 235000 840000
