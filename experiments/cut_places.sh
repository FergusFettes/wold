#!/usr/bin/env bash
# Cut a 21 km window round each place, so heights over the stream see the catchment. Usage: cut_places.sh places.csv out_dir
set -u
tail -n +2 "$1" | cut -d, -f1-3 | while IFS=, read -r name x y; do
  [ -d "$2/$name/open" ] && continue
  uv run --no-sync wold cut --bbox $((x - 10500)) $((y - 10500)) $((x + 10500)) $((y + 10500)) --res 1000 \
    --habitats mosaic --water natural --out "$2/$name" --overwrite < /dev/null > "$2/$name.log" 2>&1 || echo "$name failed"
done
