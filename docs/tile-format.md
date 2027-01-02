# Tile format `wold-tiles/2`

A store is one directory per licence profile. The profile says which inputs were allowed; the output licence is in
`LICENCE.md` and under `licence` in the manifest. Everything in it can be read with `json` and any GeoTIFF reader.

```
<root>/<profile>/
  manifest.json
  LICENCE.md                 sources used, licence the output must carry, terms that travel with it, attributions
  CARD.md                    dataset card: fields, coverage, priors, sources, known faults
  static/<row>_<col>.tif     one file per block
  climate/<row>_<col>.tif
  habitat/<row>_<col>.tif    only if habitats were cut
  parts/<row>_<col>.tif      only if parts were asked for
```

**Blocks** are 256 x 256 cells by default, clipped to the box at its edges. Row and column count from the
north-west corner of the parent lattice, so every cut on one lattice shares block edges.

**Files** are cloud-optimised GeoTIFFs: float32, NaN for no data, band interleaved, DEFLATE, 128-cell internal
tiles, no overviews. Bands are described as `field` or `field.index`. Row 0 is the north edge.

## Manifest

| Key | Meaning |
|---|---|
| `format`, `wold`, `profile`, `region` | Format version, package version, licence profile, source set |
| `water`, `floodplain`, `heights` | Water mode (`present`, `natural` or `wild`), floodplain rule (`path` or `level`) and what heights over the stream count from (`water` or `ground`; absent means `ground`) in this cut |
| `width_rule`, `beds` | Bankfull width from the Hey rule (`hey`) or the River Habitat Survey fit (`rhs`). Bed levels smoothed along the channel (`even`) or taken from each pixel (`pixel`). Older stores omit these keys and use `hey` and `even`. |
| `licence` | `name`, `redistribute` (true, false or `non-commercial only`), the sources that force it, and `restrictions`: terms a source's own licence adds |
| `crs`, `res`, `bounds`, `shape` | EPSG code, cell size in metres, `[xmin, ymin, xmax, ymax]`, `[rows, cols]` |
| `lattice` | `y0`, `x0`, `NY`, `NX`: pass straight to weald's `Grid`, so random draws do not depend on the box |
| `fields` | Per field: `group`, `units`, `status`, `land_coverage`, `land_cells_missing`, `blocks_with_gaps` (`row_col`), `sources` (share of the cut each filled), `note`; optional `enum`, `period`, `confidence` |
| `groups` | Band order per group: a list of `{field, index}`; `index` is null, a month (0 = January) or a class |
| `classes` | Habitat classes in band order, with weald's `SiteClass` values |
| `call`, `code` | Everything `cut` was told, enough to run it again (`wold recut`), and the version and commit that did |
| `habitat`, `habitat_params` | Terrain used, diagnostics, and the parameters used by the cut with their sources or `prior`. Some unused parameters may also appear. |
| `sources` | Title, version, licence, raw files with their sha256, and `fitted_params` for survey fits used without reading the survey files |
| `blocks` | `group`, `path`, `row`, `col`, `bounds`, `bytes`, `sha256` |

`status` is `present` (every land cell has a value), `partial` or `missing`. A missing field has no band; it is
never filled with a default. **`confidence: prior` marks a value that comes from a rule, not a measurement.**

## Fields

| Field | Units | Shape after the grid | Note |
|---|---|---|---|
| `elevation` | m | | mean of the fine terrain |
| `slope` | deg | | mean slope of the fine terrain, not the slope between cells |
| `aspect` | deg | | downslope direction of the mean gradient, clockwise from north; NaN on flat ground |
| `land_fraction` | 1 | | share that is not sea or tidal water; weald's land mask is `>= 0.5` |
| `open_water_fraction` | 1 | | mapped inland water, under the cut's water mode |
| `bedrock_class`, `superficial_class` | enum | | names are in `fields[...].enum` |
| `base_status` | 0-1 | | **prior**: the mean of the drift and bedrock values where the drift has a value, otherwise bedrock alone. Even peat is averaged with the rock, so neither this field nor `base_status[class]` identifies bog |
| `dammed_lake` | enum | | **prior**; `wild` water only. A natural lake that a dam changed, given back at about its size of 1904. Not for scoring lakes |
| `texture_first`, `texture_coarsest` | enum | | topsoil texture named first, and the coarsest named, for the ground the soil forms from |
| `clay_named` | 0-1 | | 1 where clay is among the textures named |
| `rock_unit`, `drift_unit` | enum | | commonest rock and loose cover by how they carry water. Till counts as clayey if the first named texture is finer than sandy loam. Only if units were asked for |
| `gleyed_share` | 1 | | share of the soil map unit that is gley. `missing` unless a source for it was asked for |
| `depth_to_bedrock` | m | | only if a source for it was asked for |
| `soil_depth` | m | | **prior**: `1.5 exp(-slope / 20 deg)`. No soil survey is behind it |
| `tas`, `pr` | degC, mm/month | 12 | monthly means; `period` says of when |
| `pet` | mm/month | 12 | potential evaporation, Thornthwaite and Mather 1957, from `tas` and latitude. ForClim's drought tolerances assume it. Runs use it only where told `evaporation="warmth"` |
| `pet_sun` | mm/month | 12 | potential evaporation of short grass, Penman-Monteith (FAO-56 eq. 6), from the Met Office's averages of warmth, daily range, sun, damp and wind. What runs use. British cuts only; an older store gains it by `wold sun` |
| `pet_hargreaves` | mm/month | 12 | potential evaporation of short grass, Hargreaves and Samani 1985 (FAO-56 eq. 52), from `tas`, `dtr` and latitude |
| `dtr` | K | 12 | mean daily maximum less mean daily minimum |
| `rsds` | MJ/m2/day | 12 | sunshine on a level surface. Some 4 % over what the Met Office's hours of sun give for Britain, most in spring (experiments/sunshine_check.yaml). CHELSA v2.1 only; `missing` under CHELSA-TraCE21k |
| `site_fraction[class]` | 1 | classes | sums to 1 in every cell |
| `soil_depth[class]`, `base_status[class]` | m, 0-1 | classes | override the class bundle. A class absent from a cell carries the cell mean |

| `height_over_stream[class]` | m | classes | mean height over the water of the stream each pixel drains to. A channel narrower than its pixel has its water one bank height below the pixel's ground. The riverbank has the height of its bank top, `0.497 W^0.421` for a channel `W` m wide, from River Habitat Survey |
| `wetness[class]` | 0-1 | classes | saturated share of the soil, below. Water and riverbank keep their class value |
| `wetness_rescaled[class]` | 0-1 | classes | the same times 0.1967, so that Britain averages what the class values give (0.105). A class no longer averages its own value |
| `hill_lift[class]` | 1 | classes | **prior**, optional: how far the ground stands into the wind, class mean |
| `part_to_hollow`, `part_drain`, `part_slope` | m, 1/m, 1 | 5 | **prior**, only if parts were asked for. The ground that is not water, bank or floodplain, in fifths, slowest to drain first: way to the nearest channel, slope over that way, slope |

**Wetness** is `min(R a / (T tan slope), 1)` (O'Loughlin 1986; Montgomery and Dietrich 1994): `R` the cell's
runoff (below), `a` upslope area per metre of contour, `T` transmissivity from the geology. `T` is a **prior**, so trust
the pattern more than the level: doubling `T` takes the Humber window's mean from 0.52 to 0.40. It is computed on
pixels of about 50 m, because `a / tan slope` depends on pixel size. It ignores drains in every water mode.

`flood_days`, `scour` and `treeless` are the same everywhere for a class, so they are only in `classes`. The
`wetness` there is the default; the two fields above are options, both priors.

**Runoff** sets wetness and channel width. It is yearly rain less yearly evaporation, and evaporation is
`P / sqrt(1 + (P / PET)^2)` (Turc 1954; Pike 1964), which nears `pet` where rain is ample and rain where it is scarce.

## Water modes

`present` is the map as it is. `natural`, in Britain, removes from OS VectorMap: reservoirs (HydroLAKES type 2, or
an OS Open Names name such as Reservoir, Pit or Dock); channels with no natural OS Open Rivers link along them; and
pools with no such link, unless they have a natural name or lie among hills. A link counts as dug by its name, its
form, or by being unnamed and straight. Elsewhere only HydroLAKES reservoirs go. `habitat.mapped_water_ha` in the
manifest says what each rule removed. `wild` is `natural` with the natural lakes among those reservoirs given back at the size they had about 1904, in Britain only. It is the mode of the usual national store. In every mode channels start at 1 km2 of drained ground, 16 km2 on bare chalk. Terrain is today's in every mode, so a removed reservoir leaves its flat surface behind.

## Reading it

```python
import wold
tile = wold.fetch((480000, 418000, 490000, 428000), "open", "out/humber-1km")   # opens only the blocks it needs
tile.fields["tas"]          # (10, 10, 12)
tile.grid.lattice           # y0, x0, NY, NX
```

`root` may be an `http(s)` URL; blocks are then read by range request. `verify=True` checks local checksums.

## What a weald reader has to add

`tests/test_weald.py` has a minimal adapter that passes `check_ground`. Beyond copying fields it must:

- compute `t_cold`, `t_warm`, `gdd5`, `moisture`, `swc_top` and `swc_sub` from `tas`, `pr`, `pet` and soil depth;
- repeat the climate for every year, as the store holds one average year;
- decide what to do with NaN in cells that are not land, and with a field marked `missing`.
