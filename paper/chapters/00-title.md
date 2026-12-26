<!-- built from paper/chapters by scripts/paper.py; edit those -->

# wold: the ground, water and weather of Britain under a model forest

Fergus Fettes

### Abstract

A riverbank and a dry hillside can share a kilometre square but give trees very different water supplies. wold (version 0.1.0) is a Python library that cuts terrain, geology, rivers and climate into versioned tiles for Great Britain. It represents up to eight terrain habitats per square and steps snow, soil water, the water table and river supply through each month. A coupled ecological model can return canopy cover for the next year. Finer local grids supply cell-level terrain, coast and peat to that model while retaining kilometre-scale hydrology. Runs through time use reconstructed climate and changing sea level to explore how the ground could have changed since the start of the Holocene. The national tiles and river lines are published as open data under CC BY 4.0.

Every rule and number has a record of its source, or is marked as assumed; about half are. The technical report documents equations, sources, data licences and evaluation against simple baseline rules. The frozen evaluation found useful skill in yearly river flow and river location, but weak results for shallow water tables and several soil properties. The tested Holocene peat rules gave poorer initiation dates than a single common age, and a rainfall-only rule matched their skill in locating mapped bog. These results bound the use of wold as environmental forcing for ecological simulations and as a tool for comparing ground processes across places and scenarios.
