<!-- built from paper/chapters by scripts/paper.py; edit those -->

# wold: the ground, water and weather of Britain under a model forest

Fergus Fettes

### Abstract

A riverbank and a dry hillside can share a kilometre square but give trees very different water supplies. wold (version 0.1.0) is a Python library that turns maps of terrain, geology, rivers and climate into versioned tiles for Great Britain. It divides each square into up to eight terrain habitats and calculates snow, soil water, the water table and river supply through each month. A coupled ecological model can return canopy cover for the next year. Finer local grids can supply that model with terrain, coast and peat in more detail, while water is still calculated by the kilometre square. Runs through time use reconstructed climate and changing sea level to explore how the ground could have changed since the start of the Holocene, 11,700 years ago. The national tiles and river lines are published as open data under CC BY 4.0.

Every rule and number either has a recorded source or is marked as assumed; about half (c. 50 %) are assumed. This technical report documents equations, sources, data licences and evaluation against simple baseline rules. The evaluation, made on one fixed version of the model, showed that wold predicts the yearly flow and the location of rivers usefully well, but it gave weak results for shallow water tables and several soil properties. For the past, the peat rules we tested predicted when bogs began less well than giving every bog the same age, and a rule using rainfall alone located mapped bog just as well. These results limit how wold should be used: as environmental input to ecological simulations, and as a tool for comparing ground processes across places and scenarios.
