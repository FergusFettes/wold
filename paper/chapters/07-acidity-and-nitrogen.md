## 7. Soil acidity and nitrogen

### 7.1 Soil acidity (run separately)

**The model keeps an account of bases, and pH follows from it.** Bases are the calcium, magnesium and similar elements that make soil less acid. Each year, in each of two layers (the top 0.2 m, and below):

$$B_{t+1} = B_t + \text{litter} + \text{air} + \text{weathering} + \text{dissolved carbonate} - \text{uptake} - q\,[BC]$$

$B$ is exchangeable bases (eq/m²), $q$ drainage (m a year) and $[BC]$ the concentration of bases in the draining water (eq/m³). Three further relations are needed, all from the VSD model (Posch et al. 2003):

- *Exchange* (Gapon), $E_B$ being the share of exchange sites (the cation exchange capacity, CEC) held by bases:
$$E_B = \frac{1}{1 + \left(K_H[H] + K_{Al}[Al]^{1/3}\right)/\sqrt{[BC]_{mol}}}, \qquad [BC]_{mol} = \frac{[BC]}{2000}$$
  Here $[H]$, $[Al]$ and $[BC]_{mol}$ are in mol/l. The 2000 turns eq/m³ into mol/l for bases of charge two. The two constants are Gapon's, by soil group.
- *Charge:* $[BC] = [HCO_3^-] + [\text{organic anions}] - [H^+] - 3\,[Al^{3+}]$, all but aluminium in eq/m³ and aluminium in mol/m³, so that three charges go with each, plus bases that balance sea salt and strong acids.
- *Aluminium* as a power of $[H^+]$, by soil group.

The program finds the pH at which the bases held, drained and taken up all balance. **What we added to VSD:** a second layer, litter and uptake by plants, carbonate, and calcite as an upper limit to pH.

**Organic acids** follow Oliver et al. (1983; Mapping Manual 2004, eq. 5.47). An alternative formula (Santore) carries a tenth of the charge at pH 4. We chose Oliver's because it fits soil water from two Scottish podzols. That is a choice based on two sites, not a validation.

*What this leaves out:* podzol formation, humus build-up, nitrogen, and any effect on the trees. The carbonic acid constant is fixed at 8 °C, while calcite's follows the site's temperature (`GAP 13`).

**Nitrogen is a fixed table, not a process.** For ground that has never been farmed, wold gives a low, middle and high supply of nitrogen (kg N/ha a year) for each kind of ground (`params.NITROGEN`). *This table is mostly guesswork.* The middle values are 60 on sand, 80 on chalk and till, 90 on limestone, clay and hard rock, 120 on river-laid ground, 85 in fen and 10 on bog.

Only the values for sand and hard rock are based on measurements from two or more woods, all of them abroad or read at second hand. On a bog the 10 is an assumption that matters to trees. Off bogs the engine passes no nitrogen figure to the trees at all; a tree model has to be told to use the table. Nitrogen from polluted air is not added (`GAP 24`).
