# Scientific rigor and development protocol

Shared across `wold`, `weald`, `wights`, and `palimpsest`. Mirrors the house-style model: edited here, followed everywhere.
The live register of every dataset's tier and exposure history lives in the shared exposure ledger (maintained by the librarian outside the public repositories; each repo's `AGENTS.md` gives its local path).

## 1. Three validation tiers

Keep development, confirmation, and release claims strictly separate:

| Tier | What lives here | How it may be used | How results are labelled |
|---|---|---|---|
| **Tier 1 — `dev-panel`** | Build halves and all already-opened ("spent") sites/splits. | Open and reusable for iterative development, diagnostics, parameter estimation, and paired regression checks. Use a frozen diverse panel, show every site's paired delta, and run leave-region-out checks to spot single-landscape dependence. | Always labelled **`building`** (development evidence, never independent proof — even with cross-validation). |
| **Tier 2 — `shut-confirmation`** | Unread external sites and held test splits. | **Pre-opening gate:** open only once (a) the candidate clears Tier 1, (b) no known upstream invariant bug confounds the test (e.g. wrong timestep, broken forcing, capped rule), and (c) candidate commit, forecast, and analysis are frozen in advance. | Independent confirmation (one shot; once opened, move to `dev-panel` in the exposure ledger). |
| **Tier 3 — `sealed-release`** | Sacred 10% (or pre-designated) release holdouts. | Never shrink or modify existing seals retroactively. Open only at milestone releases or publication claims, from a clean committed check, and publish verbatim regardless of outcome. | Release / publication evidence. |

### Exposure ledger & boundaries
- Log every dataset in the shared exposure ledger whenever it informs a parameter, metric, threshold, or exclusion.
- **Separate outcomes from coordinates and forcing:** keeping a site's *observations* sealed does not ban purely synthetic sensitivity runs whose bounding box touches those coordinates (zero observations read). Extracting known boundary/forcing inputs from a `shut-confirmation` source is allowed only after verifying the inputs do not encode the target outcome; log the partial extraction in the ledger.

## 2. Profiles, invariants, and factorial checks

- **Named `integration` profile vs pinned `release` default:** put validated upstream physics fixes (e.g. FAO-56 evaporation) into a named `integration` / `dev` profile for new development so downstream work does not calibrate onto known-broken upstream forcing. Keep the `release` default pinned until paired coupled comparisons clear predeclared regression limits.
- **Test factors before bundling:** separate wins do not establish a bundle's combined effect. Run clean factorial comparisons (e.g. `sun × history-peat` 2×2 with identical forcing and seeds; individual trait/process switches) before promoting a combined profile to release default.
- **Hard invariant bugs vs parameter calibration:** if a rule violates a hard physical or accounting invariant (mass/energy conservation, 24-hour daily budget, unit error, silent fallback), reproduce it with a focused unit test, fix the bug immediately, and flag affected historical runs. Do not conflate fixing an invariant bug with validating downstream parameters.

## 3. Evidence, uncertainty bands, and mark corrections

- **No permanent data-source guillotines on narrow misses:** keep original pre-registered verdicts verbatim — never rescue a failed forecast retroactively — *and* do not treat a narrow miss on a noisy metric as a permanent ban on physically distinct uses of a data source.
- **Bounded build-side calibration (`fitted`) + uncertainty bands:** calibrating 1–2 physically bounded parameters on Tier-1 data is allowed when (a) kept inside physical/literature bounds, (b) tagged `fitted` in `records.yaml`, (c) carried as an explicit `low / middle / high` uncertainty band where signal is modest, and (d) validated out-of-sample on Tier 2/3.
- **Revised marks and exclusions:** if a pre-registered mark turns out to be mathematically unreachable, mismatched to the reference vital rates, or confounded by out-of-domain data, keep the original verdict untouched and record the revised metric/exclusion transparently as **exploratory sensitivity** until tested prospectively.
- **Numerical noise vs capacity saturation:** size floating-point equivalence tolerances to measured reduction/seed noise. When a run hits a capacity ceiling (e.g. patch overflow), **retain** it for diagnosis rather than destroying it, then rerun at higher capacity before trusting affected outputs.

## 4. Two-tier ceremony

- **Exploratory probes (`building`):** single commit, no binding stop-guillotines or separate pre-registration commit required; still record code commit, config, seed, and inputs.
- **Confirmation & adoption gates (Tier 2/3, default changes):** strict two-commit discipline — frozen forecast and marks committed first, results committed separately and never amended.

## 5. Never loosen

Keep these at 100% across all repos:
- Exact conservation, bit-identity, save/resume invariance, and hard runtime refusal guards (e.g. float64, missing ground fields, `<90%` coverage).
- Mandatory naive baselines (constant, rain/slope alone, spatial mean, random shift) on every check.
- Immutable append-only result logs and `looks.txt`, explicit provenance status on every non-trivial constant, and automated licence audits.
