# Throat erosion fitting (`fit_erosion.py`)

Headless batch tool (does **not** go through `main.py`) that:

1. Loads AeroTech motor geometry from `motors.yaml` (optionally enriched from RCS assembly / nozzle PDFs)
2. Downloads measured thrust curves from [thrustcurve.org](https://www.thrustcurve.org/info/api.html)
3. Maps propellant letter / `propInfo` → openMotor built-in RCS propellants
4. Forces **hump model off** and **igniter transient off**
5. Fits `nozzle.erosionCoeff` only (weighted thrust RMSE + impulse / burn-time / peak errors)
6. Writes per-motor overlays + a cross-motor summary CSV/JSON/plot

Hump / igniter features in `motorlib/` stay intact for the GUI.

## Global (shared-parameter) fit (`fit_erosion_global.py`)

Use this when you want **one** erosion parameter for every motor (same phenolic
nozzle material), instead of a separate optimum per designation:

```bash
python fit_erosion_global.py --smoke
python fit_erosion_global.py --models constantScale,bartz,evansNonmetal
python fit_erosion_global.py --motors L1520T,J570W,H220T
```

- `constantScale` → optimises a global `erosionCoeff` [m/(s·Pa)]
- `geisler` / `bartz` / `evansNonmetal` / `evansMetal` → optimises a global `erosionScale`
- Also refits **by nozzle family** (RCS PN prefix, e.g. `01770`) and **by
  motor diameter**, written to `by_nozzle_family.csv` / `by_diameter_mm.csv`
- Per-motor RMSE sheet with extra axes (throat, pressure, burn time, diameter,
  expansion ratio, Δthroat) → `summary.png`
- Cross-model table → `models_comparison.csv`

Outputs default to `erosion_fit_global_results/`. Reuses `erosion_fit.simulate`,
catalog, thrustcurve, and metrics helpers; does **not** change per-motor
`fit_erosion.py` behaviour.

## CEA by propellant family (`fit_erosion_cea_by_family.py`)

Fits the same free parameters by `prop_info` family, with NASA CEA chemistry
from the AeroTech surrogate presets in `motorlib/cea.py`. `S` is `erosion_scale`
for the empirical models. `ke` is the `constantScale` `erosion_coeff`. The
script prints the spread of those fitted values (N, median, mean, std, IQR,
CV, GSD, min, max, max/min, and the same CV / GSD / max/min with bound-pinned
fits removed) across families and across motors. The search is `log10` of the
parameter, with an explicit check at 0 so a motor can still pick no erosion.

```bash
python3 erosion_fit/fit_erosion_cea_by_family.py
python3 erosion_fit/fit_erosion_cea_by_family.py --models all
python3 erosion_fit/fit_erosion_cea_by_family.py --no-cea
python3 erosion_fit/fit_erosion_cea_by_family.py --compare-baseline
python3 erosion_fit/fit_erosion_cea_by_family.py --families "Blue Thunder" --limit 2
python3 erosion_fit/fit_erosion_cea_by_family.py --family-only
python3 erosion_fit/fit_erosion_cea_by_family.py --ke-from ke_constantScale_cea_log.txt
python3 erosion_fit/fit_erosion_cea_by_family.py --ke-from erosion_fit/results/cea_by_family
python3 erosion_fit/fit_erosion_cea_by_family.py --no-resume
python3 erosion_fit/fit_erosion_cea_by_family.py --replot-only --skip-thrust-curves
python3 erosion_fit/fit_erosion_cea_by_family.py --replot-only
```

The default is every enabled motor: one fit per motor and one shared fit per
propellant family (37 + 9 = 46 fits for each model, including `ke`).
`--family-only` drops the per-motor fits. `--jobs` defaults to the CPU count.
`--timestep` (0.001 s) and `--maxiter` (25) match `fit_erosion_global.py`.

Default bounds are positive and model-specific: `ke` `[1e-12, 5e-8]`,
`bartz` `[1e-3, 100]`, `evansNonmetal` / `geisler` / `evansMetal` `[1e-2, 1000]`.
`--bounds` and `--ke-bounds` still override them. `--search linear` restores
the old absolute bracket. Fits that land on a bound, or within 10% / 0.05
decades of one, are flagged in the console, the CSVs, and `summary.md`.

Each finished fit is appended to `checkpoints.jsonl` in the output directory.
The checkpoint key includes the search scale (`log10` or `linear`) and the
bounds, so a rerun does not reuse a stale linear `(0, 50)` result. A rerun
skips a fit whose chemistry, model, scope, name, search, bounds, timestep,
maxiter, weights, CEA preset, and motor list are unchanged. `--no-resume`
ignores that file.

`--ke-from` reuses `constantScale` `ke` and still compares it with `S`. It
accepts a saved console log (`done cea constantScale ke motor H220T
erosion_coeff=...`, including `ke_constantScale_cea_log.txt`), this script's
`per_motor.csv` / `per_family.csv`, `checkpoints.jsonl`, `fit_erosion.py`
`summary.csv`, and `fit_erosion_global.py` `per_motor.csv`. Imports from
legacy or unknown chemistry print a warning. A Redline `ke` pinned at the
upper bound, or any fit with RMSE 0, is discarded and re-fitted: those came
from equilibrium γ_s dropping below 1.

CSV, `summary.md`, and `figures/` land in `erosion_fit/results/cea_by_family/`.
The three summary figures are `fig1_fitted_params_by_family.png`,
`fig2_spread_and_rmse.png`, and `fig3_s_vs_ke_and_families.png`. Per-motor
thrust overlays are `figures/thrust_curves/<motor>.png` and per-family contact
sheets are `figures/thrust_curves_by_family/<family>.png`. `--replot-only`
redraws all of them from the CSVs; `--skip-thrust-curves` redraws only the
three summary figures and does not simulate. Families without a dedicated CEA
preset are warned and stay on the legacy thermochemistry unless a fallback is
documented in `erosion_fit/cea_families.py`. Thrust curves are cached under
`erosion_fit_cache/thrustcurve/` so a rerun does not download them again.

### Coefficient trends vs geometry (`coefficient_trends.py`)

Joins the per-motor `ke` and `S` fits in `per_motor.csv` to `motors.yaml` and
plots how they move with throat diameter, case diameter, drill-out ratio,
throat land / Dt, expansion ratio, Kn, port / throat area, mean throat mass
flux, mean Pc (from mass flow and legacy c*), burn time, propellant mass and
flame temperature. It also converts `ke` into the implied throat growth over
the burn, `2·ke·Pc·t_b / Dt`. No simulation is run.

```bash
python erosion_fit/coefficient_trends.py
python erosion_fit/coefficient_trends.py --results erosion_fit/results/cea_by_family --out some/dir
```

Writes to `<results>/trends/`: `motor_features.csv`, Spearman correlations
(pooled and within family), log-log regressions on Dt (alone, with family
offsets, and with Pc and burn time), `trends.md`, and figures `fig_t1`–`fig_t4`.
Zero and bound-pinned fits are drawn but left out of the statistics.

## Quick start

From the repo root (deps installed, `PYTHONPATH=.` or editable install):

```bash
python fit_erosion.py                 # all enabled motors (37)
python fit_erosion.py --smoke         # only test_set pair
python fit_erosion.py --motors J570W,H220T
```

Outputs land in `erosion_fit_results/` (gitignored). Drawing downloads cache in `erosion_fit_cache/`.

## Motor catalog geometry

`motors.yaml` lists **144 AeroTech reload designations** (37 enabled). Medusa / multi-throat nozzles and below-G motors are omitted, and reloads whose erosion-fit thrust overlay was poor stay `enabled: false`. Geometry is filled from AeroTech/RCS assembly drawings and the 21 RCS **Single-Throat Nozzles** detail drawings:

```bash
python -m erosion_fit.build_geometry
```

That parser extracts grain OD/length/core and drilled throat diameters from the BOM text, infers grain count from liner length, snaps missing cores from thrustcurve.org propellant mass + built-in density, then fully defines the nozzle from the verified drawing table in `nozzles.py`:

- exit diameter, divergent/convergent half-angles, molded blank throat `D0`, land `L0`, and inlet fillet radius `R` when the drawing has one
- drilled cylindrical throat length. Opening the throat cuts the cone (and the inlet fillet) back, so the land **lengthens**:

  `Δr = (D − D0) / 2`, and `L = L0` when `D ≤ D0`

  `ΔL_div = Δr / tan(α_div)`

  with inlet radius `R`: `Δr_tan = R (1 − cos α_conv)`; if `Δr ≤ Δr_tan` then `ΔL_conv = sqrt(R² − (R − Δr)²)`, otherwise `ΔL_conv = R sin(α_conv) + (Δr − Δr_tan) / tan(α_conv)`

  sharp inlet (no `R`): `ΔL_conv = Δr / tan(α_conv)`

  `L = L0 + ΔL_div + ΔL_conv`

Drawings that do not dimension the land (`01000`, `01050`, `01800`, `ISP12-500`, `ISP28-601901`) leave `throat_length_in` unset.

Motors are `enabled: true` only when grains + throat + exit + throat length are complete enough to simulate.

To enable more by hand: fill `grains.*` and `nozzle.throat_in` / `exit_in` / `throat_length_in` (inches), or add an `assembly_pdf_url` / nozzle PDF and re-run `build_geometry`.

## Notes

- Default IB timestep for fitting is **1 ms** (`--timestep`) for speed; GUI default is 0.1 ms
- `erosionCoeff` units are openMotor’s `m/(s·Pa)`
- Objective weights: `--weights rmse=1,impulse=0.5,burn_time=0.5,peak=0.25`

## Filter summary plots without re-fitting

After a batch run, drop A–F motors (or any list) and rebuild `summary.png` from the saved CSV/JSON:

```bash
python replot_summary.py --min-class G
```

That overwrites `summary.csv` / `summary.json` / `summary.png` and keeps a one-time `*.all_bak` backup. To write siblings instead:

```bash
python replot_summary.py --min-class G --suffix Gplus
```
