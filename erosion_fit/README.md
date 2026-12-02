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

## Quick start

From the repo root (deps installed, `PYTHONPATH=.` or editable install):

```bash
python fit_erosion.py                 # all enabled motors (~59)
python fit_erosion.py --smoke         # only test_set pair
python fit_erosion.py --motors J570W,H220T
```

Outputs land in `erosion_fit_results/` (gitignored). Drawing downloads cache in `erosion_fit_cache/`.

## Motor catalog geometry

`motors.yaml` lists **~200 AeroTech reload designations** from thrustcurve.org (18–98 mm). Geometry is filled from AeroTech/RCS assembly drawings (Wayback mirrors of the customersite library) via:

```bash
python -m erosion_fit.build_geometry
```

That parser extracts grain OD/length/core and drilled throat diameters from the BOM text, infers grain count from liner length, snaps missing cores from thrustcurve.org propellant mass + built-in density, then fully defines the nozzle from the RCS **Single-Throat Nozzles** detail drawings (cached under `erosion_fit_cache/nozzles/`):

- exit diameter, divergent/convergent half-angles, molded blank throat `D0` and land `L0`
- drilled cylindrical throat length via
  `L = max(0, L0 − (D−D0)/2 · (1/tan α_div + 1/tan α_conv))`

Motors become `enabled: true` only when grains + throat + exit + throat length are complete and not flagged `likely_medusa`.

Remaining `enabled: false` entries are usually missing a public assembly PDF, list an undrilled nozzle (no throat on the sheet), or use a Medusa multi-throat blank (`01750-*`).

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
