# Throat erosion fitting (`fit_erosion.py`)

Headless batch tool (does **not** go through `main.py`) that:

1. Loads AeroTech motor geometry from `motors.yaml` (optionally enriched from RCS assembly / nozzle PDFs)
2. Downloads measured thrust curves from [thrustcurve.org](https://www.thrustcurve.org/info/api.html)
3. Maps propellant letter / `propInfo` → openMotor built-in RCS propellants
4. Forces **hump model off** and **igniter transient off**
5. Fits `nozzle.erosionCoeff` only (weighted thrust RMSE + impulse / burn-time / peak errors)
6. Writes per-motor overlays + a cross-motor summary CSV/JSON/plot

Hump / igniter features in `motorlib/` stay intact for the GUI.

## Quick start

From the repo root (deps installed, `PYTHONPATH=.` or editable install):

```bash
python fit_erosion.py --smoke
python fit_erosion.py --motors L1520T,K1103X
python fit_erosion.py --all-enabled
```

Outputs land in `erosion_fit_results/` (gitignored). Drawing downloads cache in `erosion_fit_cache/`.

## Expanding the motor list

`motors.yaml` lists **~200 AeroTech reload designations** from thrustcurve.org (18–98 mm). Only motors with complete grain/nozzle geometry are `enabled: true` (currently the smoke-test pair). Everything else is stubbed with empty `grains` / `nozzle` fields.

To enable more:

- Fill `grains.count`, `od_in`, `length_in`, `core_in` and `nozzle.throat_in`, `exit_in` (inches)
- Or set `assembly_pdf` / `nozzle_pdf` (RCS CDN filename) and let the PDF enricher fill what it can
- Set `enabled: true`
- Prefer RCS assembly drawing filenames under the store CDN (`…/myimages/<file>.pdf`); Wayback is used if the CDN is unreachable
- Keep `likely_medusa: true` motors disabled until a single-throat drawing is confirmed

## Notes

- Default IB timestep for fitting is **1 ms** (`--timestep`) for speed; GUI default is 0.1 ms
- `erosionCoeff` units are openMotor’s `m/(s·Pa)`
- Objective weights: `--weights rmse=1,impulse=0.5,burn_time=0.5,peak=0.25`
