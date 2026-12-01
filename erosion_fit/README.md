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

Edit `motors.yaml`:

- Set `enabled: true` once grain count / OD / length / core and nozzle throat / exit are known
- Prefer RCS assembly drawing filenames under the store CDN (`…/myimages/<file>.pdf`); Wayback is used if the CDN is unreachable
- Keep Medusa / multi-throat motors disabled for this single-throat BATES v1

## Notes

- Default IB timestep for fitting is **1 ms** (`--timestep`) for speed; GUI default is 0.1 ms
- `erosionCoeff` units are openMotor’s `m/(s·Pa)`
- Objective weights: `--weights rmse=1,impulse=0.5,burn_time=0.5,peak=0.25`
