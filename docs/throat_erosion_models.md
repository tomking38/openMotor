# Throat erosion models

openMotor can grow (or shrink) the nozzle throat during a burn. The **radial**
recession rate \(\dot r\) updates diameter as \(\Delta D = 2\dot r\,\Delta t\).

## Selecting a model

In the nozzle editor, set **Throat Erosion Model**:

| Model | What it is | Main knobs |
| --- | --- | --- |
| `constantScale` | Legacy openMotor fudge: \(\dot r = k_e P_c\) | `erosionCoeff` |
| `geisler` | Semi-empirical Geisler-style \(\dot r \propto X_{\mathrm{H_2O}} P^{0.8}\) | `erosionScale`, `erosionOxidizerFraction` |
| `bartz` | Bartz \(h_g\) + diffusion-limited mass transfer; uses throat \(D_t\), \(r_c\), \(C^*\), \(\gamma\), \(T\) | `erosionScale`, oxidizer fraction, nozzle density, \(r_c\) |
| `evansNonmetal` | Evans (2010) Eq. 4-22 non-metallized SRM correlation | oxidizer + OH fractions, scale |
| `evansMetal` | Evans (2010) Eq. 4-24 metallized SRM correlation | scale, throat wall \(r_c\) |

`erosionScale` (default 1) multiplies the empirical models so phenolic hobby
nozzles can be calibrated against graphite / C–C literature baselines.

Evans forms follow the thesis convention: left-hand side uses \(\rho_c\dot r\) with
\(\dot r\) in **mm/s**, \(G=P_c/C^*\), and throat Reynolds number normalized by
\(10^5\). Non-metallized oxidizer grouping is \(Y_{\mathrm{OH}}+0.074\,Y_{\mathrm{H_2O}}\).

## Geometry inputs

Bartz / Evans models use:

- Instantaneous throat diameter (initial + `dThroat`)
- Throat wall radius of curvature (`erosionThroatRadiusOfCurvature`; `0` → auto \(1.5\,r_t\))
- Nozzle material density (default 1900 kg/m³, G-90 graphite)
- Propellant \(C^*\), \(\gamma\), \(T_c\), molar mass from the loaded propellant tab
- With **Use NASA CEA** on (and the motor **Enable NASA CEA** box checked), those
  values plus \(X_{\mathrm{H_2O}}\), \(Y_{\mathrm{H_2O}}\), \(Y_{\mathrm{OH}}\), \(\mu\), \(\mathrm{Pr}\),
  and \(c_p\) come from the CEA pressure table instead. See `docs/CEA_INTEGRATION.md`.
  Evans non-metal then uses the CEA mass fraction \(Y_{\mathrm{H_2O}}\). Manual mode
  still passes `erosionOxidizerFraction` into that slot, exactly as before.

## Literature

- Bartz, D.R., Jet Propulsion, 1957 — nozzle convective \(h_g\).
- Geisler / Klager — oxidizer mole-fraction and \(P^{0.8}\) graphite recession trends
  (summarized in Evans 2010, Ch. 2).
- Evans, B., *Nozzle Erosion Characterization…*, Penn State PhD, 2010 —
  non-metallized Eq. 4-22, metallized Eq. 4-24.

These are engineering correlations, not full thermochemical ablation CFD. Treat
`erosionScale` (and oxidizer fractions) as calibration parameters against
static-fire / thrustcurve data.

The **Nozzle Erosion/Slag Coefficient** tool fits `erosionCoeff` for
`constantScale`, or `erosionScale` when an empirical model is selected.
