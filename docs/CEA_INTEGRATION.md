# NASA CEA integration

openMotor can fill a propellant's chamber thermochemistry from [NASA CEA](https://www1.grc.nasa.gov/research-and-engineering/ceaweb/) through the official `cea` 3.x Python package (`pip install cea`). Burn rate is still the empirical law \(r = a P^n\). CEA does not replace it.

If `cea` is not installed, openMotor starts and simulates exactly as before. Clicking **Use NASA CEA** shows a short message and stays on the original editor. The package requires Python 3.11 or newer (`cea>=3.3,<4` in `requirements.txt`, installed only on those interpreters).

## What is switched on

Two independent switches have to be on before a simulation uses CEA:

1. **Use NASA CEA** on the propellant (the formulation editor). Saved on the propellant as `cea.useCea`.
2. **Enable NASA CEA** on the motor configuration, and in Preferences, because a new motor copies the preference. Default is on. Uncheck it to force every propellant in that run back onto its manual tabs.

With either switch off, `getCombustionProperties`, `getCStar`, `getPressureFromKn`, and the erosion models follow the original manual code. Legacy `.ric` files and propellant libraries have no `cea` block, so they never enter the CEA path.

## Literature

- Gordon, S. and McBride, B. J., *Computer Program for Calculation of Complex Chemical Equilibrium Compositions and Applications*, NASA RP-1311, Part I (1994) and Part II (1996). The rocket problem solved here is the infinite-area combustor (`iac=True`) with an assigned reactant enthalpy.
- Sutton, G. P. and Biblarz, O., *Rocket Propulsion Elements*. The AP/HTPB/Al 70/14/16 check (about 3398 K and 1590 m/s at 1000 psi) is the usual textbook chamber point for that formulation.
- Bartz, D. R., "A Simple Equation for Rapid Estimation of Rocket Nozzle Convective Heat Transfer Coefficients," *Jet Propulsion*, Vol. 27, No. 1, 1957.
- Geisler, R. L., AIAA 2002-3748, and the water-mole-fraction / \(P^{0.8}\) graphite trend summarized by Evans. openMotor's `geisler` model is \(\dot r \propto X_{\mathrm{H_2O}} P^{0.8}\).
- Evans, B., *Nozzle Erosion Characterization and Minimization for High-Pressure Rocket Motor Applications*, Penn State PhD, 2010 (conference forms of the same correlations appeared in 2009). Non-metallized recession is thesis Eq. 4-22, \(\rho_c \dot r / G = 3.98\, \mathrm{Re}_n^{-0.269} (Y_{\mathrm{OH}} + 0.074\, Y_{\mathrm{H_2O}})\).

## Recipe

A formulation is a list of ingredients and weight percents. Percents are rescaled so they sum to 100 before CEA sees them. The built-in list covers the usual solid-rocket reactants:

| Key | What CEA actually uses |
| --- | --- |
| AP | `NH4CLO4(I)` |
| AP (200 µm), AP (90 µm) | The same `NH4CLO4(I)` card and 1.95 g/cm³ density as AP. Particle size is a formulation tag. Weights that share a NASA library name are added together before the solve, so a bimodal blend is one `NH4CLO4(I)` reactant. |
| HTPB | Custom cured HTPB/IPDI card, C7.075 H10.65 O0.223 N0.063, ΔHf = 2265 cal/mol at 298.15 K, density 0.92 g/cm³. This is the card that hits the textbook 70/14/16 point. |
| PBAN | Surrogate repeat unit only. Not an assay. |
| Erapol CC5/65 | Era Polymers PTMEG polyether-TDI elastomer, 100:100 A:B. Normalized 100 g/mol card C5.459 H10.104 O1.385 N0.149, ΔHf° = −293.0 kJ/mol (−2930 kJ/kg), density 1.10 g/cm³. |
| DOA | Dioctyl adipate, C22H42O4, MW 370.57 g/mol, ΔHf° = −1357 kJ/mol, density 0.927 g/cm³. |
| Castor oil | Triricinolein, C57H104O9, MW 933.45 g/mol, ΔHf° = −2569.0 kJ/mol, density 0.961 g/cm³. |
| MDI | 4,4'-Methylene diphenyl diisocyanate, C15H10N2O2, MW 250.25 g/mol, ΔHf° = −101 kJ/mol, density 1.23 g/cm³. |
| IPDI | Isophorone diisocyanate, C12H18N2O2, MW 222.28 g/mol, ΔHf° = −365 kJ/mol, density 1.062 g/cm³. |
| AL, MG, FE2O3, TI | `AL(cr)`, `Mg(cr)`, `Fe2O3(cr)`, `Ti(a)` |
| CuCr2O4 | Copper chromite catalyst, CU1 CR2 O4, MW 231.54 g/mol, ΔHf° = −1285 kJ/mol, density 5.40 g/cm³. CEA symbols are `CU` and `CR`. |
| SRN, BAN | Custom `Sr(NO3)2` and `Ba(NO3)2`. CEA symbols are `SR` and `BA`. |
| KNO3 | `KNO3(a)`. The NASA library does not contain `KNO3(I)`. |
| SUCROSE, SORBITOL | Custom crystals. Sucrose ΔfH° = −2226.1 kJ/mol gives KNSU Tc ≈ 1720 K. Sorbitol uses −1353.7 kJ/mol, which puts 65/35 KNSB near 1600 K. |
| AN, C, S | `NH4NO3(I)`, `C(gr)`, and crystalline sulfur as `S(a)` |

Named presets: AP/HTPB/Al 70/14/16, KNO3/Sucrose 65/35, KNO3/Sorbitol 65/35, and nine **AeroTech SDS surrogates** (Blue Thunder, White Lightning, Mojave Green, Redline, Propellant X, Warp 9, Super Thunder, New Blue Thunder, Dark Matter). Those nine are not proprietary formulas. They are the same public SDS-class blends used to build `uploads/erosion_params_by_family.csv`, and the editor labels them as surrogates.

A custom reactant needs a name, an elemental formula (`C=7.075 H=10.65` or `BA=1 N=2 O=6`), a heat of formation, and a density in g/cm³. Leave molecular weight at 0 to compute it from the formula. The enthalpy reference temperature on the card stays 298.15 K.

Element symbols are uppercased before the card is built. NASA CEA stores copper as `CU` and chromium as `CR` (and likewise `SR`, `BA`, `AL`, `CL`). The chemical spellings `Cu` and `Cr` are not rejected: those atoms are left out of the element balance and the solve still returns a number. `Cu=1 Cr=2 O=4` is stored as `CU`, `CR`, and `O`. A 2% `CuCr2O4` addition in an AP/HTPB mix converges, with `Cr2O3` and copper chlorides among the products.

`AP (200 µm)` and `AP (90 µm)` exist so a bimodal blend can be written down. They are not separate thermochemistry. openMotor adds every weight percent that maps to the same NASA library name, then sends one reactant. A mix of standard AP plus both grinds is still a single `NH4CLO4(I)` line.

Theoretical density is the ideal mixture density

\[
\rho_\mathrm{theo} = \left(\sum_i \frac{w_i}{\rho_i}\right)^{-1}
\]

with \(\rho_i\) in g/cm³ and the result in kg/m³. It ignores voids and cure shrinkage. The editor can copy it into the density field; it does not overwrite a measured density on its own.

### Initial temperature

`initialTemperature` (default 298.15 K) is the reactant temperature. `cea` 3.3.4 returns mixture enthalpy in J/kg (about −1.75 MJ/kg for AP/HTPB/Al 70/14/16). That value, plus \(c_p(T_0-298.15)\) in the same J/kg, is divided by `cea.R` in J/(kmol·K). \(c_p\) defaults to 1250 J/(kg·K). At 298.15 K the offset is zero. A +100 K soak raises \(T_c\) by about 35 K, which is \(c_{p,\mathrm{solid}}/c_{p,\mathrm{eq}} \times 100\,\mathrm{K}\) and not a factor-of-1000 miss. Gas molar mass from CEA is g/mol, the same unit as the propellant tab `m` and as kg/kmol beside `gasConstant`. While Enable Temperature Effects is on, the motor grain temperature replaces this \(T_0\). See `docs/EROSIVE_BURNING_AND_TEMPERATURE.md`.

## Equilibrium, gas vs condensed, and c*

Default is **shifting** equilibrium (RP-1311: composition stays in equilibrium through the throat). **Frozen** sets `n_frz = 1`, which freezes the composition at the chamber. In both cases the ballistics exponent stored as \(k\) is CEA's `gamma_s` (the equilibrium isentropic exponent, which becomes the frozen exponent when `n_frz = 1`).

Mole fractions \(X\) used for Geisler are **gas-phase** only. Condensed names matching `(L)`, `(cr)`, `(a)`, and the other NASA phase suffixes are removed and the gas mole fractions are renormalized, so `AL2O3(L)` does not dilute \(X_{\mathrm{H_2O}}\). Mass fractions \(Y\) are the **total stream**, including condensed oxide, which is what Evans' \(Y_{\mathrm{OH}} + 0.074 Y_{\mathrm{H_2O}}\) was fit to. `condensedMassFraction` is \(1 - \sum Y_\mathrm{gas}\).

The molar mass written into the manual \(m\) slot, and used for Mach number, is the **gas** molecular weight (`MW`), not the mixture value that folds in condensed oxide. Characteristic velocity is CEA's own \(c^*\), multiplied by an optional **c\* efficiency** (default 1). That is the \(c^*\) used for mass flow and for the Kn–pressure balance

\[
P = \big(K_n \, \rho \, a \, c^*(P)\big)^{1/(1-n)}
\]

which is solved by fixed-point iteration because \(c^*\) depends on pressure. The manual closed form is unchanged when CEA is off, and it is still the first guess when CEA is on.

## Pressure table

The first time a recipe is used, CEA is solved on a log-spaced grid (default 9 points from 0.5 MPa to 15 MPa). The table is cached in memory by normalized recipe, \(T_0\), equilibrium mode, and grid. Later timesteps only interpolate.

Interpolation is `numpy.interp` in \(\ln P\), clamped to the ends of the grid. At 1000 psi the 70/14/16 table reproduces the direct CEA call to well under 0.5% on \(T_c\), \(\gamma\), gas \(M\), and \(c^*\).

Chamber columns drive ballistics: \(T_c\), \(\gamma\), gas \(M\), \(c^*\), and chamber \(X_{\mathrm{H_2O}}\) (Geisler). Throat columns drive heat transfer and Evans: \(\mu\), \(\mathrm{Pr}_f\), frozen \(c_p\), \(Y_{\mathrm{H_2O}}\), \(Y_{\mathrm{OH}}\). Viscosity comes out of CEA in millipoise and is stored in Pa·s. \(c_p\) comes out in kJ/(kg·K) and is stored in J/(kg·K).

## Erosion models

With CEA on, `nozzle.calcThroatRadiusErosionRate` passes that state into `motorlib.erosion`:

| Model | CEA inputs |
| --- | --- |
| `geisler` | Chamber gas-phase \(X_{\mathrm{H_2O}}\) |
| `bartz` | Chamber \(T_c\) as the stagnation temperature, throat \(\mu\), \(\mathrm{Pr}\), \(c_p\), and CEA \(c^*\) in place of the Eucken \(\mathrm{Pr} \approx 4\gamma/(9\gamma-5)\) estimate and the power-law viscosity |
| `evansNonmetal` | Throat \(Y_{\mathrm{OH}}\) and throat **mass** fraction \(Y_{\mathrm{H_2O}}\) |
| `evansMetal` | Throat \(\mu\) inside the Reynolds number, plus geometry as before |

Two manual-mode behaviors were wrong relative to the papers and are corrected only when CEA supplies real numbers:

- Evans Eq. 4-22 is written on mass fractions. The manual nozzle field is still fed into that \(Y_{\mathrm{H_2O}}\) slot, so existing motors do not move. When CEA is on, the slot receives \(Y_{\mathrm{H_2O}}\).
- Bartz no longer has to invent \(\mu\), \(\mathrm{Pr}\), and \(c_p\) from \(\gamma\) and the ballistic temperature.

With CEA off, those functions are called with the original arguments and the original approximations.

## Editor

Open a propellant and use the buttons at the top of the editor:

- **Use NASA CEA** shows the preset list, the ingredient table (add, remove, custom reactant, Normalize), shifting vs frozen, \(T_0\), c\* efficiency, the pressure grid, and **Run CEA**. The preview reports \(T_c\), \(\gamma\), \(M\), \(c^*\), \(\rho_\mathrm{theo}\), chamber \(X_{\mathrm{H_2O}}\), \(Y_{\mathrm{H_2O}}\), \(Y_{\mathrm{OH}}\), \(X_{\mathrm{CO_2}}\), condensed mass percent, and throat \(\mu\), \(\mathrm{Pr}\), \(c_p\).
- **Revert to Original (Manual) Editor** hides that panel. The fields underneath are the original name, density, and burn-rate tabs, including \(k\), \(T\), and \(M\).
- **Write 1000 psi Tc, γ, M into manual tabs** copies one reference point into every tab so a later manual run is in the right neighborhood. It does not turn CEA off.
- **Set density from ρ_theo** writes the ideal density into the density field.

The motor **Config** page and Preferences both show **Enable NASA CEA**. Uncheck it, rerun, and the output is the manual-tab motor.

## Files

- `motorlib/cea.py` — recipes, presets, solver, cache, interpolation
- `motorlib/propellant.py` — optional `cea` block on get/set properties; CEA \(k\), \(T\), \(M\), \(c^*\) when active
- `motorlib/motor.py` — `enableNasaCea`, applied for the whole simulation
- `motorlib/erosion.py` and `motorlib/nozzle.py` — optional transport and \(Y_{\mathrm{H_2O}}\)
- `uilib/widgets/ceaPropellantEditor.py` and `uilib/widgets/propellantEditor.py` — the mode switch

## Phase 2 notes

- **Grain temperature.** Pass the grain temperature as `initialTemperature` / \(T_0\). Do not retune the formation enthalpies. The present cards have no solid \(c_p(T)\), so large departures from 298 K will fail the enthalpy call until real heat-capacity data is added.
- **Erosive burning.** CEA does not supply the erosive-burning coefficient. A later model can read port mass flux from the existing channel and scale \(a\), while still taking \(T_c\), \(\gamma\), and transport from this table.
- **c\* efficiency** is the calibration knob for delivered \(c^*\) versus the ideal CEA value. Nozzle `efficiency` remains the thrust-coefficient factor and is not the same number.
- **AeroTech presets are surrogates.** Do not treat their \(X_{\mathrm{H_2O}}\) or metal fraction as the flight formula. Titanium (Dark Matter) is not in equilibrium in a spark; CEA high-sides \(T_c\).
- **Alumina.** Two-phase \(c^*\) losses beyond what CEA already puts in `c_star` (particle lag, nozzle deposition) are not modeled. `condensedMassFraction` is available for that later.
- **Frozen aluminized flows** can trip CEA's condensed-phase temperature warning and report incomplete convergence. Chamber \(T\) and \(c^*\) are kept when they are physical; the propellant alert text surfaces a hard failure and the run falls back to the manual tabs.
