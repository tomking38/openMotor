# Erosive burning and grain temperature

Both effects default to **off**. With Erosive Burning set to Off and Enable Temperature Effects unchecked, the regression step and the Kn–pressure solution are the original openMotor expressions. Legacy `.ric` files omit the new keys and load with those defaults.

## Erosive burning

Selector on the motor Config page: **Off**, **Lenoir-Robillard**, **Mukunda-Paul**. Coefficients appear only while a model is selected. `erosiveScale` (default 1) multiplies the erosive addition. An end-burning grain, or any grain whose port area is zero, is left at \(r/r_0 = 1\).

openMotor regresses each grain with one distance. The model is evaluated at that grain's aft port: \(G\) is the aft mass flux, \(L\) is the distance from the head end to that station, and \(D_h = 4A/P\) (or the equal-area circle when the perimeter is not available, never below 0.1 mm). The ratio \(r/r_0\) is stored per grain on the `erosiveRatio` channel.

The steady pressure uses the same rate. At fixed geometry, \(\dot m = \rho A_b r\) and \(P = \rho K_n c^* r\), iterated with \(r_0 = a P^n\) (and the temperature factor, when that switch is on). With the model off, this iteration is not entered.

### Lenoir–Robillard (1957)

J. M. Lenoir and G. Robillard, *Sixth Symposium (International) on Combustion*, 1957, pp. 663–667. Also Sutton and Biblarz, *Rocket Propulsion Elements*, 9th ed., Ch. 12.

\[
r = r_0 + r_e, \qquad
r_e = \alpha\, G^{0.8}\, L^{-0.2}\, \exp\!\left(-\beta\, \frac{\rho_p r}{G}\right)
\]

\(G \le 0\), \(L \le 0\), or \(\alpha \le 0\) returns \(r = r_0\). The implicit equation is solved by Newton iteration, damped by the analytic derivative, and clamped so \(r \ge r_0\).

When `erosiveAlpha` is 0, \(\alpha\) comes from the boundary-layer expression

\[
\alpha = \frac{0.0288\, c_p\, \mu^{0.2}\, \mathrm{Pr}^{-2/3}}{\rho_p c_s}
         \frac{T_f - T_s}{T_s - T_i}
\]

with defaults \(\beta = 53\), \(c_s = 1250\,\mathrm{J/(kg\cdot K)}\), \(T_s = 900\,\mathrm{K}\), and \(T_i = 298.15\,\mathrm{K}\) (or the motor grain temperature while temperature effects are on). \(T_f\), \(c_p\), \(\mu\), and \(\mathrm{Pr}\) come from the CEA chamber state when CEA is on, and from the same manual gas estimates the throat-erosion models use when CEA is off. A positive `erosiveAlpha` replaces that calculation.

### Mukunda–Paul (1997)

H. S. Mukunda and P. J. Paul, *Combustion and Flame* 109 (1997), pp. 224–236.

\[
\mathrm{Re}_0 = \frac{\rho_p r_0 D_h}{\mu}, \qquad
g = \frac{G}{\rho_p r_0}\left(\frac{\mathrm{Re}_0}{1000}\right)^{-0.125}
\]

\[
\frac{r}{r_0} =
\begin{cases}
1 & g \le 35 \\
1 + k_1 \left(g^{0.8} - 35^{0.8}\right) & g > 35
\end{cases}
\]

with \(k_1 = 0.023\). `erosiveScale` multiplies the term in parentheses. Below the threshold the ratio is exactly 1, including at \(g = 35\).

## Temperature effects

Enable Temperature Effects is unchecked by default. Initial Grain Temperature defaults to 298.15 K and accepts K, °C, and °F through the unit preferences. The propellant carries

\[
r(P, T_0) = r(P, T_\mathrm{ref})\, \exp\!\big(\sigma_p (T_0 - T_\mathrm{ref})\big)
\]

with \(\sigma_p = 0.002\,\mathrm{K}^{-1}\) (0.20 %/K) and \(T_\mathrm{ref} = 298.15\,\mathrm{K}\) when an older propellant file does not say otherwise. The editor shows \(\pi_K = \sigma_p / (1-n)\), which is the constant-\(K_n\) pressure sensitivity (Sutton and Biblarz, Ch. 12; NASA SP-8039; Fry, 2004). The expression is left blank for \(n \ge 0.999\).

While the switch is off, the burn-rate multiplier is not applied, so \(T_0\) does not move the simulation. At \(T_0 = T_\mathrm{ref}\) the factor is exactly 1.

Preferences convert absolute temperatures with an offset (`°C = K − 273.15`, `°F = 1.8 K − 459.67`). The value saved in the motor file stays in kelvin. \(\sigma_p\) is a slope, not a temperature: `%/K` and `%/°C` are the same increment (factor 100), and `%/°F` uses \(100 \times 5/9\) because one degree Fahrenheit is \(5/9\) kelvin. Switching those display units and saving writes the original `1/K` number back.

With CEA on, the same \(T_0\) replaces the recipe initial temperature for that run. The reactant enthalpy is always evaluated at 298.15 K, where the cards are defined, and the solid sensible heat is added in CEA's \(h/R\) units:

\[
h_c = \frac{h(298.15) + c_{p,\mathrm{solid}}(T_0 - 298.15)}{R}
\]

\(c_{p,\mathrm{solid}}\) defaults to 1250 J/(kg·K), mass-weighted from the ingredients, or `solidHeatCapacity` on the recipe. At 298.15 K the offset is zero and the textbook AP/HTPB/Al point is unchanged. This is what lets a soak from −40 °C (233.15 K) to +60 °C (333.15 K) move \(T_c\) and \(c^*\) without asking CEA for solid heat-capacity polynomials the custom binders do not have.

## Limits

- One regression distance per grain. The aft-port state stands in for the whole grain.
- Lenoir–Robillard \(\alpha\) is an engineering heat-transfer estimate. Calibrate with `erosiveScale` or a measured \(\alpha\).
- Mukunda–Paul is a universal fit, not a motor-specific blowing law. Below \(g = 35\) it intentionally adds nothing.
- \(\sigma_p\) is constant. It does not capture a change of exponent with temperature.
- The solid \(c_p\) is a single number, not \(c_p(T)\). It shifts the flame temperature in the right direction; it is not a substitute for measured binder heat capacity.
- Hump, when selected, still scales \(K_n\) the way it did before. Erosive \(r_0\) in the time step includes that hump multiplier. With hump left on None the two paths match.

## Where it lives

- `motorlib/erosiveBurning.py` — both correlations and the aft-port geometry
- `motorlib/temperatureEffects.py` — \(\sigma_p\), \(\pi_K\), and the on/off scope
- `motorlib/cea.py` — solid sensible-heat offset
- Motor Config and the propellant editor expose the switches. The propellant fields are `sigmaP` and `burnRateReferenceTemp`.
