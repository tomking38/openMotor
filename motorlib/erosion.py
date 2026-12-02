"""Throat erosion rate models for SRM nozzles.

openMotor historically used a single linear fudge factor:

    radial recession ṙ = erosionCoeff · P_c          [m/s]
    ΔD_throat = 2 · ṙ · Δt

That remains available as ``constantScale``. Additional options replace the
pressure-linear law with literature / semi-empirical forms that depend on
chamber pressure, throat geometry, and (where needed) gas / oxidizer
properties already available from the propellant tab.

References
----------
* Bartz, D.R., "A Simple Equation for Rapid Estimation of Rocket Nozzle
  Convective Heat Transfer Coefficients," Jet Propulsion, 1957.
* Geisler, R.L. — water-mole-fraction / P^0.8 graphite recession trend
  (as summarized in Evans, Penn State PhD, 2010, Ch. 2).
* Klager, K. — oxidizer mole-fraction / P^0.8 total-recession correlation
  (Evans Eq. 2-9).
* Evans, B., "Nozzle Erosion Characterization and Minimization for
  High-Pressure Rocket Motor Applications," Penn State PhD, 2010.
  Non-metallized (Eq. 4-22) and metallized (Eq. 4-24) forms.

All models return **radial** recession rate in m/s (diameter rate is 2×).
``erosionScale`` (default 1) multiplies empirical models so phenolic hobby
nozzles can be calibrated against graphite/C-C literature baselines.
"""

from __future__ import annotations

import math
from typing import Optional

from .constants import gasConstant

# Model identifiers (must match Nozzle EnumProperty values)
MODEL_CONSTANT = "constantScale"
MODEL_GEISLER = "geisler"
MODEL_BARTZ = "bartz"
MODEL_EVANS_NONMETAL = "evansNonmetal"
MODEL_EVANS_METAL = "evansMetal"

EROSION_MODELS = (
    MODEL_CONSTANT,
    MODEL_GEISLER,
    MODEL_BARTZ,
    MODEL_EVANS_NONMETAL,
    MODEL_EVANS_METAL,
)

# Typical AP composite product mole / mass fractions when the user has not
# entered chemistry (non-metallized vs lightly metallized hobby APCP).
_DEFAULT_XH2O_NONMETAL = 0.40
_DEFAULT_YOH_NONMETAL = 0.02
_DEFAULT_RHO_NOZZLE = 1900.0  # kg/m^3 — G-90 graphite density used by Evans
_PREF_GEISLER = 6.895e6  # 1000 psi reference pressure [Pa]
# Evans correlations normalize throat Re by this reference (thesis Eq. 4-7 ff.)
_RE_REF_EVANS = 1.0e5
# Evans LHS uses ṙ in mm/s with SI ρ and G (thesis §4.9); convert to m/s after.
_MM_TO_M = 1.0e-3


def _gas_cp_r(gamma: float, molar_mass: float) -> tuple[float, float]:
    """Return (Cp [J/(kg·K)], specific gas constant R [J/(kg·K)]).

    ``molar_mass`` matches openMotor propellant tabs: g/mol ≡ kg/kmol, with
    ``gasConstant`` in J/(kmol·K).
    """
    r_spec = gasConstant / max(molar_mass, 1e-6)
    cp = gamma * r_spec / max(gamma - 1.0, 1e-6)
    return cp, r_spec


def _gas_viscosity(temp_k: float, molar_mass: float) -> float:
    """Rough chamber-gas viscosity [Pa·s] (power-law from air-like reference)."""
    # μ_ref ≈ 1.8e-5 at 300 K for air; scale weakly with molar mass
    t = max(temp_k, 300.0)
    mu = 1.8e-5 * (t / 300.0) ** 0.65 * math.sqrt(28.97 / max(molar_mass, 1.0))
    return max(mu, 1e-6)


def _throat_radius_of_curvature(throat_d: float, r_c_prop: float, ratio_fallback: float = 1.5) -> float:
    """Return throat wall radius of curvature [m]."""
    r_th = max(throat_d, 1e-6) / 2.0
    if r_c_prop and r_c_prop > 0:
        return r_c_prop
    return ratio_fallback * r_th


def _pr_number(gamma: float) -> float:
    """Gas Prandtl number from Eucken-like estimate."""
    # Pr ≈ 4γ / (9γ − 5)
    return max(0.5, min(1.0, 4.0 * gamma / (9.0 * gamma - 5.0)))


def bartz_heat_transfer_coeff(
    pressure: float,
    throat_d: float,
    cstar: float,
    gamma: float,
    temp_k: float,
    molar_mass_g: float,
    r_c: float,
    sigma: float = 1.0,
    mu: Optional[float] = None,
    pr: Optional[float] = None,
    cp: Optional[float] = None,
) -> float:
    """Bartz convective heat-transfer coefficient h_g at the throat [W/(m²·K)].

    Simplified throat form of Bartz (1957):

        h = 0.026 / D_t^{0.2} · (μ^{0.2} Cp / Pr^{0.6})
            · (P_c / C*)^{0.8} · (D_t / r_c)^{0.1} · σ

    with A_t/A = 1 at the geometric throat.
    """
    if pressure <= 0 or throat_d <= 0 or cstar <= 0:
        return 0.0
    # Defaults reproduce the historical approximation. CEA passes measured mu, Pr, and cp.
    if cp is None:
        cp, _ = _gas_cp_r(gamma, molar_mass_g)
    else:
        cp = float(cp)
    if mu is None:
        mu = _gas_viscosity(temp_k, molar_mass_g)
    else:
        mu = float(mu)
    if pr is None:
        pr = _pr_number(gamma)
    else:
        pr = float(pr)
    dt = max(throat_d, 1e-6)
    rc = max(r_c, 1e-6)
    h = (
        0.026
        / (dt ** 0.2)
        * (mu ** 0.2)
        * cp
        / (pr ** 0.6)
        * (pressure / cstar) ** 0.8
        * (dt / rc) ** 0.1
        * sigma
    )
    return max(h, 0.0)


def calc_radial_erosion_rate(
    model: str,
    pressure: float,
    *,
    throat_d: float,
    erosion_coeff: float = 0.0,
    erosion_scale: float = 1.0,
    oxidizer_fraction: float = _DEFAULT_XH2O_NONMETAL,
    oh_fraction: float = _DEFAULT_YOH_NONMETAL,
    nozzle_density: float = _DEFAULT_RHO_NOZZLE,
    throat_radius_of_curvature: float = 0.0,
    gamma: float = 1.25,
    temp_k: float = 2800.0,
    molar_mass_g: float = 25.0,
    cstar: float = 1500.0,
    mu: Optional[float] = None,
    pr: Optional[float] = None,
    cp: Optional[float] = None,
    water_mass_fraction: Optional[float] = None,
) -> float:
    """Return radial throat recession rate [m/s] for the selected model."""
    if pressure <= 0 or throat_d <= 0:
        return 0.0

    scale = max(float(erosion_scale), 0.0)
    model = model or MODEL_CONSTANT

    if model == MODEL_CONSTANT:
        # Legacy openMotor law: ṙ = k · P
        return max(0.0, float(erosion_coeff) * pressure)

    # X_H2O / Y_ox (user) and Y_OH — Evans weights OH as the reference oxidizer
    x_h2o = max(0.0, min(1.0, float(oxidizer_fraction)))
    y_oh = max(0.0, min(1.0, float(oh_fraction)))
    rho_c = max(float(nozzle_density), 1.0)
    r_c = _throat_radius_of_curvature(throat_d, throat_radius_of_curvature)
    cp_calc, _r_spec = _gas_cp_r(gamma, molar_mass_g)
    mu_calc = _gas_viscosity(temp_k, molar_mass_g)
    # None keeps the original approximation, bit for bit. CEA supplies the real values.
    mu_given = mu is not None
    pr_given = pr is not None
    cp_given = cp is not None
    cp_use = cp_calc if not cp_given else float(cp)
    mu_use = mu_calc if not mu_given else float(mu)
    # Throat mass flux for choked ideal nozzle: G = P / C*
    g_flux = pressure / max(cstar, 1.0)
    re_th = g_flux * throat_d / max(mu_use, 1e-12)
    re_norm = max(re_th / _RE_REF_EVANS, 1e-6)

    if model == MODEL_GEISLER:
        # Geisler-style: ṙ ∝ X_H2O · (P/P_ref)^0.8
        # Baseline: ~0.15 mm/s at 1000 psi, X_H2O=0.40 → scale=1
        r_ref = 0.15e-3  # m/s
        rate = r_ref * (x_h2o / _DEFAULT_XH2O_NONMETAL) * (pressure / _PREF_GEISLER) ** 0.8
        return max(0.0, scale * rate)

    if model == MODEL_BARTZ:
        # Diffusion-limited recession from Bartz h_g (Evans Ch.2 summary of
        # mass-transfer / Reynolds-analogy treatments):
        #   ṁ'' ≈ (h_g / Cp) · B ,   ṙ = ṁ'' / ρ_noz
        # with transfer number B ≈ oxidizer mass fraction (order-of-magnitude).
        if not (mu_given or pr_given or cp_given):
            h_g = bartz_heat_transfer_coeff(
                pressure, throat_d, cstar, gamma, temp_k, molar_mass_g, r_c
            )
        else:
            h_g = bartz_heat_transfer_coeff(
                pressure, throat_d, cstar, gamma, temp_k, molar_mass_g, r_c,
                mu=mu_use, pr=None if not pr_given else float(pr), cp=cp_use,
            )
        b_transfer = x_h2o  # user-facing "effective oxidizer fraction"
        m_dot = (h_g / max(cp_use, 1.0)) * b_transfer
        return max(0.0, scale * m_dot / rho_c)

    if model == MODEL_EVANS_NONMETAL:
        # Evans (2010) Eq. 4-22 (non-metallized + RMS, no swirl for ISPM-like):
        #   (ρ_c · ṙ_mm/s) / G = 3.98 · Re_n^{-0.269} · (Y_OH + 0.074 Y_H2O)
        # Re_n = Re_D / 1e5. LHS uses mm/s by thesis convention (§4.9).
        # Manual mode keeps feeding oxidizer_fraction (historically X_H2O) into the
        # Y_H2O slot. CEA passes the real mass fraction and that is what Evans wrote.
        y_water = x_h2o if water_mass_fraction is None else max(0.0, min(1.0, float(water_mass_fraction)))
        y_eff = y_oh + 0.074 * y_water
        group = 3.98 * (re_norm ** -0.269) * y_eff
        rate_mm = group * g_flux / rho_c
        return max(0.0, scale * rate_mm * _MM_TO_M)

    if model == MODEL_EVANS_METAL:
        # Evans (2010) Eq. 4-24 (metallized):
        #   (ρ_c · ṙ_mm/s) / G = 0.0259 · Re_n^{0.074} · (r_c / r_th)^{-0.154}
        r_th = throat_d / 2.0
        curv_ratio = max(r_c / max(r_th, 1e-9), 0.1)
        group = 0.0259 * (re_norm ** 0.074) * (curv_ratio ** -0.154)
        rate_mm = group * g_flux / rho_c
        return max(0.0, scale * rate_mm * _MM_TO_M)

    # Unknown model → no erosion (safer than guessing)
    return 0.0


def describe_model(model: str) -> str:
    """Short UI / log description of a model."""
    return {
        MODEL_CONSTANT: "Legacy: ṙ = erosionCoeff · P (fudge factor)",
        MODEL_GEISLER: "Geisler-style: ṙ ∝ X_H2O · P^0.8",
        MODEL_BARTZ: "Bartz + diffusion-limited mass transfer (geometry-aware)",
        MODEL_EVANS_NONMETAL: "Evans 2010 non-metallized SRM correlation (Eq. 4-22)",
        MODEL_EVANS_METAL: "Evans 2010 metallized SRM correlation (Eq. 4-24)",
    }.get(model, model)
