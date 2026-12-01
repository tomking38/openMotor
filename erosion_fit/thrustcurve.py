"""thrustcurve.org v1 API helpers."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

API = "https://www.thrustcurve.org/api/v1"
_MIN_INTERVAL_S = 1.05  # stay under the documented ~1 Hz rate limit
_last_call = 0.0


def _post(path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    global _last_call
    wait = _MIN_INTERVAL_S - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(
        f"{API}/{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "openMotor-erosion-fit/0.1"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            _last_call = time.time()
            return json.load(resp)
    except urllib.error.HTTPError as e:
        if e.code == 429:
            time.sleep(2.0)
            return _post(path, body)
        raise


def search_motor(designation: str, manufacturer: str = "AeroTech") -> Dict[str, Any]:
    data = _post("search.json", {"designation": designation, "manufacturer": manufacturer, "maxResults": 10})
    results = data.get("results") or []
    if not results:
        raise LookupError(f"No thrustcurve.org hit for {manufacturer} {designation}")
    # Prefer exact designation match
    for r in results:
        if (r.get("designation") or "").upper() == designation.upper():
            return r
    return results[0]


def download_samples(motor_id: str, prefer_source: str = "mfr") -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Return (time_s, thrust_N, file_meta) for the best available curve."""
    data = _post("download.json", {"motorId": motor_id, "data": "both"})
    files = data.get("results") or []
    if not files:
        raise LookupError(f"No downloadable samples for motorId={motor_id}")

    def score(f: Dict[str, Any]) -> Tuple[int, int, int]:
        fmt = 2 if f.get("format") == "RASP" else (1 if f.get("format") == "RockSim" else 0)
        src = 2 if f.get("source") == prefer_source else (1 if f.get("source") == "cert" else 0)
        n = len(f.get("samples") or [])
        return (fmt, src, n)

    best = max(files, key=score)
    samples = best.get("samples") or []
    t = np.array([float(s["time"]) for s in samples], dtype=float)
    f = np.array([float(s["thrust"]) for s in samples], dtype=float)
    if len(t) == 0 or t[0] > 1e-3:
        t = np.insert(t, 0, 0.0)
        f = np.insert(f, 0, 0.0)
    return t, f, best


def measured_stats(t: np.ndarray, thrust: np.ndarray) -> Dict[str, float]:
    """Impulse / peak / burn time from a thrust curve (SI)."""
    if len(t) < 2:
        return {"impulse": 0.0, "peak": 0.0, "burn_time": 0.0, "avg_thrust": 0.0}
    trapz = getattr(np, "trapezoid", None) or np.trapz
    impulse = float(trapz(thrust, t))
    peak = float(np.max(thrust))
    # Burn time: last time thrust is above 5% of peak (common rocketry convention)
    thresh = 0.05 * peak
    active = np.where(thrust >= thresh)[0]
    burn = float(t[active[-1]] - t[active[0]]) if len(active) else float(t[-1])
    avg = impulse / burn if burn > 0 else 0.0
    return {"impulse": impulse, "peak": peak, "burn_time": burn, "avg_thrust": avg}
