"""Resume finished erosion fits and import previously printed ``ke`` values.

A checkpoint is one JSON object per completed fit. The key mixes chemistry,
model, scope, motor or family name, the search scale (``log10`` or ``linear``),
and a hash of the settings that change the answer (requested bounds, the
interval actually searched, timestep, maxiter, weights, CEA preset, and the
motors in the group). A rerun skips a key that is already on disk. A previous
linear ``(0, 50)`` checkpoint does not match a log10 key, so it is refit
instead of reused.

``--ke-from`` reads ``ke`` without that hash. A console log, this script's
CSV files, ``fit_erosion.py`` ``summary.csv``, and ``fit_erosion_global.py``
``per_motor.csv`` are accepted. Values from another chemistry are kept only
with a warning. A Redline ``ke`` pinned at the upper bound, or any fit whose
RMSE is 0, is refused so the broken gamma run is not reused.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .cea_families import bound_hit, normalize_family

# mean_rmse printed as 0.0000 is a failed curve, not a perfect match.
_RMSE_ZERO = 1.0e-8

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_LOG_KE = re.compile(
    rf"done\s+(?P<chemistry>\S+)\s+constantScale\s+ke\s+"
    rf"(?P<scope>motor|family)\s+(?P<name>.+?)\s+"
    rf"(?:n=(?P<n>\d+)\s+)?"
    rf"erosion_coeff=(?P<value>{_NUMBER})\s+"
    rf"mean_rmse=(?P<rmse>{_NUMBER})"
    rf"(?P<tail>.*)$",
    re.IGNORECASE,
)


def settings_hash(settings: Mapping[str, Any]) -> str:
    """Stable short hash of the fit settings that must match for a resume."""
    blob = json.dumps(_canon(settings), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def fit_key(
    chemistry: str,
    model: str,
    scope: str,
    name: str,
    digest: str,
    search: str = "log10",
) -> str:
    return "|".join((chemistry, model, scope, name, search or "log10", digest))


def _canon(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canon(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canon(item) for item in value]
    if isinstance(value, float):
        return float(f"{value:.12g}")
    if isinstance(value, (int, str)) or value is None:
        return value
    return str(value)


def task_settings(task: Mapping[str, Any]) -> Dict[str, Any]:
    bounds = task["bounds"]
    weights = task.get("weights") or {}
    search = str(task.get("search") or "log10")
    searched = task.get("search_bounds") or bounds
    return {
        "bounds": [float(bounds[0]), float(bounds[1])],
        "search": search,
        "search_bounds": [float(searched[0]), float(searched[1])],
        "timestep": float(task["timestep"]),
        "maxiter": int(task["maxiter"]),
        "weights": {str(key): float(weights[key]) for key in sorted(weights)},
        "preset_id": str(task.get("preset_id") or ""),
        "motors": sorted(str(name) for name in task.get("motors") or []),
    }


def task_name(task: Mapping[str, Any]) -> str:
    if task.get("scope") == "motor":
        return str(task.get("designation") or (task.get("motors") or [""])[0])
    return str(task.get("family") or "")


def task_key(task: Mapping[str, Any]) -> str:
    settings = task_settings(task)
    return fit_key(
        str(task["chemistry"]),
        str(task["model"]),
        str(task["scope"]),
        task_name(task),
        settings_hash(settings),
        search=str(settings["search"]),
    )


def reject_saved_fit(
    record: Mapping[str, Any],
    *,
    family: str = "",
    quantity: str = "ke",
    bounds: Optional[Tuple[float, float]] = None,
) -> str:
    """Return why a saved fit must be recomputed, or ``''`` when it is safe to reuse.

    RMSE of 0 is the degenerate-sim bug. A Redline ``ke`` on the upper bound
    is the gamma <= 1 bug: the optimizer walked to the bound because every
    trial scored as a perfect fit.
    """
    rmse = record.get("rmse")
    if rmse is not None and rmse != "":
        try:
            rmse_value = float(rmse)
        except (TypeError, ValueError):
            return "mean_rmse is not a number"
        if not math.isfinite(rmse_value) or rmse_value <= _RMSE_ZERO:
            return "mean_rmse is 0, so the simulation was scored as a perfect fit"
    fam = normalize_family(family or str(record.get("family") or ""))
    if quantity == "ke" and fam == "redline":
        hit = str(record.get("at_bound") or "")
        if not hit and bounds is not None:
            try:
                hit = bound_hit(float(record["value"]), bounds)
            except (TypeError, ValueError, KeyError):
                hit = ""
        if hit == "upper":
            return (
                "Redline ke is pinned at the upper bound from the unphysical "
                "equilibrium gamma and must be re-fitted"
            )
    return ""


def _bound_from_tail(tail: str) -> str:
    match = re.search(r"AT\s+(UPPER|LOWER)\s+BOUND", tail or "", re.IGNORECASE)
    if not match:
        return ""
    return match.group(1).lower()


def parse_ke_log(text: str, source: str = "") -> List[Dict[str, Any]]:
    """Pull ``constantScale`` ``ke`` lines out of a saved console log."""
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        match = _LOG_KE.search(line)
        if not match:
            continue
        scope = match.group("scope").lower()
        name = " ".join(match.group("name").split())
        chemistry = match.group("chemistry")
        rows.append(
            {
                "chemistry": chemistry,
                "model": "constantScale",
                "quantity": "ke",
                "scope": scope,
                "name": name,
                "family": name if scope == "family" else "",
                "value": float(match.group("value")),
                "rmse": float(match.group("rmse")),
                "objective": None,
                "n_motors": int(match.group("n")) if match.group("n") else (1 if scope == "motor" else 0),
                "at_bound": _bound_from_tail(match.group("tail") or ""),
                "preset_id": "",
                "motors": [name] if scope == "motor" else [],
                "source": source or "log",
                "origin": "log",
            }
        )
    return rows


def _as_float(row: Mapping[str, Any], *names: str) -> Optional[float]:
    for name in names:
        if name in row and row[name] not in (None, ""):
            try:
                return float(row[name])
            except (TypeError, ValueError):
                return None
    return None


def parse_ke_csv(text: str, source: str = "") -> Tuple[List[Dict[str, Any]], str]:
    """Read ke rows from a CSV. The second value is a short description of the file.

    This script's ``per_motor.csv`` / ``per_family.csv`` carry ``chemistry``.
    ``fit_erosion.py`` ``summary.csv`` and ``fit_erosion_global.py``
    ``per_motor.csv`` do not, so their chemistry is ``unknown`` (legacy tabs).
    """
    handle = text.splitlines()
    reader = csv.DictReader(handle)
    fields = [name.strip() for name in (reader.fieldnames or [])]
    if not fields:
        return [], ""
    fieldset = set(fields)
    rows: List[Dict[str, Any]] = []
    kind = ""
    if "quantity" in fieldset or ("chemistry" in fieldset and "scope" in fieldset):
        kind = "cea-family-csv"
        for raw in reader:
            quantity = (raw.get("quantity") or "").strip()
            model = (raw.get("model") or "").strip()
            if quantity not in ("", "ke") and model not in ("", "constantScale"):
                continue
            if quantity and quantity != "ke":
                continue
            if model and model != "constantScale":
                continue
            scope = (raw.get("scope") or "").strip() or ("motor" if raw.get("designation") else "family")
            if scope == "motor":
                name = (raw.get("designation") or raw.get("name") or "").strip()
            else:
                name = (raw.get("family") or raw.get("name") or "").strip()
            value = _as_float(raw, "value", "erosion_coeff")
            if not name or value is None:
                continue
            chemistry = (raw.get("chemistry") or "").strip() or "unknown"
            rows.append(_csv_record(raw, scope, name, value, chemistry, source, kind))
        return rows, kind

    if "erosion_coeff" in fieldset and "designation" in fieldset:
        has_model = "model" in fieldset
        kind = "global-csv" if has_model else "summary-csv"
        for raw in reader:
            model = (raw.get("model") or "").strip()
            if has_model and model and model != "constantScale":
                continue
            name = (raw.get("designation") or "").strip()
            value = _as_float(raw, "erosion_coeff", "value")
            if not name or value is None:
                continue
            rows.append(_csv_record(raw, "motor", name, value, "unknown", source, kind))
        return rows, kind
    return [], ""


def _csv_record(
    raw: Mapping[str, Any],
    scope: str,
    name: str,
    value: float,
    chemistry: str,
    source: str,
    origin: str,
) -> Dict[str, Any]:
    rmse = _as_float(raw, "mean_rmse", "rmse")
    objective = _as_float(raw, "mean_objective", "objective")
    n_motors = _as_float(raw, "n_motors")
    at_bound = str(raw.get("at_bound") or "")
    return {
        "chemistry": chemistry,
        "model": "constantScale",
        "quantity": "ke",
        "scope": scope,
        "name": name,
        "family": (raw.get("family") or (name if scope == "family" else "") or "").strip(),
        "value": value,
        "rmse": rmse,
        "objective": objective,
        "n_motors": int(n_motors) if n_motors is not None else (1 if scope == "motor" else 0),
        "at_bound": at_bound,
        "preset_id": str(raw.get("cea_preset") or ""),
        "motors": [name] if scope == "motor" else [],
        "source": source,
        "origin": origin,
    }


def load_ke_source(path: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Load ke values from a file or a directory. Notes are warnings for the user."""
    if os.path.isdir(path):
        notes = [f"Reading ke imports from directory {path}"]
        rows: List[Dict[str, Any]] = []
        names = sorted(os.listdir(path))
        preferred = [
            name for name in names
            if name in ("per_motor.csv", "per_family.csv", "summary.csv", "checkpoints.jsonl")
            or name.endswith(".log")
            or name.endswith(".txt")
        ]
        if not preferred:
            notes.append(f"No ke CSV or log files in {path}")
        for name in preferred:
            found, extra = load_ke_source(os.path.join(path, name))
            rows.extend(found)
            notes.extend(extra)
        return rows, notes

    if path.endswith(".jsonl"):
        rows = parse_ke_checkpoints(path)
        if rows:
            return rows, [f"Parsed {len(rows)} ke value(s) from checkpoints {path}"]
        return [], [f"No ke rows found in {path}"]

    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    if not text.strip():
        return [], [f"{path} is empty"]

    # A console log is not a one-row CSV. Prefer the log parser when the
    # sentinel is present, including files that also contain other text.
    if re.search(r"\bdone\s+\S+\s+constantScale\s+ke\s+", text) and "erosion_coeff=" in text:
        rows = parse_ke_log(text, source=path)
        if rows:
            return rows, [f"Parsed {len(rows)} ke value(s) from console log {path}"]

    rows, kind = parse_ke_csv(text, source=path)
    if rows:
        label = {
            "cea-family-csv": "this script's CSV",
            "global-csv": "fit_erosion_global.py CSV (chemistry not recorded; treated as legacy)",
            "summary-csv": "fit_erosion.py summary.csv (legacy manual thermochemistry)",
        }.get(kind, "CSV")
        return rows, [f"Parsed {len(rows)} ke value(s) from {label} {path}"]
    return [], [f"No ke rows found in {path}"]


def parse_ke_checkpoints(path: str) -> List[Dict[str, Any]]:
    """Read ``constantScale`` ``ke`` records out of ``checkpoints.jsonl``.

    Empirical ``S`` rows are ignored. The last JSON object for a key is not
    special here; ``index_imports`` keeps the last row for each motor or family.
    """
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            quantity = str(payload.get("quantity") or "")
            model = str(payload.get("model") or "")
            if quantity and quantity != "ke":
                continue
            if model and model != "constantScale":
                continue
            if quantity != "ke" and model != "constantScale":
                continue
            scope = str(payload.get("scope") or "")
            name = str(payload.get("name") or payload.get("designation") or "")
            if scope not in ("motor", "family") or not name:
                continue
            try:
                value = float(payload["value"])
            except (KeyError, TypeError, ValueError):
                continue
            rmse = payload.get("rmse", payload.get("mean_rmse"))
            try:
                rmse_value = float(rmse) if rmse not in (None, "") else None
            except (TypeError, ValueError):
                rmse_value = None
            n_motors = payload.get("n_motors")
            try:
                n_value = int(n_motors) if n_motors not in (None, "") else (1 if scope == "motor" else 0)
            except (TypeError, ValueError):
                n_value = 1 if scope == "motor" else 0
            rows.append(
                {
                    "chemistry": str(payload.get("chemistry") or "unknown"),
                    "model": "constantScale",
                    "quantity": "ke",
                    "scope": scope,
                    "name": name,
                    "family": str(payload.get("family") or (name if scope == "family" else "")),
                    "value": value,
                    "rmse": rmse_value,
                    "objective": payload.get("objective"),
                    "n_motors": n_value,
                    "at_bound": str(payload.get("at_bound") or ""),
                    "preset_id": str(payload.get("preset_id") or ""),
                    "motors": [name] if scope == "motor" else [],
                    "source": path,
                    "origin": "checkpoint",
                }
            )
    return rows


def chemistry_warning(records: Sequence[Mapping[str, Any]], expected: str) -> str:
    """Warn when imported ke did not come from the chemistry about to be fit."""
    if not records:
        return ""
    mismatched = []
    unknown = []
    for record in records:
        chem = str(record.get("chemistry") or "unknown")
        if chem == "unknown":
            unknown.append(record)
        elif chem != expected:
            mismatched.append(record)
    parts = []
    if unknown:
        parts.append(
            f"{len(unknown)} imported ke value(s) have no chemistry tag "
            "(fit_erosion.py / fit_erosion_global.py use the legacy manual tabs). "
            f"They are not the {expected} ke this run would compute."
        )
    if mismatched:
        seen = sorted({str(record.get("chemistry")) for record in mismatched})
        parts.append(
            f"{len(mismatched)} imported ke value(s) are from chemistry {', '.join(seen)}, "
            f"not {expected}. Those numbers are not strictly apples-to-apples."
        )
    if not parts:
        return ""
    return "WARNING: " + " ".join(parts)


class CheckpointStore:
    """Append-only JSONL of finished fits. The last record for a key wins."""

    def __init__(self, path: str, resume: bool = True):
        self.path = path
        self.resume = resume
        self.records: Dict[str, Dict[str, Any]] = {}
        self._needs_truncate = os.path.isfile(path) and not resume
        if resume and os.path.isfile(path):
            self.records = _read_jsonl(path)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if not self.resume:
            return None
        return self.records.get(key)

    def append(self, record: Mapping[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        mode = "w" if self._needs_truncate else "a"
        self._needs_truncate = False
        payload = dict(record)
        key = str(payload.get("key") or "")
        with open(self.path, mode, encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if key:
            self.records[key] = payload


def _read_jsonl(path: str) -> Dict[str, Dict[str, Any]]:
    found: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and payload.get("key"):
                found[str(payload["key"])] = payload
    return found


def index_imports(records: Iterable[Mapping[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Map ``(scope, normalized name)`` to the last acceptable-looking row.

    Rejection of Redline / zero RMSE happens later, once the family is known.
    """
    index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for record in records:
        scope = str(record.get("scope") or "")
        name = str(record.get("name") or "")
        if scope == "family":
            key = (scope, normalize_family(name))
        else:
            key = (scope, name.upper())
        index[key] = dict(record)
    return index
