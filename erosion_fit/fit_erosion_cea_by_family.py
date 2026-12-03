#!/usr/bin/env python3
"""Fit throat-erosion S and ke by propellant family, with NASA CEA chemistry.

``S`` is the empirical ``erosion_scale`` (bartz, geisler, Evans). ``ke`` is the
``constantScale`` ``erosion_coeff``. Both use the same motor cases, objective,
and optimizer as ``fit_erosion_global.py``. Motors are grouped by the
``prop_info`` family in ``erosion_fit/motors.yaml``, and each family is mapped
onto the matching NASA CEA preset in ``motorlib/cea.py``.

Examples (from the repo root):

    python3 erosion_fit/fit_erosion_cea_by_family.py
    python3 erosion_fit/fit_erosion_cea_by_family.py --models all
    python3 erosion_fit/fit_erosion_cea_by_family.py --models bartz,evansMetal
    python3 erosion_fit/fit_erosion_cea_by_family.py --no-cea
    python3 erosion_fit/fit_erosion_cea_by_family.py --compare-baseline
    python3 erosion_fit/fit_erosion_cea_by_family.py --families "Blue Thunder" --limit 2
"""

from __future__ import annotations

import argparse
import os
import sys

# Keep BLAS single-threaded before NumPy is imported (see family_fit).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from erosion_fit.cea_families import (  # noqa: E402
    DEFAULT_MODEL_TEXT,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_WEIGHTS,
)
from erosion_fit.global_fit import ALL_MODELS  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fit throat-erosion S (erosion_scale) and ke (constantScale erosion_coeff) "
            "by propellant family, with NASA CEA chemistry."
        )
    )
    parser.add_argument(
        "--catalog",
        default=os.path.join(_ROOT, "erosion_fit", "motors.yaml"),
        help="Motor catalog YAML (default: erosion_fit/motors.yaml)",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="CSV and Markdown output directory",
    )
    parser.add_argument("--cache", default="erosion_fit_cache", help="Drawing / geometry cache directory")
    parser.add_argument("--motors", help="Comma-separated designations (default: all enabled)")
    parser.add_argument("--smoke", action="store_true", help="Only motors marked test_set: true")
    parser.add_argument(
        "--families",
        help='Comma-separated prop_info families, e.g. "Blue Thunder,Redline"',
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only the first N motors after --motors / --families filtering",
    )
    parser.add_argument(
        "--models",
        default=DEFAULT_MODEL_TEXT,
        help="Comma-separated empirical models, or 'all' ({})".format(",".join(ALL_MODELS)),
    )
    parser.add_argument(
        "--no-cea",
        action="store_true",
        help="Keep legacy manual thermochemistry (do not enable NASA CEA)",
    )
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Fit twice: NASA CEA, then the legacy manual propellant tabs",
    )
    parser.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS,
        help="Objective weights, same form as fit_erosion_global.py",
    )
    parser.add_argument(
        "--bounds",
        default=None,
        help="lo,hi for empirical S (erosion_scale). Model defaults match fit_erosion_global.py",
    )
    parser.add_argument(
        "--ke-bounds",
        default=None,
        help="lo,hi for ke (erosion_coeff). Default is the constantScale bound (0, 5e-8)",
    )
    parser.add_argument("--timestep", type=float, default=0.001, help="Simulation timestep in seconds")
    parser.add_argument(
        "--maxiter",
        type=int,
        default=25,
        help="Optimizer iterations (same default as fit_erosion_global.py)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="Fit worker processes. 0 uses the CPU count. 1 runs serially with per-trial progress",
    )
    parser.add_argument(
        "--family-only",
        action="store_true",
        help="Fit one shared parameter per propellant family and skip the per-motor fits",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore checkpoints in the output directory and fit every selected motor again",
    )
    parser.add_argument(
        "--ke-from",
        default=None,
        help=(
            "Reuse constantScale ke from a console log, per_motor.csv / per_family.csv, "
            "or fit_erosion.py summary.csv. Redline values pinned at the upper bound are re-fitted."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from erosion_fit.family_fit import execute

    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
