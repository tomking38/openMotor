#!/usr/bin/env python3
"""Filter an existing erosion-fit summary and rebuild plots (no re-sim).

Run from the repo root, same as fit_erosion.py:
    python replot_summary.py --min-class G
    python replot_summary.py --min-class G --suffix Gplus
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from erosion_fit.replot_summary import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
