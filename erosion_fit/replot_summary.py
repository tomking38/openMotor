#!/usr/bin/env python3
"""Rebuild summary.csv / summary.json / summary.png from an existing fit run.

Does not re-simulate. Use this to drop junk classes (e.g. everything below G)
before looking at cross-motor scatter plots.

Examples (from repo root)
    python -m erosion_fit.replot_summary --min-class G
    python -m erosion_fit.replot_summary --out erosion_fit_results --min-class G
    python -m erosion_fit.replot_summary --exclude D13W,F40W
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Set

from .plotting import plot_summary

_CLASS_ORDER = "ABCDEFGHIJKLMNO"


def impulse_class(designation: str) -> Optional[str]:
    m = re.match(r"\s*([A-O])", designation or "", re.I)
    return m.group(1).upper() if m else None


def class_at_least(designation: str, min_class: str) -> bool:
    c = impulse_class(designation)
    if c is None:
        return False
    return _CLASS_ORDER.index(c) >= _CLASS_ORDER.index(min_class.upper())


def load_rows(out_dir: str) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    json_path = os.path.join(out_dir, "summary.json")
    csv_path = os.path.join(out_dir, "summary.csv")
    meta: Dict[str, Any] = {}
    if os.path.isfile(json_path):
        data = json.load(open(json_path, encoding="utf-8"))
        rows = list(data.get("results") or [])
        meta = {k: v for k, v in data.items() if k != "results"}
        return rows, meta
    if os.path.isfile(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        # coerce numeric fields commonly used by plot_summary
        for r in rows:
            for k, v in list(r.items()):
                if v is None or v == "":
                    continue
                try:
                    if any(ch in v for ch in ".eE") or v.isdigit() or (v[0] == "-" and v[1:].replace(".", "", 1).isdigit()):
                        r[k] = float(v)
                except Exception:
                    pass
        return rows, meta
    raise FileNotFoundError("No summary.json or summary.csv in {}".format(out_dir))


def filter_rows(
    rows: List[Dict[str, Any]],
    *,
    min_class: Optional[str] = None,
    exclude: Optional[Set[str]] = None,
) -> tuple[List[Dict[str, Any]], List[str]]:
    exclude = {e.upper() for e in (exclude or set())}
    kept: List[Dict[str, Any]] = []
    dropped: List[str] = []
    for r in rows:
        des = str(r.get("designation") or "")
        if des.upper() in exclude:
            dropped.append(des)
            continue
        if min_class and not class_at_least(des, min_class):
            dropped.append(des)
            continue
        kept.append(r)
    return kept, dropped


def write_summary(out_dir: str, rows: List[Dict[str, Any]], meta: Dict[str, Any]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "summary.csv")
    json_path = os.path.join(out_dir, "summary.json")
    png_path = os.path.join(out_dir, "summary.png")

    if rows:
        fields = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    else:
        open(csv_path, "w", encoding="utf-8").write("")

    payload = dict(meta)
    payload["results"] = rows
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    plot_summary(png_path, rows)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Filter existing erosion-fit summary and replot (no re-sim)")
    ap.add_argument("--out", default="erosion_fit_results", help="Results directory with summary.json/csv")
    ap.add_argument(
        "--min-class",
        default="G",
        help="Keep impulse class >= this letter (default G = drop A–F). Use '' to keep all.",
    )
    ap.add_argument("--exclude", default="", help="Comma-separated designations to drop")
    ap.add_argument(
        "--in-place",
        action="store_true",
        default=True,
        help="Overwrite summary.* in --out (default)",
    )
    ap.add_argument(
        "--suffix",
        default="",
        help="If set, write summary_<suffix>.* instead of overwriting (e.g. Gplus)",
    )
    args = ap.parse_args(argv)

    rows, meta = load_rows(args.out)
    exclude = {s.strip() for s in args.exclude.split(",") if s.strip()}
    min_class = args.min_class.strip() or None
    kept, dropped = filter_rows(rows, min_class=min_class, exclude=exclude)

    print("Loaded {} result(s) from {}".format(len(rows), os.path.abspath(args.out)))
    if min_class:
        print("Filter: impulse class >= {}".format(min_class.upper()))
    if exclude:
        print("Exclude: {}".format(", ".join(sorted(exclude))))
    print("Kept {}: {}".format(len(kept), ", ".join(r.get("designation", "?") for r in kept) or "(none)"))
    print("Dropped {}: {}".format(len(dropped), ", ".join(dropped) or "(none)"))

    if args.suffix:
        # write sibling files alongside the originals
        out_dir = args.out
        os.makedirs(out_dir, exist_ok=True)
        tag = args.suffix
        csv_path = os.path.join(out_dir, "summary_{}.csv".format(tag))
        json_path = os.path.join(out_dir, "summary_{}.json".format(tag))
        png_path = os.path.join(out_dir, "summary_{}.png".format(tag))
        if kept:
            fields = list(kept[0].keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(kept)
        payload = dict(meta)
        payload["results"] = kept
        payload["filter"] = {"min_class": min_class, "exclude": sorted(exclude), "dropped": dropped}
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        plot_summary(png_path, kept)
        print("Wrote {}, {}, {}".format(csv_path, json_path, png_path))
    else:
        # backup originals once
        for name in ("summary.csv", "summary.json", "summary.png"):
            src = os.path.join(args.out, name)
            bak = os.path.join(args.out, name + ".all_bak")
            if os.path.isfile(src) and not os.path.isfile(bak):
                open(bak, "wb").write(open(src, "rb").read())
                print("Backup {}".format(bak))
        meta = dict(meta)
        meta["filter"] = {"min_class": min_class, "exclude": sorted(exclude), "dropped": dropped}
        write_summary(args.out, kept, meta)
        print("Updated summary.csv / summary.json / summary.png in {}".format(os.path.abspath(args.out)))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
