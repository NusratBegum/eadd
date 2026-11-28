# SPDX-FileCopyrightText: 2026 Nusrat Begum
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
"""Command line: run EADD over a CSV file (one row per sample, in arrival order)."""

import argparse
import csv
import json
import sys
import warnings
from typing import Dict, Iterator, List, Optional, Sequence

from eadd.detector import EADD


def read_rows(path: str, columns: Optional[Sequence[str]] = None) -> Iterator[Dict[str, float]]:
    """Yield the chosen numerical columns of each CSV row ('-' reads standard input)."""
    f = sys.stdin if path == "-" else open(path, newline="")
    with f:
        reader = csv.DictReader(f)
        names = list(columns or reader.fieldnames or [])
        missing = [c for c in names if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"columns not in the file: {missing}")
        for line, row in enumerate(reader, 2):
            try:
                yield {c: float(row[c]) for c in names}
            except (TypeError, ValueError):
                raise ValueError(f"line {line}: every chosen column must be a number; pick columns with --columns")


def detect(path: str, columns: Optional[Sequence[str]] = None, seed: int = 0, top: int = 5, **settings) -> List[Dict]:
    """Run EADD over a CSV file and return one report per alarm."""
    warnings.filterwarnings("ignore")
    detector = EADD(seed=seed, **settings)
    alarms = []
    for row in read_rows(path, columns):
        if detector.update(row):
            report = dict(detector.get_last_report())
            report["features"] = {k: round(v, 2) for k, v in list(report["features"].items())[:top]}
            alarms.append(report)
    return alarms


def main(argv: Optional[Sequence[str]] = None) -> int:
    from eadd import __version__

    p = argparse.ArgumentParser(prog="eadd", description="Label-free feature drift detection (EADD).")
    p.add_argument("--version", action="version", version=f"eadd {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("detect", help="detect drift in a CSV file, rows in arrival order")
    d.add_argument("csv", help="CSV file with a header row, or - for standard input")
    d.add_argument("--columns", nargs="+", help="numerical columns to monitor (default: all)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--top", type=int, default=5, help="features listed per alarm")
    d.add_argument("--reference", type=int, default=500, help="reference window size")
    d.add_argument("--current", type=int, default=200, help="current window size")
    d.add_argument("--every", type=int, default=50, help="samples between checks")
    d.add_argument("--json", action="store_true", help="print one JSON object per alarm")
    s = sub.add_parser("demo", help="run EADD on a synthetic stream with drift at sample 3,000")
    s.add_argument("pattern", nargs="?", default="gradual",
                   choices=["stable", "abrupt", "gradual", "incremental", "recurring"])
    args = p.parse_args(argv)

    if args.command == "demo":
        from eadd.synthetic import drift_stream

        warnings.filterwarnings("ignore")
        stream, truth = drift_stream(args.pattern, seed=0)
        detector = EADD(seed=0)
        print(f"{args.pattern} drift starts at {truth or 'none'}; features f0 and f1 drift")
        for row in stream:
            if detector.update(row):
                r = detector.get_last_report()
                top = ", ".join(f"{k} {v:.0f}%" for k, v in list(r["features"].items())[:2])
                print(f"alarm at sample {r['t']}: AUC {r['auc']:.2f}, p = {r['p_value']:.3f}, top features {top}")
        return 0

    try:
        alarms = detect(args.csv, args.columns, args.seed, args.top, n_reference_samples=args.reference,
                        n_current_samples=args.current, monitoring_frequency=args.every)
    except (OSError, ValueError) as e:
        print(f"eadd: {e}", file=sys.stderr)
        return 2
    for a in alarms:
        if args.json:
            print(json.dumps(a))
        else:
            top = ", ".join(f"{k} {v:.0f}%" for k, v in a["features"].items())
            print(f"drift at row {a['t']}: AUC {a['auc']:.2f}, p = {a['p_value']:.3f}; features: {top}")
    if not alarms and not args.json:
        print("no drift detected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
