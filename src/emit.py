"""Emit the final pricing CSV and run the official format/margin checks.

The submission format is fixed by the official package: UTF-8 CSV (BOM allowed),
header `sku_id,date,discount`, one row per (SKU, promo date), legal tiers
{0, 0.1, 0.2, 0.3, 0.5}, at most 2 MiB.

NOTE: the official README warns that two export mistakes invalidate the whole
file — (1) writing the row index as the first column, and (2) round-tripping
through Excel, which rewrites dates as YYYY/MM/DD. We write the bytes directly
and keep the ISO date strings.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

from .demand import TIERS, load_package, build_arrays, estimate_scenario
from .solver import Scenario, solve


def write_submission(path, sku_ids, dates, tiers):
    """Write the submission CSV. tiers: (n,) or (n,T) tier indices."""
    import numpy as np
    t = np.asarray(tiers)
    if t.ndim == 1:
        t = np.repeat(t[:, None], len(dates), axis=1)
    lines = ["sku_id,date,discount"]
    for i, sid in enumerate(sku_ids):
        for d, date in enumerate(dates):
            lines.append("%s,%s,%s" % (sid, date, repr(TIERS[int(t[i, d])])))
    data = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(data)
    return len(data.encode("utf-8"))


def build_plan(pkg_dir, guard=True, verbose=True):
    """Fit -> solve -> plan for one package directory."""
    hist, skus, cons = load_package(pkg_dir)
    A = build_arrays(hist, skus, cons)
    fit = estimate_scenario(A)
    Sc = Scenario(fit["base"], fit["e"], fit["m"], fit["beta"], fit["eta"], fit["sat"],
                  fit["cat"], fit["sub"], fit["w"], fit["P0"], fit["cost"], fit["stock"],
                  fit["sat_from"])
    budget = float(cons["subsidy_budget"])
    tiers, report = solve(Sc, budget, guard=guard)
    if verbose:
        diag = fit["diagnostics"]
        print("  fitted: elasticity identified %d/%d, median %.3f"
              % (diag["elasticity_identified"], len(fit["e"]), diag["elasticity_median"]))
        print("  solved: lambda=%s gmv=%.0f subsidy=%.0f units=%.0f bound=%.2f (budget %.0f)"
              % (report["lam"], report["gmv"], report["subsidy"], report["units"],
                 report["bound"], budget))
    return dict(tiers=tiers, report=report, fit=fit, cons=cons, sku_ids=A["sku_ids"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate the O3 pricing plan for a package.")
    ap.add_argument("--data", required=True, help="package directory (dev or blind)")
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--no-guard", action="store_true",
                    help="disable the demand-independent budget guard (diagnostics only)")
    ap.add_argument("--check", action="store_true",
                    help="run the package's own check_submission.py afterwards")
    args = ap.parse_args(argv)

    print("[fit+solve] %s" % args.data)
    plan = build_plan(args.data, guard=not args.no_guard)
    nbytes = write_submission(args.out, plan["sku_ids"], plan["cons"]["promo_dates"],
                              plan["tiers"])
    print("[emit] %s (%d bytes, %d rows)" % (args.out, nbytes, len(plan["sku_ids"]) * 7))
    if nbytes > 2 * 1024 * 1024:
        print("[emit] ERROR: file exceeds the 2 MiB limit", file=sys.stderr)
        return 2
    if args.check:
        # the official check must run inside the package directory
        cmd = [sys.executable, "check_submission.py", os.path.abspath(args.out)]
        print("[check] %s" % " ".join(cmd))
        return subprocess.call(cmd, cwd=args.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
