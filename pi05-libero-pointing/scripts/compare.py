"""Paired comparison against baseline: same task and same initial state in both conditions.

Usage: python scripts/compare.py
Prints success and wrong-object rates with 95% intervals from a bootstrap that resamples tasks (episodes of one task
are not independent). "wrong object" = wrong_object or wrong_then_target in analyze.py.
"""

import argparse
import glob
import json
import pathlib

import numpy as np

from analyze import classify


def load(d):
    rows = [json.loads(l) for f in glob.glob(f"{d}/task*.jsonl") for l in open(f) if l.strip()]
    return {(r["task_id"], r["episode"]): r for r in rows if not r["error"]}


def wrong(r):
    return classify(r)[0] in ("wrong_object", "wrong_then_target")


def report(name, base, cond, n_boot):
    keys = sorted(set(base) & set(cond))
    tasks = sorted({t for t, _ in keys})
    out = f"{name:24s} n={len(keys):4d}"
    for label, fn in (("success", lambda r: r["success"]), ("wrong object", wrong)):
        b = np.array([fn(base[k]) for k in keys], float)
        c = np.array([fn(cond[k]) for k in keys], float)
        tid = np.array([k[0] for k in keys])
        diff = np.array([(c - b)[tid == t].sum() for t in tasks])
        cnt = np.array([(tid == t).sum() for t in tasks])
        idx = np.random.default_rng(0).integers(0, len(tasks), (n_boot, len(tasks)))
        lo, hi = np.percentile(100 * diff[idx].sum(1) / cnt[idx].sum(1), [2.5, 97.5])
        out += (f"  {label} {100*b.mean():5.1f} -> {100*c.mean():5.1f}  "
                f"({100*(c-b).mean():+5.1f} [{lo:+5.1f}, {hi:+5.1f}])")
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="released_logs/main")
    ap.add_argument("--pilot", default="released_logs/pilot")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    for suite in sorted(p for p in pathlib.Path(a.main).iterdir() if p.is_dir()):
        base = load(suite / "baseline")
        print(f"\n=== {suite.name}: all tasks ===")
        for c in sorted(p for p in suite.iterdir() if p.is_dir() and p.name != "baseline"):
            report(c.name, base, load(c), a.n_boot)
    for suite in sorted(p for p in pathlib.Path(a.pilot).iterdir() if p.is_dir()):
        base = load(pathlib.Path(a.main) / suite.name / "baseline")
        pilot = {p.name: load(p) for p in sorted(suite.iterdir()) if p.is_dir()}
        tasks = {t for r in pilot.values() for t, _ in r}
        print(f"\n=== {suite.name}: pilot tasks {sorted(tasks)} ===")
        for c in sorted(p for p in (pathlib.Path(a.main) / suite.name).iterdir() if p.name != "baseline"):
            report(c.name, base, {k: v for k, v in load(c).items() if k[0] in tasks}, a.n_boot)
        for name, r in pilot.items():
            report("pilot:" + name, base, r, a.n_boot)


if __name__ == "__main__":
    main()
