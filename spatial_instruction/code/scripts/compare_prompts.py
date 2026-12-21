"""Comparison table: object-name prompt vs position prompt on the same side-by-side 2-object scenes.

Usage: python compare_prompts.py --object <dir> [<dir> ...] --position <dir> [<dir> ...] [--out file.md]
Each dir holds results_*.jsonl from eval_libero_custom.py.
"""

import argparse
import collections
import glob
import json
import math
import os

A_TRAINED = {0, 2, 3, 5, 6}  # original LIBERO-Object target region x=-0.12,y=-0.24 (image right/back)


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def load(dirs):
    return [json.loads(l) for d in dirs for f in sorted(glob.glob(os.path.join(d, "results_*.jsonl"))) for l in open(f)]


def rate(rs, ci=True):
    k, n = sum(r["success"] for r in rs), len(rs)
    if n == 0:
        return "-"
    s = f"{k}/{n} = {100 * k / n:.1f}%"
    if ci:
        lo, hi = wilson(k, n)
        s += f" ({lo:.1f}–{hi:.1f})"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", nargs="+", required=True)
    ap.add_argument("--position", nargs="+", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    R = {"object-name prompt": load(a.object), "position prompt": load(a.position)}
    names = list(R)
    ex = {}
    for nm, rs in R.items():
        for v in ("target_left", "target_right"):
            p = next((r.get("prompt") or r["task"] for r in rs if r["variant"] == v), "")
            ex[(nm, v)] = p
    L = ["# Object-name vs position prompt — LIBERO-Object 2-object side-by-side", ""]
    L += ["Example prompts:", ""]
    for nm in names:
        L.append(f"- **{nm}**: left → `{ex[(nm, 'target_left')]}`, right → `{ex[(nm, 'target_right')]}`")
    L += ["", "## Overall (success, 95% Wilson CI)", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for lab, f in [
        ("all", lambda r: True),
        ("target on image-left", lambda r: r["variant"] == "target_left"),
        ("target on image-right", lambda r: r["variant"] == "target_right"),
        ("A-trained targets, left", lambda r: r["task_id"] in A_TRAINED and r["variant"] == "target_left"),
        ("A-trained targets, right", lambda r: r["task_id"] in A_TRAINED and r["variant"] == "target_right"),
        ("B-trained targets, left", lambda r: r["task_id"] not in A_TRAINED and r["variant"] == "target_left"),
        ("B-trained targets, right", lambda r: r["task_id"] not in A_TRAINED and r["variant"] == "target_right"),
    ]:
        L.append(f"| {lab} | " + " | ".join(rate([r for r in R[n] if f(r)]) for n in names) + " |")
    L += ["", "## Per task (successes / 25 per side)", ""]
    hdr = "| id | target object | orig. loc | " + " | ".join(f"{n} L | {n} R" for n in names) + " |"
    L += [hdr, "|---|---|---|" + "---|" * (2 * len(names))]
    tasks = sorted({(r["task_id"], r["task"]) for n in names for r in R[n]})
    for tid, task in tasks:
        obj = task.split("pick up the ", 1)[-1].split(" and place", 1)[0]
        cells = []
        for n in names:
            for v in ("target_left", "target_right"):
                rs = [r for r in R[n] if r["task_id"] == tid and r["variant"] == v]
                cells.append(f"{sum(r['success'] for r in rs)}/{len(rs)}" if rs else "-")
        L.append(f"| {tid} | {obj} | {'A' if tid in A_TRAINED else 'B'} | " + " | ".join(cells) + " |")
    L += ["", "orig. loc: where the target sat in the original LIBERO-Object scenes — "
          "A = right-back (x=-0.12, y=-0.24), B = center-front (x=+0.05, y=-0.10)."]
    text = "\n".join(L)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
