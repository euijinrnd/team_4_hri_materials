"""Aggregate results_*.jsonl from eval_libero_custom.py -> per-task table + overall success with Wilson 95% CI."""

import collections
import json
import math
import pathlib
import sys


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    out = pathlib.Path(sys.argv[1])
    title = sys.argv[2] if len(sys.argv) > 2 else out.name
    recs = [json.loads(l) for f in sorted(out.glob("results_*.jsonl")) for l in open(f) if l.strip()]
    by = collections.defaultdict(list)
    for r in recs:
        by[(r["task_id"], r["task"])].append(r)
    lines = [f"# {title}", "", "| id | task | success | rate | mean steps (succ) | errors |", "|---|---|---|---|---|---|"]
    K = N = 0
    for (tid, task), rs in sorted(by.items()):
        k = sum(r["success"] for r in rs)
        n = len(rs)
        K, N = K + k, N + n
        st = [r["steps"] for r in rs if r["success"]]
        errs = sum(r["error"] is not None for r in rs)
        ms = f"{sum(st) / len(st):.0f}" if st else "-"
        lines.append(f"| {tid} | {task} | {k}/{n} | {100 * k / n:.1f}% | {ms} | {errs} |")
    lo, hi = wilson(K, N)
    lines += ["", f"**Overall: {K}/{N} = {100 * K / max(N, 1):.1f}%** (Wilson 95% CI {100 * lo:.1f}–{100 * hi:.1f}%)"]
    variants = sorted({r.get("variant") for r in recs if r.get("variant")})
    if len(variants) > 1:
        lines += ["", "| variant | success | rate | 95% CI |", "|---|---|---|---|"]
        for v in variants:
            rs = [r for r in recs if r.get("variant") == v]
            k, n = sum(r["success"] for r in rs), len(rs)
            a, b = wilson(k, n)
            lines.append(f"| {v} | {k}/{n} | {100 * k / n:.1f}% | {100 * a:.1f}–{100 * b:.1f}% |")
        lines += ["", "| id | task | " + " | ".join(variants) + " |", "|---|---|" + "---|" * len(variants)]
        for (tid, task), rs in sorted(by.items()):
            cells = []
            for v in variants:
                vr = [r for r in rs if r.get("variant") == v]
                cells.append(f"{sum(r['success'] for r in vr)}/{len(vr)}")
            lines.append(f"| {tid} | {task} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    (out / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
