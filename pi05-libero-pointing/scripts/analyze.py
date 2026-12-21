"""Summarise results/<suite>/<condition>/task*.jsonl -> success tables + failure taxonomy.

Usage: python scripts/analyze.py [root]   (default: released_logs/main)
Episodes that ended in an exception are not policy failures, so they are excluded and counted separately.

Failure categories (for failed episodes):
  wrong_object          : grasped some movable object that is not in the goal and never grasped the goal subject
  wrong_then_target     : grasped a non-goal object AND the goal subject at some point
  target_not_completed  : only grasped goal object(s) but goal not reached (placement / drop / timeout)
  no_grasp              : never grasped anything (missed grasp, froze, fixture-only tasks that failed)
"""

import collections
import glob
import json
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "released_logs/main"
MIN_GRASP = 2  # grasp detections (checked every 2 sim steps) needed to count an object as grasped


def parent(name):
    for suf in ("_contain_region", "_top_region", "_middle_region", "_bottom_region", "_region"):
        if name.endswith(suf):
            return None  # regions are not graspable
    return name


def classify(r):
    goal_objs = {parent(x) for g in r["goals"] for x in g[1:]} - {None}
    subjects = {g[1] for g in r["goals"]}
    grasped = {k for k, v in r["grasped"].items() if v >= MIN_GRASP}
    wrong = grasped - goal_objs
    hit = grasped & subjects
    if r["success"]:
        return ("success_after_wrong" if wrong else "success"), sorted(wrong)
    if wrong and not hit:
        return "wrong_object", sorted(wrong)
    if wrong and hit:
        return "wrong_then_target", sorted(wrong)
    if grasped:
        return "target_not_completed", []
    return "no_grasp", []


def main():
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/*/*/task*.jsonl")):
        for line in open(f):
            if line.strip():
                rows.append(json.loads(line))
    n_err = sum(bool(r["error"]) for r in rows)
    rows = [r for r in rows if not r["error"]]
    if not rows:
        sys.exit(f"no episodes found under {ROOT}")
    print(f"{len(rows)} episodes, {n_err} excluded because of errors")
    by = collections.defaultdict(list)
    for r in rows:
        r["cat"], r["wrong_objs"] = classify(r)
        by[(r["suite"], r["condition"])].append(r)

    print("\n=== Success rate by suite x condition ===")
    for (s, c), rs in sorted(by.items()):
        n, k = len(rs), sum(r["success"] for r in rs)
        cats = collections.Counter(r["cat"] for r in rs)
        print(f"{s:15s} {c:22s} {k:4d}/{n:<4d} = {100*k/max(n,1):5.1f}%   " +
              "  ".join(f"{x}={cats[x]}" for x in ("wrong_object", "wrong_then_target", "target_not_completed",
                                                    "no_grasp", "success_after_wrong")))

    print("\n=== Per task (success %, wrong-object failures) ===")
    tasks = collections.defaultdict(dict)
    for (s, c), rs in by.items():
        for r in rs:
            tasks[(s, r["task_id"], r["task"])].setdefault(c, []).append(r)
    conds = sorted({c for (_, c) in by})
    print(f"{'task':70s} " + " ".join(f"{c[:14]:>16s}" for c in conds))
    for key in sorted(tasks):
        s, tid, desc = key
        cells = []
        for c in conds:
            rs = tasks[key].get(c, [])
            if not rs:
                cells.append(f"{'-':>16s}")
                continue
            sr = 100 * sum(r["success"] for r in rs) / len(rs)
            wo = sum(r["cat"] in ("wrong_object", "wrong_then_target") for r in rs)
            cells.append(f"{sr:6.0f}% wo={wo:<2d}/{len(rs):<3d}")
        print(f"{(s[7:] + ' ' + str(tid) + ' ' + desc)[:70]:70s} " + " ".join(cells))

    print("\n=== Wrong-object failure episodes ===")
    for r in rows:
        if r["cat"] in ("wrong_object", "wrong_then_target"):
            print(f"{r['suite']} {r['condition']} t{r['task_id']} ep{r['episode']}: '{r['task']}' "
                  f"grasped={r['grasped']} first={r['first_grasp']} goals={r['goals']}")


if __name__ == "__main__":
    main()
