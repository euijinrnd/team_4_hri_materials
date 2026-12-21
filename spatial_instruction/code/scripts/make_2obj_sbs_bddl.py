"""Side-by-side 2-object variants of LIBERO-Object.

Starts from the 2-object BDDLs (target + distractor from other_object_region_0 + basket) and replaces the two
object regions with two fixed slots on the same row (same x), left/right of each other as seen in the agentview
image the policy gets (+y = image left, +x = toward camera). Writes two variants so target side is balanced:
  <dst>/target_left/*.bddl   target in LEFT slot, distractor in RIGHT slot
  <dst>/target_right/*.bddl  target in RIGHT slot, distractor in LEFT slot
File names (-> language prompt), goal and basket region are unchanged.

Usage: python make_2obj_sbs_bddl.py <src_2obj_dir> <dst_dir> [--x -0.03] [--y-center -0.09] [--sep 0.12] [--jitter 0.01]
"""

import argparse
import pathlib
import re


def set_range(text, region, x, y, j):
    pat = re.compile(r"(\(" + region + r"\s*\(:target floor\)\s*\(:ranges \(\s*\()([^)]*)(\))")
    new, n = pat.subn(lambda m: f"{m.group(1)}{x - j:.4f} {y - j:.4f} {x + j:.4f} {y + j:.4f}{m.group(3)}", text)
    assert n == 1, f"region {region} not found exactly once"
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--x", type=float, default=-0.03)
    ap.add_argument("--y-center", type=float, default=-0.09)
    ap.add_argument("--sep", type=float, default=0.12)
    ap.add_argument("--jitter", type=float, default=0.01)
    a = ap.parse_args()
    y_left, y_right = a.y_center + a.sep / 2, a.y_center - a.sep / 2
    for variant, (yt, yd) in {"target_left": (y_left, y_right), "target_right": (y_right, y_left)}.items():
        out = pathlib.Path(a.dst) / variant
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted(pathlib.Path(a.src).glob("*.bddl")):
            t = f.read_text()
            t = set_range(t, "target_object_region", a.x, yt, a.jitter)
            t = set_range(t, "other_object_region_0", a.x, yd, a.jitter)
            (out / f.name).write_text(t)
        print(f"{variant}: target y={yt:+.3f}, distractor y={yd:+.3f}, x={a.x:+.3f}, jitter ±{a.jitter}")


if __name__ == "__main__":
    main()
