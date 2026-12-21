"""Make 2-object variants of the LIBERO-Object tasks.

For each original task: keep the target object (target_object_region), ONE distractor (the object in
other_object_region_0), and the basket. All other objects, their regions and init predicates are removed.
Region ranges, goal, language and file names are unchanged, so the prompt the policy sees is identical.

Usage: python make_2obj_bddl.py <src_bddl_dir> <dst_dir>
"""

import pathlib
import re
import sys

KEEP_OTHER = "other_object_region_0"


def strip_blocks(lines, drop_region_names):
    """Remove (region_name ...) blocks inside :regions by paren-depth tracking."""
    out, skipping, depth = [], False, 0
    for ln in lines:
        s = ln.strip()
        if not skipping and s.startswith("(") and s[1:].split()[0] in drop_region_names:
            skipping, depth = True, 0
        if skipping:
            depth += ln.count("(") - ln.count(")")
            if depth <= 0:
                skipping = False
            continue
        out.append(ln)
    return out


def convert(text):
    init = re.findall(r"\(On (\S+) floor_(\S+)\)", text)
    obj_region = dict(init)  # obj -> region name
    target = next(o for o, r in obj_region.items() if r == "target_object_region")
    keep_other = next(o for o, r in obj_region.items() if r == KEEP_OTHER)
    drop_objs = [o for o, r in obj_region.items() if r.startswith("other_object_region_") and r != KEEP_OTHER]
    drop_regions = {obj_region[o] for o in drop_objs}

    lines = strip_blocks(text.splitlines(keepends=True), drop_regions)
    out = []
    for ln in lines:
        s = ln.strip()
        # object declarations: "<name> - <category>"
        m = re.match(r"^(\S+) - \S+$", s)
        if m and m.group(1) in drop_objs:
            continue
        m = re.match(r"^\(On (\S+) floor_\S+\)$", s)
        if m and m.group(1) in drop_objs:
            continue
        out.append(ln)
    new = "".join(out)
    for o in drop_objs:
        assert o not in new, f"{o} still referenced"
    return new, target, keep_other, drop_objs


def main():
    src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.bddl")):
        new, target, other, dropped = convert(f.read_text())
        (dst / f.name).write_text(new)
        print(f"{f.stem}: keep [{target}, {other}, basket_1], drop {dropped}")


if __name__ == "__main__":
    main()
