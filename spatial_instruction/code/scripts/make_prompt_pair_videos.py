"""Side-by-side comparison video: object-name prompt rollout (left panel) vs spatial prompt rollout (right panel)
on the same init state. Prompt text above each panel, prompt type + outcome below. Shorter clip freezes on its last frame.

Usage (client venv):
  python make_prompt_pair_videos.py --out <dir> --pair <variant> <task_id> <episode> [--pair ...]
  python make_prompt_pair_videos.py --out <dir> --all-obj-fail-pos-success   # every episode: object prompt failed, spatial succeeded
"""

import argparse
import glob
import json
import os
import textwrap

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OBJ_RUN = "outputs/libero_object_2obj_sbs_3155162"
POS_RUNS = {"target_left": "outputs/sbs_posprompt_left_3156842", "target_right": "outputs/sbs_posprompt_right_3156815"}
FONT = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"
SCALE, GAP, TOP, BOT = 2, 16, 80, 48  # 224*2=448 panels -> 912x576 (both multiples of 16)


def record(run, v, t, ep):
    for f in glob.glob(os.path.join(run, "results_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if (r["variant"], r["task_id"], r["episode"]) == (v, t, ep):
                return r
    raise KeyError((run, v, t, ep))


def frames(run, r):
    name = f"{r['variant']}_t{r['task_id']:02d}_ep{r['episode']:02d}_{'success' if r['success'] else 'failure'}.mp4"
    return [np.asarray(f) for f in imageio.mimread(os.path.join(run, "videos", name), memtest=False)]


def panel(img, prompt, label, ok, f, fb):
    W = img.shape[1] * SCALE
    canvas = Image.new("RGB", (W, TOP + img.shape[0] * SCALE + BOT), "white")
    canvas.paste(Image.fromarray(img).resize((W, img.shape[0] * SCALE), Image.NEAREST), (0, TOP))
    d = ImageDraw.Draw(canvas)
    lines = textwrap.wrap(f'"{prompt}"', width=38)
    y = (TOP - 26 * len(lines)) // 2
    for ln in lines:
        d.text(((W - d.textlength(ln, font=f)) / 2, y), ln, fill="black", font=f)
        y += 26
    col = (0, 130, 0) if ok else (200, 0, 0)
    d.text(((W - d.textlength(label, font=fb)) / 2, TOP + img.shape[0] * SCALE + 12), label, fill=col, font=fb)
    return np.asarray(canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pair", nargs=3, action="append", default=[], metavar=("VARIANT", "TASK", "EP"))
    ap.add_argument("--all-obj-fail-pos-success", action="store_true")
    ap.add_argument("--preview", action="store_true", help="also save a png of the frame where the shorter clip ends")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.all_obj_fail_pos_success:
        ro_all = {(r["variant"], r["task_id"], r["episode"]): r for f in glob.glob(os.path.join(OBJ_RUN, "results_*.jsonl")) for r in map(json.loads, open(f))}
        rp_all = {(r["variant"], r["task_id"], r["episode"]): r for d in POS_RUNS.values() for f in glob.glob(os.path.join(d, "results_*.jsonl")) for r in map(json.loads, open(f))}
        a.pair += [k for k in sorted(ro_all) if k in rp_all and not ro_all[k]["success"] and rp_all[k]["success"]]
    index = ["file,variant,task_id,target_object,episode,init_seed,object_prompt,object_result,object_steps,spatial_prompt,spatial_result,spatial_steps"]
    f, fb = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT_B, 22)
    for i, (v, t, ep) in enumerate(a.pair, 1):
        t, ep = int(t), int(ep)
        ro, rp = record(OBJ_RUN, v, t, ep), record(POS_RUNS[v], v, t, ep)
        assert ro["init_seed"] == rp["init_seed"]
        fo, fp = frames(OBJ_RUN, ro), frames(POS_RUNS[v], rp)
        n = max(len(fo), len(fp))
        res = lambda r: "success" if r["success"] else "failure"
        out = []
        for k in range(n):
            po = panel(fo[min(k, len(fo) - 1)], ro.get("prompt") or ro["task"], f"Object prompt ({res(ro)})", ro["success"], f, fb)
            pp = panel(fp[min(k, len(fp) - 1)], rp["prompt"], f"Spatial prompt ({res(rp)})", rp["success"], f, fb)
            out.append(np.concatenate([po, np.full((po.shape[0], GAP, 3), 255, np.uint8), pp], axis=1))
        obj = ro["task"].split("pick up the ", 1)[-1].split(" and place", 1)[0].replace(" ", "_")
        side = v.replace("target_", "")
        name = f"{side}_t{t:02d}_{obj}_ep{ep:02d}_seed{ro['init_seed']}.mp4"
        path = os.path.join(a.out, name)
        imageio.mimwrite(path, out, fps=10)
        if a.preview:
            Image.fromarray(out[min(len(fp), len(fo)) - 1]).save(path.replace(".mp4", "_preview.png"))
        index.append(f"{name},{v},{t},{obj.replace('_', ' ')},{ep},{ro['init_seed']},\"{ro.get('prompt') or ro['task']}\",{res(ro)},{ro['steps']},\"{rp['prompt']}\",{res(rp)},{rp['steps']}")
        print(f"[{i}/{len(a.pair)}] {path}  frames={n} (object {len(fo)}, spatial {len(fp)})", flush=True)
    open(os.path.join(a.out, "index.csv"), "w").write("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
