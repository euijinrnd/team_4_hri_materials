"""Grid video of baseline wrong-object failures: green = initial position of the target, red = initial position of the
object that was grasped first. Uses the first wrong-object failure of each listed task.

Needs the rollout videos written by eval_point.py. Run with the LIBERO environment (MUJOCO_GL=egl or osmesa).
"""

import argparse
import json
import pathlib

import cv2
import imageio
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from analyze import classify
from eval_point import RES, point_pos, project_to_model_image

GREEN, RED, WHITE = (60, 230, 60), (240, 60, 60), (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def mark(img, uv, label, color, dy):
    x, y = int(uv[0]), int(uv[1])
    cv2.circle(img, (x, y), 13, color, 2, cv2.LINE_AA)
    cv2.putText(img, label, (x - 23, y + dy), FONT, 0.38, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/main/libero_90/baseline")
    ap.add_argument("--tasks", default="12,13,14,4,48,38", help="number of tasks must be a multiple of 3")
    ap.add_argument("--out", default="outputs/baseline_wrong_object.mp4")
    a = ap.parse_args()
    root = pathlib.Path(a.results)
    suite = benchmark.get_benchmark_dict()["libero_90"]()
    tiles = []
    for t in (int(x) for x in a.tasks.split(",")):
        rows = [json.loads(l) for l in open(root / f"task{t:02d}.jsonl") if l.strip()]
        fails = [r for r in rows if not r["error"] and classify(r)[0] == "wrong_object" and r["first_grasp"]]
        r = min(fails, key=lambda x: x["episode"])
        ep, task = r["episode"], suite.get_task(t)
        env = OffScreenRenderEnv(
            bddl_file_name=pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file,
            camera_heights=RES, camera_widths=RES)
        env.seed(7)
        env.reset()
        env.set_init_state(suite.get_task_init_states(t)[ep])
        target_uv = project_to_model_image(env, point_pos(env, r["target_first"]))
        wrong_uv = project_to_model_image(env, point_pos(env, r["first_grasp"]))
        env.close()
        frames = []
        for f in imageio.get_reader(root / "videos" / f"task{t:02d}_ep{ep:02d}_failure.mp4"):
            f = np.ascontiguousarray(f[..., :3]).copy()
            mark(f, target_uv, "TARGET", GREEN, -16)
            mark(f, wrong_uv, "GRASPED", RED, 26)
            bar = np.full((34, 320, 3), 20, np.uint8)
            cv2.putText(bar, task.language[:45], (4, 14), FONT, 0.38, WHITE, 1, cv2.LINE_AA)
            cv2.putText(bar, task.language[45:90], (4, 28), FONT, 0.38, WHITE, 1, cv2.LINE_AA)
            frames.append(np.vstack([bar, cv2.resize(f, (320, 320))]))
        tiles.append(frames)
        print(f"task {t} episode {ep}: target {r['target_first']}, grasped {r['first_grasp']}", flush=True)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(a.out, fps=10, macro_block_size=1) as w:
        for i in range(max(map(len, tiles))):
            fs = [v[min(i, len(v) - 1)] for v in tiles]
            w.append_data(np.vstack([np.hstack(fs[j:j + 3]) for j in range(0, len(fs), 3)]))


if __name__ == "__main__":
    main()
