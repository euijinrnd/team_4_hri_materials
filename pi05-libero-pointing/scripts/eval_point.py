"""LIBERO eval for pi05_libero with optional pointing-hand overlay and/or pointing->attention-bias.

Conditions:
  baseline       : unmodified (matches openpi examples/libero/main.py)
  finger         : a human hand+forearm pointing at the target is drawn on the base-camera image
  weight         : clean image, server adds attention-logit bias (alpha) on image tokens around the target
  finger_weight  : both
  spotlight      : everything outside a small disc around the target is dimmed
  crop           : a zoomed crop around the target is sent in the unused third camera slot
Components can be joined with "_", e.g. finger_spotlight or finger_crop.

Target = subject of the first not-yet-satisfied BDDL goal predicate (e.g. On(bowl, plate) -> bowl), projected
with the agentview camera into the exact 224x224 image the model sees (oracle pointing).

Per episode we log a JSON line with success, which objects were grasped, object displacements, and the
predicates satisfied at the end, for automated wrong-object failure detection.
"""

import collections
import dataclasses
import json
import logging
import math
import pathlib
import time

import cv2
import imageio
import numpy as np
import tyro
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _wcp
from robosuite.utils import camera_utils

DUMMY = [0.0] * 6 + [-1.0]
RES = 256
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8000
    suite: str = "libero_spatial"
    task_ids: str = "all"  # e.g. "0,3,5" or "all"
    trials: int = 50
    trial_start: int = 0
    condition: str = "baseline"  # components joined by "_": finger, weight, spotlight, crop
    alpha: float = 2.0
    sigma: float = 1.5
    out: str = "outputs/main"
    tag: str = ""  # appended to condition name for output dir
    save_video: str = "all"  # all | fail | none
    seed: int = 7
    replan_steps: int = 5
    num_steps_wait: int = 10
    hand_style: str = "cartoon"  # cartoon | real (needs assets/hand, see assets/hand/README.md)
    hand_len: float = 40.0  # real hand: wrist->fingertip length in pixels of the 224 image
    crop_inset: bool = False  # video only: paste the crop the model sees into the top-right corner
    crop_size: int = 80  # px of the 256 render around the target, zoomed to 224 (~3x)
    spot_radius: float = 18.0  # px (224 image) kept at full brightness around the target
    spot_dim: float = 0.45  # brightness multiplier outside the spotlight


# ----------------------------------------------------------------------------------------------- pointing hand
SKIN, SKIN_D, SLEEVE, SLEEVE_D = (226, 178, 146), (150, 100, 75), (40, 70, 160), (20, 35, 90)


def _pt(p):
    return tuple(int(round(v * 4)) for v in p)  # 2-bit subpixel for cv2 shift=2


def draw_pointing_hand(img, tip, direction, scale=1.0):
    """Draw a stylised human hand with extended index finger whose fingertip is at `tip` (x, y) and which
    points along unit vector `direction` (from wrist to tip). The forearm extends to the image border."""
    img = img.copy()
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d) + 1e-9
    n = np.array([-d[1], d[0]])
    tip = np.asarray(tip, float)
    s = scale
    finger_len, finger_w = 26 * s, 7 * s
    knuckle = tip - d * finger_len  # base of index finger
    palm_c = knuckle - d * 11 * s + n * 4 * s
    wrist = palm_c - d * 14 * s
    sh = 2
    # forearm (sleeve) to border
    far = wrist - d * 400
    for col, w in ((SLEEVE_D, 22 * s), (SLEEVE, 19 * s)):
        cv2.line(img, _pt(wrist - d * 4 * s), _pt(far), col, int(w), cv2.LINE_AA, sh)
    # palm
    palm_poly = np.array(
        [knuckle + n * 4 * s, knuckle - n * 4 * s - d * 2 * s, knuckle - n * 6 * s - d * 18 * s,
         wrist - n * 7 * s, wrist + n * 9 * s, palm_c + n * 12 * s, knuckle + n * 10 * s]
    )
    cv2.fillPoly(img, [np.round(palm_poly * 4).astype(np.int32)], SKIN, cv2.LINE_AA, sh)
    cv2.polylines(img, [np.round(palm_poly * 4).astype(np.int32)], True, SKIN_D, 1, cv2.LINE_AA, sh)
    # curled fingers (middle, ring, pinky) as knuckle bumps
    for i, off in enumerate((7.5, 12.5, 17)):
        c = knuckle + n * off * s - d * (1 + i * 1.5) * s
        cv2.circle(img, _pt(c), int(4 * s * 4), SKIN, -1, cv2.LINE_AA, sh)
        cv2.circle(img, _pt(c), int(4 * s * 4), SKIN_D, 1, cv2.LINE_AA, sh)
    # thumb, tucked along the other side
    th0, th1 = knuckle - n * 6 * s - d * 14 * s, knuckle - n * 7 * s - d * 3 * s
    cv2.line(img, _pt(th0), _pt(th1), SKIN_D, int(7 * s) + 2, cv2.LINE_AA, sh)
    cv2.line(img, _pt(th0), _pt(th1), SKIN, int(7 * s), cv2.LINE_AA, sh)
    # index finger (outline then fill), rounded tip
    cv2.line(img, _pt(knuckle), _pt(tip), SKIN_D, int(finger_w) + 2, cv2.LINE_AA, sh)
    cv2.line(img, _pt(knuckle), _pt(tip), SKIN, int(finger_w), cv2.LINE_AA, sh)
    # nail
    cv2.circle(img, _pt(tip - d * 3 * s + n * 0.5 * s), int(2.2 * s * 4), (240, 210, 200), -1, cv2.LINE_AA, sh)
    return img


_REAL = {}


def _load_real_hand():
    if not _REAL:
        d = pathlib.Path(__file__).resolve().parents[1] / "assets" / "hand"
        if not (d / "hand_rgba.png").exists():
            raise FileNotFoundError(f"--hand-style real needs {d}/hand_rgba.png; see {d}/README.md")
        im = cv2.imread(str(d / "hand_rgba.png"), cv2.IMREAD_UNCHANGED)  # BGRA
        meta = json.loads((d / "hand_meta.json").read_text())
        _REAL.update(rgba=np.concatenate([im[..., 2::-1], im[..., 3:]], -1), tip=np.array(meta["tip"]),
                     wrist=np.array(meta["wrist"]))
    return _REAL


def draw_real_hand(img, tip, direction, hand_len=40.0):
    """Composite a photographed human arm+hand so its index fingertip sits at `tip` and the
    finger points along `direction`."""
    R = _load_real_hand()
    src_tip, src_wrist = R["tip"], R["wrist"]
    v = src_tip - src_wrist
    s = hand_len / np.linalg.norm(v)
    small = cv2.resize(R["rgba"], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    st, sw = src_tip * s, src_wrist * s
    ang = math.degrees(math.atan2(direction[1], direction[0]) - math.atan2(v[1], v[0]))
    M = cv2.getRotationMatrix2D((float(st[0]), float(st[1])), -ang, 1.0)  # rotate about fingertip
    M[:, 2] += np.asarray(tip, float) - st
    H, W = img.shape[:2]
    warped = cv2.warpAffine(small, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    a = warped[..., 3:].astype(np.float32) / 255.0
    return (img.astype(np.float32) * (1 - a) + warped[..., :3].astype(np.float32) * a).astype(np.uint8)


def pointing_geometry(uv, size=224, gap=7.0):
    """Hand comes from the camera side (bottom edge, like a person standing next to the camera), angled
    slightly outward so it does not cover the robot."""
    uv = np.asarray(uv, float)
    origin = np.array([size * 0.5 + 1.6 * (uv[0] - size * 0.5), size * 1.4])
    d = uv - origin
    d /= np.linalg.norm(d)
    return uv - d * gap, d


# ----------------------------------------------------------------------------------------------- scene helpers
def quat2axisangle(quat):
    quat = quat.copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def project_to_model_image(env, xyz, size=224):
    """World point -> (x, y) pixel in the flipped, resized 224 image the model sees."""
    sim = env.env.sim
    M = camera_utils.get_camera_transform_matrix(sim, "agentview", RES, RES)
    rc = camera_utils.project_points_from_world_to_camera(np.asarray(xyz)[None], M, RES, RES)[0]  # (row, col)
    # robosuite's projection is already in the vertically-flipped (OpenGL) image convention, so the 180-degree
    # rotation used by openpi's preprocessing only flips columns here (verified visually).
    row, col = rc[0], RES - 1 - rc[1]
    return np.array([col, row], float) * size / RES


def goal_info(env):
    e = env.env
    goals = e.parsed_problem["goal_state"]
    sat = [bool(e._eval_predicate(g)) for g in goals]
    return goals, sat


def point_target_name(env):
    goals, sat = goal_info(env)
    for g, s in zip(goals, sat):
        if not s:
            return g[1]
    return goals[-1][1]


def obj_pos(env, name):
    return np.array(env.env.object_states_dict[name].get_geom_state()["pos"], float)


def point_pos(env, name):
    """Where to point: object root (usually its base) raised 2 cm so the fingertip lands on the body."""
    return obj_pos(env, name) + np.array([0.0, 0.0, 0.02])


def grasped_objects(env):
    e = env.env
    g = e.robots[0].gripper
    out = []
    for name, obj in e.objects_dict.items():
        try:
            if e._check_grasp(gripper=g, object_geoms=obj):
                out.append(name)
        except Exception:
            pass
    return out


def contacted_objects(env):
    """Objects touching either gripper finger pad (looser than a grasp)."""
    e = env.env
    sim = e.sim
    g = e.robots[0].gripper
    finger_geoms = set()
    for k in ("left_fingerpad", "right_fingerpad", "left_finger", "right_finger"):
        finger_geoms |= set(g.important_geoms.get(k, []))
    fid = {sim.model.geom_name2id(x) for x in finger_geoms if x in sim.model.geom_names}
    geom2obj = {}
    for name, obj in e.objects_dict.items():
        for gn in obj.contact_geoms:
            if gn in sim.model.geom_names:
                geom2obj[sim.model.geom_name2id(gn)] = name
    out = set()
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        if c.geom1 in fid and c.geom2 in geom2obj:
            out.add(geom2obj[c.geom2])
        elif c.geom2 in fid and c.geom1 in geom2obj:
            out.add(geom2obj[c.geom1])
    return sorted(out)


# ----------------------------------------------------------------------------------------------- main loop
def run(args: Args):
    np.random.seed(args.seed)
    if "finger" in args.condition.split("_") and args.hand_style == "real":
        _load_real_hand()  # fail early if the image is missing
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = range(suite.n_tasks) if args.task_ids == "all" else [int(x) for x in args.task_ids.split(",")]
    cond = args.condition + args.tag
    parts = set(args.condition.split("_"))  # e.g. finger_weight, finger_spotlight, finger_crop, spotlight
    use_finger = "finger" in parts
    use_weight = "weight" in parts
    use_spot = "spotlight" in parts
    use_crop = "crop" in parts
    outdir = pathlib.Path(args.out) / args.suite / cond
    (outdir / "videos").mkdir(parents=True, exist_ok=True)
    client = _wcp.WebsocketClientPolicy(args.host, args.port)
    max_steps = MAX_STEPS[args.suite]

    for task_id in task_ids:
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RES, camera_widths=RES)
        env.seed(args.seed)
        desc = task.language
        log_path = outdir / f"task{task_id:02d}.jsonl"
        done_eps = set()
        if log_path.exists():
            # episodes that ended in an exception (e.g. a dropped server connection) are run again
            recs = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
            done_eps = {r["episode"] for r in recs if not r["error"]}

        for ep in range(args.trial_start, args.trial_start + args.trials):
            if ep in done_eps:
                continue
            t0 = time.time()
            env.reset()
            obs = env.set_init_state(init_states[ep])
            plan = collections.deque()
            frames, t, done = [], 0, False
            ever_grasped, ever_contact = collections.Counter(), collections.Counter()
            first_grasp = None
            names = list(env.env.objects_dict.keys())
            p0 = None
            err = None
            while t < max_steps + args.num_steps_wait:
                try:
                    if t < args.num_steps_wait:
                        obs, _, done, _ = env.step(DUMMY)
                        t += 1
                        if t == args.num_steps_wait:
                            p0 = {n: obj_pos(env, n) for n in names}
                        continue
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                    wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
                    target = point_target_name(env)
                    uv = project_to_model_image(env, point_pos(env, target))
                    raw = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    if use_crop:
                        c = np.round(uv * RES / 224).astype(int)
                        h = args.crop_size // 2
                        pad = np.pad(raw, ((h, h), (h, h), (0, 0)), mode="edge")
                        crop = pad[c[1]:c[1] + 2 * h, c[0]:c[0] + 2 * h]
                        crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_CUBIC)
                    if use_spot:
                        yy, xx = np.mgrid[:224, :224]
                        dd = np.sqrt((xx - uv[0]) ** 2 + (yy - uv[1]) ** 2)
                        keep = np.clip(1 - (dd - args.spot_radius) / 12.0, 0, 1)[..., None]
                        img = (img * (args.spot_dim + (1 - args.spot_dim) * keep)).astype(np.uint8)
                    if use_finger:
                        tip, d = pointing_geometry(uv)
                        if args.hand_style == "real":
                            img = draw_real_hand(img, tip, d, args.hand_len)
                        else:
                            img = draw_pointing_hand(img, tip, d)
                    if use_crop and args.crop_inset:
                        vis = img.copy()
                        ins = cv2.resize(crop, (84, 84), interpolation=cv2.INTER_AREA)
                        vis[2:88, 136:222] = (255, 255, 0)
                        vis[3:87, 137:221] = ins
                        frames.append(vis)
                    else:
                        frames.append(img)
                    if not plan:
                        el = {
                            "observation/image": img,
                            "observation/wrist_image": wimg,
                            "observation/state": np.concatenate(
                                (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                            ),
                            "prompt": str(desc),
                        }
                        if use_crop:
                            el["point_crop"] = crop
                        if use_weight:
                            el["point_uv"] = uv.astype(np.float32)
                            el["point_alpha"] = np.float32(args.alpha)
                            el["point_sigma"] = np.float32(args.sigma)
                        plan.extend(client.infer(el)["actions"][: args.replan_steps])
                    obs, _, done, _ = env.step(plan.popleft().tolist())
                    if t % 2 == 0:
                        gr = grasped_objects(env)
                        for n in gr:
                            ever_grasped[n] += 1
                            if first_grasp is None:
                                first_grasp = n
                        for n in contacted_objects(env):
                            ever_contact[n] += 1
                    if done:
                        break
                    t += 1
                except Exception as e:  # noqa: BLE001
                    logging.exception("episode error")
                    err = repr(e)
                    break

            goals, sat = goal_info(env)
            disp = {n: float(np.linalg.norm(obj_pos(env, n) - p0[n])) for n in names} if p0 else {}
            goal_objs = sorted({x for g in goals for x in g[1:]})
            rec = dict(
                suite=args.suite, task_id=task_id, task=desc, condition=cond, episode=ep, success=bool(done),
                steps=t, goals=[list(g) for g in goals], goals_satisfied=sat, goal_objects=goal_objs,
                target_first=goals[0][1], first_grasp=first_grasp, grasped=dict(ever_grasped),
                contacted=dict(ever_contact), displacement=disp, alpha=args.alpha if use_weight else 0.0,
                sigma=args.sigma, error=err, wall_s=round(time.time() - t0, 1),
            )
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if args.save_video == "all" or (args.save_video == "fail" and not done):
                seg = f"task{task_id:02d}_ep{ep:02d}_{'success' if done else 'failure'}.mp4"
                imageio.mimwrite(outdir / "videos" / seg, frames, fps=10)
            logging.info(f"[{cond}] {args.suite} t{task_id} ep{ep} success={done} first_grasp={first_grasp} "
                         f"({rec['wall_s']}s)")
        env.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(tyro.cli(Args))
