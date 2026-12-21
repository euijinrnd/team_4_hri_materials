# π0.5-LIBERO on LIBERO-Object: Two-Object Scenes and Prompt Comparison

We evaluated π0.5-LIBERO (`gs://openpi-assets/checkpoints/pi05_libero`, openpi `215abfb`) on the 10 LIBERO-Object tasks.
We compared the original scene (5 objects) with a modified scene that has only two objects placed side by side, and we also compared changing the prompt from the object name to the position (left/right).
Every episode uses a fixed seed for its initial state (`100000 + 1000*task + ep`; `200000 + ...` for the right-side placement), and results are reported as-is, without tuning.

## Key results

| Condition | Episodes | Success rate (95% CI) |
|---|---|---|
| Original scene (5 objects + basket), object-name prompt | 500 | 98.8% (97.4–99.4) |
| Two objects side by side, object-name prompt | 500 | 71.0% (66.9–74.8) |
| ├ target on the image left | 250 | 60.0% (53.8–65.9) |
| └ target on the image right | 250 | 82.0% (76.8–86.3) |
| Two objects side by side, position prompt | 500 | 41.4% (37.2–45.8) |
| ├ target on the left | 250 | 29.2% (23.9–35.1) |
| └ target on the right | 250 | 53.6% (47.4–59.7) |

- 10 tasks (task 0–9), 50 episodes per task (25 left + 25 right).
- Of the 145 failures with the object-name prompt in the two-object setting, 71 (49%) picked the distractor instead of the target, and 67 of those occurred when the target was on the left.
  This classification is an approximate judgment made by watching the videos (`results/failure_analysis/README.md`).
- There are 37 cases where the object-name prompt failed and the position prompt succeeded. One comparison video for each of 8 tasks is in `videos/paired_videos_by_task/`.

Per-task tables and interpretation are in `results/RESULTS.md`; the per-task comparison of the two prompts is in `results/compare_object_vs_position.md`.

## Folder layout

```
spatial_instruction/
├── README.md
├── code/
│   ├── run_libero_object.sbatch     # Original LIBERO-Object evaluation (server + client, 1 GPU job)
│   ├── run_custom_eval.sbatch       # Evaluation on custom BDDL (two-object scenes, seeded original-scene control)
│   ├── run_sbs_eval.sbatch          # Side-by-side evaluation, supports prompt templates
│   ├── env.sh                       # Cache-path environment variables (absolute paths; edit for your environment)
│   ├── scripts/
│   │   ├── make_2obj_bddl.py        # LIBERO-Object -> two-object BDDL
│   │   ├── make_2obj_sbs_bddl.py    # Two-object -> side-by-side BDDL (target_left / target_right)
│   │   ├── eval_libero_custom.py    # Fixed-seed evaluation client (supports --prompt-template)
│   │   ├── run_sbs_clients.sh       # Launches parallel clients for the side-by-side setup
│   │   ├── summarize_results.py     # results_*.jsonl -> summary.md
│   │   ├── compare_prompts.py       # Comparison table: object-name vs position prompt
│   │   ├── make_prompt_pair_videos.py  # Builds videos that place the two prompts' rollouts side by side
│   │   └── probe_egl.py             # Finds available EGL devices
│   └── custom_tasks/
│       ├── libero_object_2obj/                  # 10 two-object BDDL files
│       └── libero_object_2obj_sbs/{target_left,target_right}/   # 20 side-by-side BDDL files
├── results/
│   ├── RESULTS.md                   # Results summary
│   ├── compare_object_vs_position.md
│   ├── runs/                        # Per-run summary.md + per-episode results_*.jsonl
│   │   ├── libero_object_orig_seeded_3155163/       # Original scene, 500 ep
│   │   ├── libero_object_2obj_sbs_3155162/          # Side by side, object-name prompt, 500 ep
│   │   ├── sbs_posprompt_left_3156842/              # Side by side, position prompt, target on left, 250 ep
│   │   ├── sbs_posprompt_right_3156815/             # Side by side, position prompt, target on right, 250 ep
│   │   └── libero_object_2obj_3155162/              # Two objects in the original random regions, partial run (tasks 0–4, 76 ep, stopped)
│   ├── failure_analysis/
│   │   ├── README.md                # Failure-type criteria, results, and limitations
│   │   ├── object_prompt_failure_labels.csv   # Labels for the 145 failures
│   │   └── prompt_pair_index.csv    # List of the 37 pairs: object-name failure, position success
│   └── figures/                     # Scene previews, failure samples
└── videos/paired_videos_by_task/    # 8 per-task comparison videos + README (left: object name, right: position prompt)
```

## How to reproduce

The environment (openpi, the LIBERO virtual environment, and the checkpoint) must be set up separately; it is not included in this folder. The code assumes paths under `HRI_ROOT=/home/euijinrnd/workspace/hri-course`, so to run it elsewhere, change the paths in `code/env.sh` and the sbatch files.

```bash
# 1) Generate BDDL (generated files are already in code/custom_tasks)
python3 scripts/make_2obj_bddl.py <libero_object bddl dir> custom_tasks/libero_object_2obj
python3 scripts/make_2obj_sbs_bddl.py custom_tasks/libero_object_2obj custom_tasks/libero_object_2obj_sbs

# 2) Original-scene control (seeded)
BDDL_DIR=<libero_object bddl dir> NAME=libero_object_orig_seeded NTRIALS=50 sbatch run_custom_eval.sbatch

# 3) Side by side, object-name prompt (25 trials each for target_left/right)
NAME=libero_object_2obj_sbs NTRIALS=25 sbatch run_sbs_eval.sbatch

# 4) Side by side, position prompt
NAME=sbs_posprompt_left SIDES="target_left" NTRIALS=25 \
  PROMPT_TEMPLATE="pick up the {side} object and place it in the basket" sbatch run_sbs_eval.sbatch

# 5) Comparison table
python3 scripts/compare_prompts.py --object outputs/libero_object_2obj_sbs_<jobid> \
  --position outputs/sbs_posprompt_left_<jobid> outputs/sbs_posprompt_right_<jobid> --out compare.md
```
(The folders under `results/runs/` hold the `results_*.jsonl` files, so they can be passed as-is to `--object`/`--position`.)

## Notes

- Per-episode rollout videos (other than the comparison videos), initial-state `.npy` files, and server/client logs are left out because of their size. The originals are in `outputs/<run>/`, and the initial states can be regenerated from the seeds.
- Success means the target object ended up in the basket. The evaluation code does not distinguish whether a failure was due to "picking a different object" or "failing to grasp," and the failure-type classification is a judgment made by watching the videos.
- Scripts for environment setup (policy server, simulator, checkpoint download and verification such as `fetch_ckpt.py`) are excluded from this folder.
