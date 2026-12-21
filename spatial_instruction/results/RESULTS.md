# π0.5-LIBERO on LIBERO-Object variants — results (2026-12-09)

Checkpoint `gs://openpi-assets/checkpoints/pi05_libero` (config `pi05_libero`), upstream policy loop (replan 5, max 280 steps).
Init states: seeded `env.reset()` (100000+1000*task+ep; right side 200000+...). Reported as-is, no tuning.

| condition | episodes | success | 95% CI |
|---|---|---|---|
| Original scene (target + 5 others + basket), seeded inits | 500 | 98.8% | 97.4–99.4 |
| 2 objects, side by side (target + 1 distractor + basket) | 500 | 71.0% | 66.9–74.8 |
| ├ target on image-left | 250 | 60.0% | 53.8–65.9 |
| └ target on image-right | 250 | 82.0% | 76.8–86.3 |
| (2 objects, original random regions — PARTIAL, tasks 0–4 only, stopped) | 76 | 94.7% | 87.2–97.9 |

By where the target sat in the original LIBERO-Object training scenes:

| original target location | target left | target right |
|---|---|---|
| A: right-back (alphabet soup, butter, chocolate pudding, ketchup, milk) | 38/125 = 30.4% | 104/125 = 83.2% |
| B: center-front (bbq sauce, cream cheese, orange juice, salad dressing, tomato sauce) | 112/125 = 89.6% | 101/125 = 80.8% |

Failure inspection (8 hand-checked samples from the worst cells): 4 picked/placed the distractor, 1 touched the distractor first
then grasped the target but timed out, 3 knocked over / failed to grasp the target.

Files: `outputs/libero_object_2obj_sbs_3155162/{summary.md,results_*.jsonl,videos/,failure_samples.png}`,
`outputs/libero_object_orig_seeded_3155163/summary.md`, scene previews in `custom_tasks/`.

## Object-name prompt vs position prompt (same side-by-side scenes)

Position prompt: `pick up the left object and place it in the basket` / `... the right object ...` (no object name).
Same BDDLs and init seeds as the object-name run (init states identical; left-side files differ by ≤1.1e-16 float noise).
Success = target object in basket; a failure may be the wrong object picked or a failed grasp (not separated).
Jobs: object 3155162, position right 3156815, position left 3156842.

| | object-name prompt | position prompt |
|---|---|---|
| all | 355/500 = 71.0% (66.9–74.8) | 207/500 = 41.4% (37.2–45.8) |
| target on image-left | 150/250 = 60.0% (53.8–65.9) | 73/250 = 29.2% (23.9–35.1) |
| target on image-right | 205/250 = 82.0% (76.8–86.3) | 134/250 = 53.6% (47.4–59.7) |
| A-trained targets, left | 38/125 = 30.4% | 27/125 = 21.6% |
| A-trained targets, right | 104/125 = 83.2% | 72/125 = 57.6% |
| B-trained targets, left | 112/125 = 89.6% | 46/125 = 36.8% |
| B-trained targets, right | 101/125 = 80.8% | 62/125 = 49.6% |

| id | target object | orig. loc | object L | object R | position L | position R |
|---|---|---|---|---|---|---|
| 0 | alphabet soup | A | 25/25 | 19/25 | 6/25 | 0/25 |
| 1 | bbq sauce | B | 25/25 | 25/25 | 0/25 | 11/25 |
| 2 | butter | A | 11/25 | 20/25 | 6/25 | 19/25 |
| 3 | chocolate pudding | A | 2/25 | 24/25 | 0/25 | 21/25 |
| 4 | cream cheese | B | 18/25 | 13/25 | 16/25 | 6/25 |
| 5 | ketchup | A | 0/25 | 21/25 | 14/25 | 8/25 |
| 6 | milk | A | 0/25 | 20/25 | 1/25 | 24/25 |
| 7 | orange juice | B | 24/25 | 23/25 | 1/25 | 25/25 |
| 8 | salad dressing | B | 23/25 | 22/25 | 20/25 | 10/25 |
| 9 | tomato sauce | B | 22/25 | 18/25 | 9/25 | 10/25 |

Full table: `outputs/compare_object_vs_position.md` (`scripts/compare_prompts.py`).

# LIBERO-Object 2-object side-by-side (25 trials/side/task)

| id | task | success | rate | mean steps (succ) | errors |
|---|---|---|---|---|---|
| 0 | pick up the alphabet soup and place it in the basket | 44/50 | 88.0% | 156 | 0 |
| 1 | pick up the bbq sauce and place it in the basket | 50/50 | 100.0% | 137 | 0 |
| 2 | pick up the butter and place it in the basket | 31/50 | 62.0% | 183 | 0 |
| 3 | pick up the chocolate pudding and place it in the basket | 26/50 | 52.0% | 209 | 0 |
| 4 | pick up the cream cheese and place it in the basket | 31/50 | 62.0% | 187 | 0 |
| 5 | pick up the ketchup and place it in the basket | 21/50 | 42.0% | 156 | 0 |
| 6 | pick up the milk and place it in the basket | 20/50 | 40.0% | 156 | 0 |
| 7 | pick up the orange juice and place it in the basket | 47/50 | 94.0% | 161 | 0 |
| 8 | pick up the salad dressing and place it in the basket | 45/50 | 90.0% | 135 | 0 |
| 9 | pick up the tomato sauce and place it in the basket | 40/50 | 80.0% | 205 | 0 |

**Overall: 355/500 = 71.0%** (Wilson 95% CI 66.9–74.8%)

| variant | success | rate | 95% CI |
|---|---|---|---|
| target_left | 150/250 | 60.0% | 53.8–65.9% |
| target_right | 205/250 | 82.0% | 76.8–86.3% |

| id | task | target_left | target_right |
|---|---|---|---|
| 0 | pick up the alphabet soup and place it in the basket | 25/25 | 19/25 |
| 1 | pick up the bbq sauce and place it in the basket | 25/25 | 25/25 |
| 2 | pick up the butter and place it in the basket | 11/25 | 20/25 |
| 3 | pick up the chocolate pudding and place it in the basket | 2/25 | 24/25 |
| 4 | pick up the cream cheese and place it in the basket | 18/25 | 13/25 |
| 5 | pick up the ketchup and place it in the basket | 0/25 | 21/25 |
| 6 | pick up the milk and place it in the basket | 0/25 | 20/25 |
| 7 | pick up the orange juice and place it in the basket | 24/25 | 23/25 |
| 8 | pick up the salad dressing and place it in the basket | 23/25 | 22/25 |
| 9 | pick up the tomato sauce and place it in the basket | 22/25 | 18/25 |

# libero_object_orig_seeded (job 3155163, 50 trials/task)

| id | task | success | rate | mean steps (succ) | errors |
|---|---|---|---|---|---|
| 0 | pick up the alphabet soup and place it in the basket | 48/50 | 96.0% | 152 | 0 |
| 1 | pick up the bbq sauce and place it in the basket | 49/50 | 98.0% | 138 | 0 |
| 2 | pick up the butter and place it in the basket | 50/50 | 100.0% | 155 | 0 |
| 3 | pick up the chocolate pudding and place it in the basket | 50/50 | 100.0% | 161 | 0 |
| 4 | pick up the cream cheese and place it in the basket | 49/50 | 98.0% | 131 | 0 |
| 5 | pick up the ketchup and place it in the basket | 49/50 | 98.0% | 141 | 0 |
| 6 | pick up the milk and place it in the basket | 50/50 | 100.0% | 130 | 0 |
| 7 | pick up the orange juice and place it in the basket | 50/50 | 100.0% | 125 | 0 |
| 8 | pick up the salad dressing and place it in the basket | 50/50 | 100.0% | 120 | 0 |
| 9 | pick up the tomato sauce and place it in the basket | 49/50 | 98.0% | 131 | 0 |

**Overall: 494/500 = 98.8%** (Wilson 95% CI 97.4–99.4%)
