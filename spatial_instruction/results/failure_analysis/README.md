# Failure Types with the Object-Name Prompt (Classified by Watching Videos)

Scope: the 145 episodes that failed with the object-name prompt in the two-object side-by-side scene (job 3155162, out of 500 episodes).
Method: from each video, 7 frames out of steps 0–279 were viewed and classified; ambiguous cases were re-examined with 14 enlarged frames at 20-step intervals.
No simulator state was recorded, so this is an **approximate classification judged by Claude from the videos alone**. Video resolution is 224px.

## Classification criteria

| Label | Meaning |
|---|---|
| DL | Lifted the distractor (cases where it was carried all the way to the basket are marked `distractor_to_basket=yes`) |
| DR | Placed the distractor between the fingers and tried to grasp it but could not lift it (only tilted it) |
| TL | Lifted the target but could not get it into the basket (dropped it, timed out, caught on the basket rim) |
| TR | Moved toward the target but could not lift it (hovered above it, knocked it over) |
| U | Cannot tell (mostly a tall object fell over, so it is unclear which one was being targeted) |

"Picked a different object" = DL + DR.

## Results

| | Failures | DL | DR | TL | TR | U |
|---|---|---|---|---|---|---|
| All | 145 | 54 (47 to the basket) | 17 | 27 | 40 | 7 |
| Target on left | 100 | 50 | 17 | 12 | 15 | 6 |
| Target on right | 45 | 4 | 0 | 15 | 25 | 1 |

- Picked a different object (DL+DR): 71 of 145 (49%). Counting only clear lifts (DL): 54 (37%).
- 67 of the 71 occurred when the target was on the left, i.e., the robot picked the distractor on the right.

Tasks where picking a different object is concentrated:

| task | Target side | Target → object actually picked | Failures | DL+DR |
|---|---|---|---|---|
| 3 | Left | chocolate pudding → orange juice | 23 | 21 (DL 17) |
| 5 | Left | ketchup → bbq sauce | 25 | 25 (DL 12) |
| 6 | Left | milk → cream cheese | 25 | 18 (DL 18), U 5 |
| 8 | Right | salad dressing → ketchup | 3 | 3 (DL 3) |
| 2 | Left | butter → tomato sauce | 14 | 3 (DL 3) |
| 4 | Right | cream cheese → alphabet soup | 12 | 1 (DL 1) |

Failures in the remaining task/side cells are mostly cases where the robot went toward the target but could not grasp it (TR/TL).

Of the 37 position-prompt comparison video pairs, 16 are cases where the object-name prompt picked a different object (ketchup on the left: 14, salad dressing on the right: 2).
They are marked in the `object_failure_label` column of `outputs/prompt_pair_videos/index.csv`.

## Files

- `object_prompt_failure_labels.csv`: labels for all 145 failures, notes, whether the position prompt succeeded in the same scene, and the original video paths.
- `wrong_object/DL_lifted_distractor/` (54 files), `wrong_object/DR_reached_distractor/` (17 files): original copies of the object-name-prompt videos (not included in this repository).
  Filename format: `{target side}_t{task}_{target}_picks_{distractor}_ep{number}_seed{seed}[_to_basket].mp4`.

## Limitations

- This is a judgment made from the videos alone, so the boundary between DR and TR may be wrong. Of the 15 episodes first judged DR, zooming in showed that 12 were hovering over the target (TR) and 3 could not be decided (U), so they were corrected.
- DL (especially the 47 cases carried to the basket) is relatively certain, because the distractor disappears from the floor and is seen moving to the basket.
- For exact figures, the runs would need to be repeated while recording the simulator state (object and gripper positions).
