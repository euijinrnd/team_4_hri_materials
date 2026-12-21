# Per-Task Comparison Videos (Object-Name Prompt Failed, Position Prompt Succeeded)

π0.5-LIBERO, LIBERO-Object two-object side-by-side scenes. Each video places side by side the rollouts of the two prompts from the same initial scene (seed).
Left panel = object-name prompt `pick up the {object} and place it in the basket`,
Right panel = position prompt `pick up the {left|right} object and place it in the basket`.
The side that finishes first freezes on its last frame (10 fps, 28 s). Left and right refer to the camera image the policy sees.

One video was picked for each of the 8 tasks that have cases where the object-name prompt failed and the position prompt succeeded (37 cases in total). Tasks 0 (alphabet soup) and 1 (bbq sauce) have no such cases.

| File | Target side | Distractor | What happened with the object-name prompt | Position-prompt success step |
|---|---|---|---|---|
| task02_butter_right_seed202005.mp4 | Right | tomato sauce | Grasped and released the target, then lifted the distractor and moved it toward the basket | 198 |
| task03_chocolate_pudding_right_seed203004.mp4 | Right | orange juice | Lifted the target but could not get it into the basket | 153 |
| task04_cream_cheese_left_seed104018.mp4 | Left | alphabet soup | Hovered over the target without grasping it | 268 |
| task05_ketchup_left_seed105001.mp4 | Left | bbq sauce | **Lifted the distractor and carried it to the basket** | 125 |
| task06_milk_right_seed206000.mp4 | Right | cream cheese | Lifted the target late and timed out | 119 |
| task07_orange_juice_right_seed207012.mp4 | Right | butter | Lifted the target, then dropped it | 218 |
| task08_salad_dressing_right_seed208002.mp4 | Right | ketchup | **Lifted the distractor and carried it to the basket** | 127 |
| task09_tomato_sauce_right_seed209009.mp4 | Right | milk | Knocked the target over and could not grasp it | 136 |

Selection criteria:
- Tasks 5 and 8: the earliest episode number among the cases where the distractor was carried to the basket.
- Other tasks: the earliest episode number on the side (left or right) that has more such cases.

"What happened with the object-name prompt" was judged by watching the videos (see `outputs/failure_types/`).
