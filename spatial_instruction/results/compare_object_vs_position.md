# Object-name vs position prompt — LIBERO-Object 2-object side-by-side

Example prompts:

- **object-name prompt**: left → `pick up the alphabet soup and place it in the basket`, right → `pick up the alphabet soup and place it in the basket`
- **position prompt**: left → `pick up the left object and place it in the basket`, right → `pick up the right object and place it in the basket`

## Overall (success, 95% Wilson CI)

| | object-name prompt | position prompt |
|---|---|---|
| all | 355/500 = 71.0% (66.9–74.8) | 207/500 = 41.4% (37.2–45.8) |
| target on image-left | 150/250 = 60.0% (53.8–65.9) | 73/250 = 29.2% (23.9–35.1) |
| target on image-right | 205/250 = 82.0% (76.8–86.3) | 134/250 = 53.6% (47.4–59.7) |
| A-trained targets, left | 38/125 = 30.4% (23.0–38.9) | 27/125 = 21.6% (15.3–29.6) |
| A-trained targets, right | 104/125 = 83.2% (75.7–88.7) | 72/125 = 57.6% (48.8–65.9) |
| B-trained targets, left | 112/125 = 89.6% (83.0–93.8) | 46/125 = 36.8% (28.9–45.5) |
| B-trained targets, right | 101/125 = 80.8% (73.0–86.7) | 62/125 = 49.6% (41.0–58.2) |

## Per task (successes / 25 per side)

| id | target object | orig. loc | object-name prompt L | object-name prompt R | position prompt L | position prompt R |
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

orig. loc: where the target sat in the original LIBERO-Object scenes — A = right-back (x=-0.12, y=-0.24), B = center-front (x=+0.05, y=-0.10).
