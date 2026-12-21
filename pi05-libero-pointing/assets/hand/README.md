# Real hand image (not included)

The `finger_real` runs used a photographed arm and hand, cut out by hand from one frame of the EgoDex dataset
(`part4/point_and_click_remote/1122.mp4`, frame 24). We do not redistribute it. The drawn hand (`--hand-style cartoon`)
needs no files.

To run `--hand-style real`, put two files here:

- `hand_rgba.png`: arm and pointing hand on a transparent background (RGBA)
- `hand_meta.json`: pixel positions `[x, y]` of the index fingertip and the wrist, e.g. `{"tip": [34, 12], "wrist": [261.5, 217.1]}`

A different image will not reproduce our `finger_real` numbers exactly.
