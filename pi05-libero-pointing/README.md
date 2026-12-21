# Does pointing help a VLA pick the right object?

We test whether visual pointing cues, added at inference time without any training, stop the π0.5-LIBERO policy from
manipulating the wrong object. We evaluate the public openpi checkpoint `pi05_libero` in the LIBERO simulator.

**Result:** no cue clearly improved success. On LIBERO-90, success was 28.6% without a cue and 29.9% with the best one
(difference +1.3 points, 95% interval -0.4 to +3.1).

`videos/baseline_wrong_object.mp4` shows six failures of the unmodified policy. Green marks where the target started and
red marks where the object it grasped first started. The rings do not move with the objects. The camera faces the robot,
so the "right" moka pot appears on the left of the image.

## Conditions

| Name in logs | What changes |
|---|---|
| `baseline` | Nothing |
| `finger` | A drawn hand pointing at the target is added to the main camera image |
| `finger_real` | Same, with a photographed hand |
| `weight_a1`, `weight_a2`, `weight_a4` | Clean image; attention to image patches around the target is raised by adding a Gaussian bias to the attention logits (peak 1, 2 or 4; width 1.5 patches) |
| `finger_weight_a2` | Drawn hand and attention bias of 2 |
| `spotlight` (pilot) | The image is dimmed except around the target |
| `crop` (pilot) | A zoomed view of the target is sent in the third camera slot, which LIBERO leaves unused |

Pilot names ending in `_real` or `_real_a2` combine a cue with the photographed hand.

The target location comes from the simulator: it is the subject of the first goal condition not yet satisfied. These
results therefore measure an ideal pointer, not one that has to find the object itself.

## Evaluation

- **Main:** 50 episodes per task on LIBERO-Spatial, Object, Goal and 10 (10 tasks each), and 20 per task on LIBERO-90
  (90 tasks). Every condition uses the same initial states.
- **Pilot:** 20 episodes on each of 12 LIBERO-90 tasks.
- **Wrong-object failure:** a failed episode in which the robot grasped an object that is not part of the goal. Grasps are
  read from simulator contacts, not judged from video.
- **Intervals:** 95% bootstrap over tasks, on episodes paired by initial state. They are not corrected for the number of
  comparisons.

## Results

Success rate (%), main evaluation:

| Condition | Spatial | Object | Goal | 10 | LIBERO-90 |
|---|---|---|---|---|---|
| `baseline` | 97.6 | 98.0 | 98.0 | 93.0 | 28.6 |
| `finger` | 96.4 | 97.8 | 98.0 | 92.0 | 26.6 |
| `finger_real` | 98.0 | 98.6 | 96.8 | 91.2 | 28.6 |
| `weight_a1` | 99.4 | 98.4 | 97.8 | 93.0 | 28.8 |
| `weight_a2` | 97.8 | 99.2 | 96.6 | 94.8 | 29.0 |
| `weight_a4` | 98.0 | 99.2 | 97.2 | 91.4 | 29.9 |
| `finger_weight_a2` | 97.2 | 98.2 | 97.8 | 92.0 | 27.5 |

LIBERO-90, change from baseline in percentage points (1,800 episodes per condition):

| Condition | Success | Wrong-object failures (baseline 33.4%) |
|---|---|---|
| `finger` | -2.0 [-4.6, +0.5] | +1.4 [-0.9, +3.7] |
| `finger_real` | +0.1 [-1.8, +1.9] | -2.9 [-5.5, -0.6] |
| `weight_a1` | +0.2 [-0.9, +1.3] | -0.7 [-2.5, +1.1] |
| `weight_a2` | +0.4 [-0.7, +1.5] | -1.3 [-2.8, +0.2] |
| `weight_a4` | +1.3 [-0.4, +3.1] | -1.4 [-3.7, +0.7] |
| `finger_weight_a2` | -1.1 [-3.0, +1.0] | -0.2 [-2.4, +1.9] |

Pilot on 12 tasks (240 episodes per condition):

| Condition | Success (baseline 12.9%) | Wrong-object failures (baseline 70.8%) |
|---|---|---|
| `spotlight` | 9.2% | 75.8% |
| `finger_spotlight_real` | 11.2% | 70.8% |
| `finger_weight_real_a2` | 16.2% | 65.8% |
| `crop` | 5.8% | 36.7% |
| `finger_crop_real` | 4.6% | 32.5% |

### What the results support

- Wrong-object failures are common on LIBERO-90 (33.4% of baseline episodes) and almost absent on the other four suites
  (at most 0.4%).
- The photographed hand slightly reduced wrong-object failures on LIBERO-90, but success did not change.
- The crop reduced wrong-object failures mainly because the robot more often grasped nothing: 123 of 240 episodes,
  against 29 for baseline. It did not make the robot choose better.

### Limits

- The 12 pilot tasks were chosen because the baseline often grasped the wrong object on them, and the same baseline
  episodes are the comparison. This can make a cue look better than it is.
- A few intervals on the other suites also exclude zero, for example `weight_a1` on Spatial. With this many comparisons,
  some will do so by chance.
- The policy samples its actions, so rerunning an episode from the same initial state can end differently. Single
  episodes and videos are illustrations, not evidence.
- 1,153 episodes in the main evaluation first ended in a dropped server connection. We discarded and reran them.
- We tested one checkpoint, in simulation, without fine-tuning on any cue.

## Contents

| Path | Contents |
|---|---|
| `scripts/` | Policy server, evaluation client, analysis and job launchers |
| `patches/` | Change to two openpi files that adds the attention bias |
| `jobs/` | Exact client arguments for every run |
| `released_logs/` | One JSON record per episode, 27,800 in total |
| `videos/baseline_wrong_object.mp4` | Six baseline failures, one from each of six tasks |
| `videos/samples/` | Unedited episode 0 of tasks 12 and 48 under five conditions |

## Recompute the tables

This needs only Python 3 and NumPy:

```bash
python scripts/analyze.py released_logs/main    # success and failure types, per suite and per task
python scripts/analyze.py released_logs/pilot
python scripts/compare.py                       # paired differences with intervals
```

## Rerun the evaluation

You need Linux, an NVIDIA GPU, and [uv](https://docs.astral.sh/uv/). We used 24 GB and 48 GB GPUs. Run everything from
this folder.

1. Get openpi at the commit we used and apply the patch:

   ```bash
   git clone https://github.com/Physical-Intelligence/openpi.git
   cd openpi
   git checkout 215abfb217dbac7d5f1273282331b9b1866c0479
   git submodule update --init --recursive
   git apply ../patches/openpi_attention_bias.patch
   ```

2. Create the server environment, then the separate Python 3.8 environment for LIBERO:

   ```bash
   GIT_LFS_SKIP_SMUDGE=1 uv sync
   uv venv --python 3.8 examples/libero/.venv
   source examples/libero/.venv/bin/activate
   uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
     --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
   uv pip install -e packages/openpi-client -e third_party/libero "h5py<3.12"
   ```

3. Create LIBERO's config file (it asks a question on first import), then return to this folder:

   ```bash
   echo n | PYTHONPATH=$PWD/third_party/libero python -c "import libero.libero"
   deactivate
   cd ..
   ```

4. Run one short check, then a full job. The checkpoint downloads on first use; set `CKPT_DIR` to use a local copy.

   ```bash
   bash scripts/run_job.sh "--suite libero_90 --task-ids 12 --trials 1 --condition baseline"
   mkdir -p logs
   sbatch --array=0-35%8 scripts/array_job.sh jobs/main.txt   # Slurm; add your partition
   ```

   `jobs/pilot.txt` has 5 lines (`--array=0-4`) and `jobs/real_hand.txt` has 6 (`--array=0-5`). The runs that use the
   photographed hand need an image; see `assets/hand/README.md`.

5. Analyse with `python scripts/analyze.py outputs/main`.

Results go to `outputs/`. Finished episodes are skipped if a job is restarted, and episodes that ended in an error are run
again. `scripts/make_failure_video.py` builds the failure video from the saved rollouts.

## Credits

This work uses [openpi](https://github.com/Physical-Intelligence/openpi) (Apache-2.0) and
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). The patch modifies openpi source files.
