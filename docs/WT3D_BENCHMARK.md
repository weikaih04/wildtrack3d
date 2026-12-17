# WT3D promptable 3D tracking benchmark, v2

Code: `wilddet3d/wt3d/suites.py` (suites, groups, means), `wilddet3d/wt3d/protocol.py` (prompt rule
`wt3d_prompt_v3`), `wilddet3d/wt3d/schema.py::prompted_view` (applies the rule at evaluation time),
`wilddet3d/eval/track3d/metrics.py` (3D AUC, `AUC_given_2D`). Statistics: `scripts/eval/benchmark_stats.py`.
Data format: `docs/WT3D_FORMAT.md`.

Principle: one rule per step, the same rule for every method, and each rule stated in one sentence.

## 1. Videos: every video of a fixed public split

- A dataset with a public test split whose ground truth is released uses it; otherwise its official
  validation split. The whole split is used, no selection.
- A dataset without a usable official split uses a held-out split built by a fixed rule (sorted ids /
  sha1 order, never random); the rule and the video list ship with the benchmark
  (`data/wt3d/raw/<dataset>/_receipts/selection.json`).
- Benchmark videos are excluded from training by the held-out registry (`data/wt3d/heldout_registry.json`),
  checked by the training loader.

| Group | Dataset | Split | Source | Videos |
|---|---|---|---|---|
| A | SA-V † | `sav/heldout` | ours: 500 videos held out of SA-V train; 3D GT is our pseudo GT | 500 |
| A | HOI4D | `hoi4d/val` | ours: whole object instances held out (official test GT withheld) | 130 |
| A | CA-1M | `ca1m/val` | official val, all 107 captures | 108 |
| A | EmbodiedScan | `embodiedscan/heldout` | ours: 50 ScanNet + 50 3RScan val rooms, sha1 order | 100 |
| A | ADT | `adt/heldout` | ours: whole recording sessions, sha1 order (no official split) | 22 |
| A | SAIL-VOS 3D | `sailvos3d/heldout` | official val (11 videos without released RGB excluded) | 552 |
| A | nuScenes | `nuscenes/val` | official val, 150 scenes x 6 cameras | 880 |
| A | Waymo | `waymo/val` | official val, 202 segments x 3 front cameras, 5 Hz | 605 |
| B | Objectron | `objectron/test` | official test | 2,870 ‡ |
| B | ARKitScenes | `arkitscenes/val` | official val, 110 of 549 scenes | 117 * |
| B | Argoverse 2 | `argoverse2/val` | official val | 150 |
| B | DynOPETs | `dynopets/cope119_test`, `dynopets/uope56` | official test lists | 35 + 40 |
| B | HOT3D | `hot3d/train` | Aria clips of the official clip split "train" (test GT withheld) | 1,516 |

\* Fixed subset: 110 of the 549 validation scenes, evenly spaced by id (some scenes split into two videos); the full
split would have more scored frames than all other splits together.
† The paper reports SA-V on the official SA-V test split (`--splits sav/test`: 89 videos, 141 tracks); the suites in
the code still list the 500-video held-out split used during development.
‡ 42 of the 2,912 test videos are excluded: 33 with broken raw data, 9 with no promptable track (`conversion_report.json`).

## 2. Objects: every object with 3D ground truth, from its first appearance

Prompt rule `wt3d_prompt_v3`: a track is prompted (its 2D box is given) at its **earliest frame that is
present, has a measured/manual 3D box, and whose 2D box is at least 8 px on its shorter side**. There is
no truncation, visibility or mask-fill filter (v2 required >= 20 px, truncation <= 0.5, visibility >= 0.5,
which delayed or dropped many objects). The 8 px floor holds for every method: a box of a few pixels is
not a meaningful prompt. The rule is applied at evaluation time from the stored arrays, so all splits use
it without re-conversion. Tracks never satisfying it, and present frames before the prompt, are counted
and reported by `scripts/eval/benchmark_stats.py`.

## 3. Scoring: 3D AUC over the whole track

- Frames: after the prompt, on the ~2 FPS grid (`protocol.frame_stride`, the training rule), every frame
  where the object is present and has a usable 3D box. A missing prediction scores 0. Frames where the
  object is absent are not part of the 3D metric (presence is a 2D-tracking question, reported apart).
- Frame score: fraction of IoU3D thresholds 0.05, 0.10, ..., 0.50 passed (exact oriented-box IoU).
- Mean over frames -> per track; mean over tracks -> dataset (long and short tracks weigh the same).
- Prediction is streaming over the whole video (no clip-length limit); every method runs from the same
  prompts.

## 4. Groups and means

- **A: seen datasets, unseen videos** (in-distribution generalisation): the dataset's training split was used.
- **B: unseen datasets** (cross-dataset generalisation): no part of the dataset was used in training.
- A dataset's score is the mean over its splits (only DynOPETs has two).
- Each group mean is over the datasets with real ground truth. SA-V (pseudo GT, †) is reported in its own
  column and not averaged. Report key: `report.json["groups"]`.

## 5. Analysis metrics (figures, not the main table)

- `AUC_given_2D`: 3D AUC on frames whose predicted 2D box has IoU >= 0.5 with the GT box. Separates the
  3D estimate from 2D tracking (a method that loses the object in 2D is not judged on 3D there).
- Temporal stability: `rotation_rate_error`, `flip_rate`, `size_cv_gap`, `center_jitter`.

## 6. Suites

- **full**: every video of every split above. The paper numbers. `--suite full`.
- **fast**: the same splits, at most `FAST_CAP` videos each, evenly spaced in the sorted index
  (deterministic, no seed). Model selection and the in-training evaluation only; never reported as a result.
  `--suite fast`; the S2 config's in-loop evaluation uses it.

```bash
torchrun --nproc_per_node 8 scripts/unified/eval_s2_ckpt.py CKPT OUT --suite full
python scripts/eval/benchmark_stats.py OUT.json --suite full     # coverage statistics per split
```
