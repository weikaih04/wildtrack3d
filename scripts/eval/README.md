# Evaluation scripts

The main entry point is `scripts/unified/eval_s2_ckpt.py` (benchmark suites, resumable, multi-GPU). The scripts here
cover the single steps.

| script | purpose |
|---|---|
| `predict_wildtrack3d.py` | predictions of a checkpoint on WT3D splits (`--frame-stride auto` = the shared ~2 FPS rule); score with `python -m wilddet3d.eval.track3d.cli` |
| `benchmark_stats.py` | per-split coverage statistics of the benchmark (videos, tracks, prompted tracks, scored frames) |
| `metric_sanity.py` / `render_visual_tests.py` | metric sanity checks (oracle / perturbed predictions) and a visual test page |
| `eval_split.py CKPT SPLIT LIMIT OUT` | 3D check on fixed first clips of a WT3D split (centre, depth, size, rotation errors) |
| `score_always_visible.py` | scores prediction directories on the always-visible track subset |
| `viz_compare.py` | two models side by side on WT3D splits (projected cuboids and a top view) |
