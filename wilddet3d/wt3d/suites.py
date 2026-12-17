"""WT3D benchmark v2 suites (docs/WT3D_BENCHMARK.md).

full  every video of a fixed public split of each benchmark dataset -- the paper numbers.
fast  the same splits, at most ``FAST_CAP[split]`` videos each, evenly spaced in the split's sorted index
      (deterministic, no seed) -- model selection and the in-training evaluation only, never reported as a result.

Two groups, one mean each:
  A  seen datasets, unseen videos: the dataset's training split was used, its benchmark videos were held out.
  B  unseen datasets: no part of the dataset was used in training (cross-dataset generalisation).
A dataset's score is the mean over its splits (only DynOPETs has two). The group mean is over datasets with
real ground truth; pseudo-GT datasets (SA-V, ``PSEUDO_GT``) are reported in their own column, not averaged.
Prompts follow ``protocol.EVAL_PROMPT_RULE`` (wt3d_prompt_v3), applied at evaluation time.
"""
from __future__ import annotations

import math

# dataset -> its benchmark splits (relative to <WT3D_ROOT>/wt3d_v1)
GROUP_A = {
    'sav': ['sav/heldout'],
    'hoi4d': ['hoi4d/val'],
    'ca1m': ['ca1m/val'],
    'embodiedscan': ['embodiedscan/heldout'],
    'adt': ['adt/heldout'],
    'sailvos3d': ['sailvos3d/heldout'],
    'nuscenes': ['nuscenes/val'],
    'waymo': ['waymo/val'],
}
GROUP_B = {
    'objectron': ['objectron/test'],
    'arkitscenes': ['arkitscenes/val'],
    'argoverse2': ['argoverse2/val'],
    'dynopets': ['dynopets/cope119_test', 'dynopets/uope56'],
    'hot3d': ['hot3d/train'],
}
GROUPS = {'A': GROUP_A, 'B': GROUP_B}
PSEUDO_GT = {'sav'}

# Splits whose stored copy is still a subset of the public split (benchmark v1 selections); the full suite
# reports them as such until they are re-converted in full (docs/WT3D_BENCHMARK.md, "Status").
SUBSET_PENDING = {
    # 2026-11-05: objectron/test, argoverse2/val and hot3d/train are full official splits (raw-data failures
    # excluded, see each conversion_report.json); only arkitscenes/val stays a fixed subset.
    'arkitscenes/val': '110 of 549 official validation videos, evenly spaced by id',
}

FAST_CAP = {
    'sav/heldout': None, 'hoi4d/val': None, 'objectron/test': 135, 'arkitscenes/val': 31,
    'ca1m/val': 30, 'embodiedscan/heldout': 20, 'adt/heldout': 6, 'sailvos3d/heldout': 60,
    'nuscenes/val': 60, 'waymo/val': 30, 'argoverse2/val': 15, 'dynopets/cope119_test': 12,
    'dynopets/uope56': 12, 'hot3d/train': 20,
}


def splits(suite):
    """[(split, max videos or None)] of a suite, group A first."""
    if suite not in ('fast', 'full'):
        raise ValueError(f"suite must be 'fast' or 'full', got {suite}")
    out = []
    for group in GROUPS.values():
        for split_list in group.values():
            out += [(s, FAST_CAP[s] if suite == 'fast' else None) for s in split_list]
    return out


def _mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return sum(values) / len(values) if values else float('nan')


def group_means(datasets, key='AUC'):
    """{'A': {...}, 'B': {...}} from a report's ``datasets`` ({'<dataset>/<split>': summary}): per-dataset
    score (mean over its splits), the group mean over real-GT datasets, and which datasets were missing."""
    out = {}
    for name, group in GROUPS.items():
        per_dataset, missing = {}, []
        for dataset, split_list in group.items():
            values = [datasets[s].get(key) for s in split_list if s in datasets]
            if len(values) < len(split_list):
                missing.append(dataset)
            if values:
                per_dataset[dataset] = _mean(values)
        real = [v for d, v in per_dataset.items() if d not in PSEUDO_GT]
        out[name] = dict(datasets=per_dataset, mean=_mean(real) if not missing else float('nan'),
                         mean_over=[d for d in per_dataset if d not in PSEUDO_GT], missing=missing)
    return out
