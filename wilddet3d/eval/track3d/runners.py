"""Produce ``wt3d_pred`` predictions for WT3D-Video files.

``WildTrack3DRunner`` streams a trained V2 checkpoint over a whole video: tracks are grouped by
their prompt frame, each group is tracked from its prompt row to the end of the video every
``frame_stride`` stored frames. Inputs come from ``wilddet3d.wt3d.model_inputs`` -- the assembly the
training loader uses (original frame -> WildDet center-pad 1008, SAM normalisation, intrinsics
transformed to the padded image, per-frame ``camera_valid``, optional
``wildtrack_native_centerpad_depth_v2`` patches); the prompt box is ``model_inputs.object_box`` at the
prompt frame, i.e. the training initial box. Outputs are mapped back to original pixels;
3D boxes are camera-frame metric boxes and need no mapping. Presence is sigmoid(object score).

``oracle_prediction`` copies the GT (optionally perturbed) and is used to test the pipeline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from wilddet3d.wt3d.model_inputs import FrameGeometry, frame_inputs, from_padded, object_box, to_padded  # noqa: F401

from wilddet3d.wt3d import boxes as box_ops
from .predictions import empty
from wilddet3d.wt3d.schema import PRESENT

REPO = Path(__file__).resolve().parents[3]
SAM3_DEFAULT = REPO / 'third_party/sam3'


def oracle_prediction(video, *, center_noise=0., scale=1., seed=0):
    """GT as predictions (score 1 where present); optional Gaussian centre noise and global scale."""
    a = video.arrays
    pred = empty(video.video_id, a['frame_index'], video.track_ids, with_bbox2d=True)
    present = a['presence'] == PRESENT
    pred.presence_score[:] = present
    pred.has_box3d[:] = a['valid3D'] & present
    rng = np.random.default_rng(seed)
    pred.center_cam[:] = a['center_cam']*scale + rng.normal(0, center_noise, a['center_cam'].shape)
    pred.dimensions[:] = a['dimensions']*scale
    pred.R_cam[:] = a['R_cam']
    pred.bbox2D[:] = np.where(present[..., None], a['bbox2D_tight'], -1)
    pred.meta = dict(method='oracle', center_noise=center_noise, scale=scale)
    return pred


def prompt_groups(video):
    """{prompt row: [track columns]} in row order."""
    groups = {}
    for column, track in enumerate(video.meta['tracks']):
        if track.get('prompt') is None:
            raise ValueError(f'{video.video_id}: unprompted tracks cannot be run; call schema.prompted_view first')
        groups.setdefault(video.row(track['prompt']['frame_index']), []).append(column)
    return dict(sorted(groups.items()))


def runnable_groups(video):
    """({prompt row: (columns, prompt boxes)}, skipped track ids): the prompt groups the runner tracks.

    A track whose prompt box vanishes after the fixed resize (a mask of a few scattered pixels) cannot
    be initialised; it is left out of its group, keeps an empty prediction (presence 0, so the
    evaluation scores it as a miss) and is listed in ``pred.meta['skipped_tracks']`` instead of failing
    the whole video. Prompt boxes are ``model_inputs.object_box`` at the prompt row, normalised to [0, 1]:
    the stored mask after the fixed resize, else the prompt's 2D box (bbox2D_tight / bbox2D_trunc) mapped
    into the padded image -- the training initial box.
    """
    geometry = FrameGeometry(video.image_hw)
    groups, skipped = {}, []
    for row, columns in prompt_groups(video).items():
        keep, boxes = [], []
        for c in columns:
            box, known, visible, _ = object_box(video, geometry, row, c)
            if known and visible:
                keep.append(c)
                boxes.append(box)
            else:
                skipped.append(int(video.track_ids[c]))
        if keep:
            groups[row] = (keep, (np.stack(boxes)/geometry.spec['image_size']).clip(0, 1).astype(np.float32))
    return groups, skipped


def sam3_provenance():
    """The SAM3 code actually imported: package path, git HEAD and sha256 of its uncommitted diff + untracked files."""
    import hashlib
    import subprocess
    try:
        import sam3
        root = Path(sam3.__file__).resolve().parents[1]
        git = lambda *args: subprocess.run(['git', '-C', str(root), *args], capture_output=True, timeout=60).stdout
        diff = git('diff', 'HEAD')
        untracked = sorted(p for p in git('ls-files', '--others', '--exclude-standard', '-z').decode().split('\0') if p)
        digest = hashlib.sha256(diff)
        for rel in untracked:   # new files are invisible to git diff
            digest.update(rel.encode() + b'\0' + (root/rel).read_bytes())
        dirty = bool(diff or untracked)
        return dict(path=str(root), head=git('rev-parse', 'HEAD').decode().strip() or None, dirty=dirty,
                    untracked=len(untracked), diff_sha256=digest.hexdigest() if dirty else None)
    except Exception as error:  # noqa: BLE001 - provenance must never stop a run
        return dict(error=f'{type(error).__name__}: {error}')


def mask_boxes(mask_logits, n):
    """Tight xyxy boxes (padded pixels, exclusive max) of the binarised masks [n, 1, H, W]; -1 rows for
    empty masks."""
    m = (mask_logits.reshape(n, *mask_logits.shape[-2:]) > 0)
    ys, xs = m.any(-1), m.any(-2)
    H, W = m.shape[-2:]
    import torch
    ar_y, ar_x = torch.arange(H, device=m.device), torch.arange(W, device=m.device)
    y0 = torch.where(ys, ar_y, H).min(-1).values; y1 = torch.where(ys, ar_y, -1).max(-1).values + 1
    x0 = torch.where(xs, ar_x, W).min(-1).values; x1 = torch.where(xs, ar_x, -1).max(-1).values + 1
    boxes = torch.stack([x0, y0, x1, y1], -1).float().cpu().numpy()
    boxes[~ys.any(-1).cpu().numpy()] = -1.
    return boxes


class WildTrack3DRunner:
    """Stream a V2 Lightning checkpoint over WT3D videos (one GPU)."""

    def __init__(self, checkpoint, *, device='cuda', use_depth=True, sam3_root=SAM3_DEFAULT, precision='bf16',
                 full_depth_root=None):
        for path in (str(REPO), str(sam3_root)):
            if path not in sys.path:
                sys.path.insert(0, path)
        import torch
        from tools.evaluate_video_training import load_model
        import wilddet3d.training.native_mask_build as native_build

        build = native_build.build_native_mask_router

        def compat(*args, **kwargs):  # checkpoints from before the compile_backbone switch
            router = build(*args, **kwargs)
            if router.initialization.get('compile_backbone') is False:
                router.initialization.pop('compile_backbone')
            return router

        native_build.build_native_mask_router = compat
        try:
            model, _, metadata, provenance = load_model(checkpoint, device)
        finally:
            native_build.build_native_mask_router = build
        self.torch, self.device, self.use_depth = torch, device, bool(use_depth)
        # full_depth_root: _inputs also leaves the chunk's [T,1,1008,1008] full-resolution depth in
        # self.depth_full (None when unset); the returned tuple is unchanged
        self.full_depth_root, self.depth_full = full_depth_root, None
        self.dtype = torch.bfloat16 if precision == 'bf16' else torch.float32
        self.tracker = model.video_model.eval()
        self._verified = set()
        self.provenance = dict(checkpoint=str(checkpoint), global_step=provenance.get('global_step'),
                               checkpoint_sha256=provenance.get('checkpoint_sha256'), use_depth=self.use_depth,
                               sam3=sam3_provenance())

    def _inputs(self, video, rows, root):
        x = frame_inputs(video, rows, root, use_depth=self.use_depth, verified=self._verified,
                         full_depth_root=getattr(self, 'full_depth_root', None))
        self.depth_full = x.get('depth_full')
        return x['images'], x['intrinsics'], x['camera_valid'], x['depth_patches'], x['depth_coverage'], x['preprocessing']

    def predict(self, video, *, root=None, frame_stride=1, chunk=64, shared_backbone=False):
        """Stream every prompt group; frames are decoded and preprocessed ``chunk`` at a time.

        ``shared_backbone=True`` advances all prompt groups in lockstep: each stored frame is decoded,
        preprocessed and encoded by the image backbone once and the features are handed to every group
        that scores that frame (``encoded=``), instead of once per group (a group's first frame is
        encoded separately with the interactive neck, as in the per-group path). Videos whose objects
        appear at many different frames (CA-1M: median 65 prompt groups) otherwise repeat that work ~46x.
        The per-group tracker states and outputs are unchanged (tested bit-identical).
        """
        if shared_backbone:
            return self._predict_shared(video, root=root, frame_stride=frame_stride, chunk=chunk)
        torch = self.torch
        a = video.arrays
        pred = empty(video.video_id, a['frame_index'], video.track_ids, with_bbox2d=True)
        autocast = dict(device_type='cuda', dtype=self.dtype,
                        enabled=self.dtype != torch.float32 and str(self.device).startswith('cuda'))
        groups, skipped = runnable_groups(video)
        for prompt_row, (columns, prompts) in groups.items():
            rows = list(range(prompt_row, video.num_frames, max(1, int(frame_stride))))
            initial = torch.from_numpy(prompts)
            ids = [video.track_ids[c] for c in columns]
            state = None
            for start in range(0, len(rows), chunk):
                part = rows[start:start + chunk]
                images, intrinsics, camera_valid, depth, coverage, spec = self._inputs(video, part, root)
                with torch.inference_mode(), torch.autocast(**autocast):
                    if state is None:
                        state = self.tracker.new_state(len(columns), self.device, ids, num_frames=len(rows))
                    for k, row in enumerate(part):
                        first = start == 0 and k == 0
                        out = self.tracker.track_step(
                            images[k:k+1].to(self.device), state,
                            initial_boxes=initial.to(self.device) if first else None,
                            intrinsics=intrinsics[k:k+1].to(self.device), camera_valid=camera_valid[k],
                            depth_patch=depth[k:k+1].to(self.device), depth_coverage=coverage[k:k+1].to(self.device),
                            preprocessing=spec)
                        score = torch.sigmoid(out['object_score_logits'].float()).reshape(len(columns)).cpu().numpy()
                        boxes2d = out['boxes2d'].float().reshape(len(columns), 4).cpu().numpy()*spec['image_size']
                        pred.presence_score[row, columns] = 1. if first else score
                        pred.bbox2D[row, columns] = from_padded(boxes2d, spec)
                        if out.get('head_executed') and 'boxes3d' in out:
                            center, dims, R = box_ops.from_vis4d(out['boxes3d'].float().reshape(len(columns), 10).cpu().numpy())
                            ok = np.isfinite(center).all(-1) & (dims > 0).all(-1)
                            pred.has_box3d[row, columns] = ok
                            pred.center_cam[row, columns] = center
                            pred.dimensions[row, columns] = np.where(ok[:, None], dims, 1.)
                            pred.R_cam[row, columns] = R
        pred.meta = dict(method='wildtrack3d', frame_stride=int(frame_stride), skipped_tracks=skipped, **self.provenance)
        return pred.check()

    def _write_step(self, pred, out, row, columns, first, spec):
        score = self.torch.sigmoid(out['object_score_logits'].float()).reshape(len(columns)).cpu().numpy()
        if getattr(self, 'box2d_source', 'head') == 'mask' and out.get('mask_logits') is not None:
            boxes2d = mask_boxes(out['mask_logits'], len(columns))      # padded pixels, -1 = empty mask
        else:
            boxes2d = out['boxes2d'].float().reshape(len(columns), 4).cpu().numpy()*spec['image_size']
        pred.presence_score[row, columns] = 1. if first else score
        mapped = from_padded(boxes2d, spec)
        if getattr(self, 'box2d_source', 'head') == 'mask':       # empty mask (or none left after unpadding)
            empty_box = (boxes2d < 0).all(-1) | (mapped[:, 2] <= mapped[:, 0]) | (mapped[:, 3] <= mapped[:, 1])
            mapped = np.where(empty_box[:, None], -1., mapped)
        pred.bbox2D[row, columns] = mapped
        if out.get('head_executed') and 'boxes3d' in out:
            center, dims, R = box_ops.from_vis4d(out['boxes3d'].float().reshape(len(columns), 10).cpu().numpy())
            ok = np.isfinite(center).all(-1) & (dims > 0).all(-1)
            pred.has_box3d[row, columns] = ok
            pred.center_cam[row, columns] = center
            pred.dimensions[row, columns] = np.where(ok[:, None], dims, 1.)
            pred.R_cam[row, columns] = R

    def _predict_shared(self, video, *, root=None, frame_stride=1, chunk=64):
        from sam3.model.data_misc import NestedTensor
        torch = self.torch
        a = video.arrays
        stride = max(1, int(frame_stride))
        pred = empty(video.video_id, a['frame_index'], video.track_ids, with_bbox2d=True)
        autocast = dict(device_type='cuda', dtype=self.dtype,
                        enabled=self.dtype != torch.float32 and str(self.device).startswith('cuda'))
        groups = {}
        runnable, skipped = runnable_groups(video)
        for prompt_row, (columns, prompts) in runnable.items():
            rows = list(range(prompt_row, video.num_frames, stride))
            groups[prompt_row] = dict(columns=columns, rows=set(rows), num_frames=len(rows), state=None,
                prompts=prompts, ids=[video.track_ids[c] for c in columns])
        all_rows = sorted(set().union(*(g['rows'] for g in groups.values()))) if groups else []
        native = self.tracker.tracker
        for start in range(0, len(all_rows), chunk):
            part = all_rows[start:start + chunk]
            images, intrinsics, camera_valid, depth, coverage, spec = self._inputs(video, part, root)
            with torch.inference_mode(), torch.autocast(**autocast):
                for k, row in enumerate(part):
                    active = [p for p, g in groups.items() if row in g['rows']]
                    image = images[k:k+1].to(self.device)
                    # Exactly the per-group calls: a group's first frame is encoded with the interactive
                    # neck, every other frame without it. The two calls are not bitwise interchangeable
                    # (the propagation features differ in the last bf16 bit), so a row on which one group
                    # starts and others continue is encoded twice; every other row once.
                    encoded = {}

                    def encode(interactive):
                        if interactive not in encoded:
                            encoded[interactive] = native._prepare_backbone_features_per_frame(
                                NestedTensor(image, None), torch.zeros(1, dtype=torch.long, device=image.device),
                                need_interactive_out=interactive, need_propagation_out=True)
                        return encoded[interactive]
                    for p in active:
                        g, first = groups[p], p == row
                        if g['state'] is None:
                            g['state'] = self.tracker.new_state(len(g['columns']), self.device, g['ids'],
                                                                num_frames=g['num_frames'])
                        initial = None
                        if first:
                            initial = torch.from_numpy(g['prompts']).to(self.device)
                        out = self.tracker.track_step(
                            image, g['state'], initial_boxes=initial,
                            intrinsics=intrinsics[k:k+1].to(self.device), camera_valid=camera_valid[k],
                            depth_patch=depth[k:k+1].to(self.device), depth_coverage=coverage[k:k+1].to(self.device),
                            preprocessing=spec, encoded=encode(first))
                        self._write_step(pred, out, row, g['columns'], first, spec)
        pred.meta = dict(method='wildtrack3d', frame_stride=int(frame_stride), shared_backbone=True,
                         skipped_tracks=skipped, **self.provenance)
        return pred.check()
