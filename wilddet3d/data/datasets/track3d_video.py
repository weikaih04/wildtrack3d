"""Vis4D dataset over WT3D-Video splits (docs/TRACK3D_EVAL_DESIGN.md §3).

``mode='frame'``: one sample per stored frame with ``video_mapping`` for Vis4D's
``VideoInferenceSampler`` (streaming trackers keep per-sequence state). ``mode='prompt_clip'``:
one sample per (video, prompt frame) holding every frame from the prompt to the end at
``frame_stride`` (clip models). Boxes use Vis4D keys: ``boxes3d`` [N, 10] =
[cx, cy, cz, W, L, H, qw, qx, qy, qz] (OpenCV camera, as ``COCO3DDataset``), 2D boxes in
original pixels. Extra keys: ``track_ids``, ``presence``, ``valid3d``, ``prompt_track_ids``,
``prompt_boxes2d`` and, with depth, ``depth_patches`` / ``depth_coverage`` (72x72 V2 cache).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from vis4d.data.const import AxisMode
from vis4d.data.const import CommonKeys as K
from vis4d.data.datasets.base import VideoDataset

from wilddet3d.wt3d import boxes as box_ops
from wilddet3d.wt3d.frames import load_frames
from wilddet3d.eval.track3d.runners import prompt_groups
from wilddet3d.wt3d.schema import ABSENT, PRESENT, prompted_view, read_index, read_video, resolve


class Track3DVideoDataset(VideoDataset):
    KEYS = (K.images, K.input_hw, K.original_hw, K.intrinsics, K.extrinsics, K.sequence_names, K.frame_ids,
            K.sample_names, K.timestamp, K.boxes2d, K.boxes2d_track_ids, K.boxes3d, K.boxes3d_track_ids,
            K.axis_mode)

    def __init__(self, split_dirs, *, mode='frame', frame_stride=1, root=None, load_images=True,
                 load_depth=True, **kwargs):
        super().__init__(**kwargs)
        if mode not in ('frame', 'prompt_clip'):
            raise ValueError("mode must be 'frame' or 'prompt_clip'")
        self.mode, self.frame_stride, self.root = mode, max(1, int(frame_stride)), root
        self.load_images, self.load_depth = bool(load_images), bool(load_depth)
        self.videos = []
        for split in ([split_dirs] if isinstance(split_dirs, (str, Path)) else split_dirs):
            for row in read_index(split):
                video = prompted_view(read_video(Path(split)/row['path']))   # evaluation view
                if video is not None:
                    self.videos.append(video)
        ids = [v.video_id for v in self.videos]
        if len(set(ids)) != len(ids):
            raise ValueError('video_id must be unique across the given splits')
        self.samples = []
        for vi, video in enumerate(self.videos):
            if mode == 'frame':
                self.samples += [(vi, row, None) for row in range(video.num_frames)]
            else:
                self.samples += [(vi, row, columns) for row, columns in prompt_groups(video).items()]
        self.video_mapping = self._generate_video_mapping()
        self._depth = {}

    def _generate_video_mapping(self):
        mapping = {'video_to_indices': {}, 'video_to_frame_ids': {}}
        for index, (vi, row, _) in enumerate(self.samples):
            video = self.videos[vi]
            mapping['video_to_indices'].setdefault(video.video_id, []).append(index)
            mapping['video_to_frame_ids'].setdefault(video.video_id, []).append(int(video.arrays['frame_index'][row]))
        return self._sort_video_mapping(mapping)

    def __len__(self):
        return len(self.samples)

    def _depth_of(self, video):
        info = video.meta['modalities'].get('depth')
        if not (self.load_depth and info):
            return None
        if video.video_id not in self._depth:
            from wilddet3d.wt3d.depth import read_depth_cache
            _, frames, patches, coverage = read_depth_cache(resolve(info['path'], self.root))
            self._depth[video.video_id] = ({int(f): i for i, f in enumerate(frames)}, patches, coverage)
        return self._depth[video.video_id]

    def frame_data(self, video, row, image=None):
        a = video.arrays
        frame = int(a['frame_index'][row])
        height, width = video.image_hw
        ids = np.asarray(video.track_ids, np.int64)
        presence = a['presence'][row].astype(np.int64)
        boxes2d = np.where(box_ops.box_present(a['bbox2D_tight'][row])[:, None], a['bbox2D_tight'][row], a['bbox2D_trunc'][row])
        has2d = (presence == PRESENT) & box_ops.box_present(boxes2d)
        has3d = a['valid3D'][row] & (presence != ABSENT)
        prompt = [c for c, t in enumerate(video.meta['tracks']) if t['prompt']['frame_index'] == frame]
        data = {
            K.sequence_names: video.video_id, K.frame_ids: frame, K.sample_names: f'{video.video_id}/{frame}',
            K.timestamp: float(a['timestamp_s'][row]), K.original_hw: (height, width), K.input_hw: (height, width),
            K.intrinsics: video.K(row if a['K'].ndim == 3 else None).astype(np.float32),
            K.boxes2d: boxes2d[has2d].astype(np.float32), K.boxes2d_track_ids: ids[has2d],
            K.boxes3d: box_ops.to_vis4d(a['center_cam'][row][has3d], a['dimensions'][row][has3d],
                                        a['R_cam'][row][has3d]).astype(np.float32),
            K.boxes3d_track_ids: ids[has3d], K.axis_mode: AxisMode.OPENCV,
            'track_ids': ids, 'presence': presence, 'valid3d': a['valid3D'][row].copy(),
            'prompt_track_ids': ids[prompt], 'prompt_boxes2d': np.array(
                [video.meta['tracks'][c]['prompt']['bbox2D'] for c in prompt], np.float32).reshape(-1, 4)}
        if 'world_from_camera' in a:
            data[K.extrinsics] = a['world_from_camera'][row].astype(np.float32)
        if image is not None:
            data[K.images] = image.astype(np.float32)[None]
        depth = self._depth_of(video)
        if depth is not None and frame in depth[0]:
            data['depth_patches'] = depth[1][depth[0][frame]][None]
            data['depth_coverage'] = depth[2][depth[0][frame]][None]
        return data

    def __getitem__(self, index):
        vi, row, columns = self.samples[index]
        video = self.videos[vi]
        if self.mode == 'frame':
            image = load_frames(video, [row], root=self.root)[0] if self.load_images else None
            return self.frame_data(video, row, image)
        rows = list(range(row, video.num_frames, self.frame_stride))
        images = load_frames(video, rows, root=self.root) if self.load_images else [None]*len(rows)
        frames = [self.frame_data(video, r, im) for r, im in zip(rows, images)]
        ids = np.asarray(video.track_ids, np.int64)
        return {K.sequence_names: video.video_id, 'frames': frames, 'prompt_track_ids': ids[columns],
                'prompt_boxes2d': np.array([video.meta['tracks'][c]['prompt']['bbox2D'] for c in columns], np.float32),
                'prompt_frame_id': int(video.arrays['frame_index'][row])}
