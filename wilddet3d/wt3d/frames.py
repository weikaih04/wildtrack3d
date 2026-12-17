"""RGB frames of a WT3D-Video, in original pixels (the coordinate system of every annotation)."""
from __future__ import annotations

import numpy as np
from PIL import Image

from .schema import TAR_SEP, resolve, video_segment


def load_frames(video, rows, *, root=None):
    """Frame rows -> list of RGB uint8 [H, W, 3] arrays at the annotated resolution.

    ``source.rotation`` (degrees clockwise) is applied to the stored image first: annotations use the
    rotated (upright) frame, e.g. 3RScan stores sideways images.
    """
    rotation = int(video.meta['source'].get('rotation', 0))
    if rotation:
        k = {90: -1, 180: 2, 270: 1}[rotation]   # np.rot90 turns counter-clockwise
        return [np.ascontiguousarray(np.rot90(image, k)) for image in _load_stored(video, rows, root, rotation)]
    return _load_stored(video, rows, root, 0)


def _open_frame(frame_path, root, tars):
    """``frame_path`` is an image file, or ``<archive>::<member>``: a frame stored inside a tar, or inside a
    zip when the archive name ends in ``.zip`` (e.g. Omni6DPose ``color.zip``); read in place, nothing extracted."""
    import io
    if TAR_SEP in frame_path:
        archive, member = frame_path.split(TAR_SEP, 1)
        path = resolve(archive, root)
        if path not in tars:
            if path.suffix.lower() == '.zip':
                import zipfile
                tars[path] = zipfile.ZipFile(path)
            else:
                import tarfile
                tars[path] = tarfile.open(path)
        archive = tars[path]
        data = archive.read(member) if hasattr(archive, 'namelist') else archive.extractfile(member).read()
        return Image.open(io.BytesIO(data))
    return Image.open(resolve(frame_path, root))


def _load_stored(video, rows, root, rotation):
    rows = [int(r) for r in rows]
    height, width = video.image_hw
    if rotation in (90, 270):
        height, width = width, height
    source = video.meta['source']
    if source['kind'] == 'frames':
        images, tars = [], {}
        try:
            for row in rows:
                with _open_frame(str(video.arrays['frame_path'][row]), root, tars) as image:
                    image = image.convert('RGB')
                    if image.size != (width, height):
                        raise ValueError(f'frame {row} is {image.size}, annotations use {(width, height)}')
                    images.append(np.asarray(image))
        finally:
            for tar in tars.values():
                tar.close()
        return images
    from wilddet3d.data.clip_ops import decode_video_frames_seek

    # Group the requested frames by file (one file unless source.segments), decode each group in order.
    groups = {}
    for i, row in enumerate(rows):
        path, local = video_segment(source, video.arrays['frame_index'][row])
        groups.setdefault(path, []).append((local, i))
    images = [None]*len(rows)
    for path, items in groups.items():
        locals_ = sorted(set(local for local, _ in items))
        decoded = decode_video_frames_seek(resolve(path, root), locals_, source_hw=[height, width])
        by_local = {local: np.asarray(image.convert('RGB')) for local, image in zip(locals_, decoded.images)}
        for local, i in items:
            images[i] = by_local[local]
    return images
