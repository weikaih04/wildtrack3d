"""COCO RLE masks of one video packed into ``mask_rle`` (bytes) + ``mask_index`` [M, 4].

``mask_index`` rows are (frame row, track column, byte offset, byte length); masks have the
source image size from ``meta.source``. Only non-empty masks are stored.
"""
from __future__ import annotations

import numpy as np
from pycocotools import mask as mask_utils


def encode(mask):
    """Boolean [H, W] -> compressed COCO RLE counts (bytes)."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError('one 2D mask expected')
    return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))['counts']


def counts_from_rle(rle, height, width):
    """COCO RLE dict (compressed or uncompressed counts) -> compressed counts (bytes)."""
    if list(rle.get('size', [])) != [height, width]:
        raise ValueError('RLE size differs from the image size')
    if isinstance(rle['counts'], list):
        rle = mask_utils.frPyObjects(dict(rle), height, width)
    counts = rle['counts']
    return counts.encode() if isinstance(counts, str) else bytes(counts)


def rle_area(counts):
    """Pixel count of one compressed COCO RLE (bytes), read from the run lengths without decoding."""
    runs, value, k, more, shift = [], 0, 0, True, 0
    for byte in bytes(counts):
        c = byte - 48
        value |= (c & 0x1f) << shift
        shift += 5
        if c & 0x20:
            continue
        if c & 0x10:
            value |= -1 << shift
        if len(runs) > 2:
            value += runs[-2]
        runs.append(value)
        value, shift = 0, 0
    return int(sum(runs[1::2]))


def decode_counts(counts, height, width):
    return mask_utils.decode({'size': [height, width], 'counts': counts}).astype(bool)


def pack(entries):
    """Iterable of (row, column, counts bytes) -> (mask_rle uint8 [B], mask_index int64 [M, 4])."""
    blobs, index, offset = [], [], 0
    for row, column, counts in sorted(entries, key=lambda e: (e[0], e[1])):
        counts = bytes(counts)
        if not counts:
            raise ValueError('empty RLE counts')
        index.append((int(row), int(column), offset, len(counts)))
        blobs.append(counts)
        offset += len(counts)
    blob = np.frombuffer(b''.join(blobs), np.uint8).copy() if blobs else np.zeros(0, np.uint8)
    return blob, np.asarray(index, np.int64).reshape(-1, 4)


def unpack(video, row, column):
    """Decoded boolean mask of (frame row, track column), or None if none is stored."""
    arrays = video.arrays
    if 'mask_index' not in arrays:
        return None
    index = arrays['mask_index']
    hit = np.flatnonzero((index[:, 0] == row) & (index[:, 1] == column))
    if not len(hit):
        return None
    _, _, offset, length = index[hit[0]]
    counts = arrays['mask_rle'][offset:offset+length].tobytes()
    height, width = video.image_hw
    return decode_counts(counts, height, width)
