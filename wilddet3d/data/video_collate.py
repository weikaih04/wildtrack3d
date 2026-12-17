"""Keep recurrent state and object axes isolated for each video."""
from .video_schema import validate_video_batch


def video_collate(samples):
    """V1 has no T/B flattening, padded objects, or cross-video attention set."""
    return validate_video_batch({'task': 'video_3d', 'clips': list(samples)})


video_collate_fn = video_collate
