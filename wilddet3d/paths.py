"""Default locations of data, outputs and pretrained weights.

Everything is looked up under one workspace directory: ``$WT3D_WORKSPACE``, or the repository root when the
variable is not set. Expected layout (each default can also be overridden where it is used):

    data/wt3d/                WT3D-Video root (``$WT3D_ROOT`` overrides it)
    data/                     image-stage datasets in the WildDet3D layout
    outputs/                  training runs, caches
    sam3.1-training/          SAM 3.1 release checkpoint and the mask-memory tracker checkpoint
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get('WT3D_WORKSPACE') or REPO)


def ws(relative: str = '') -> str:
    """Absolute path of ``relative`` inside the workspace."""
    return str(WORKSPACE / relative) if relative else str(WORKSPACE)
