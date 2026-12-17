"""WT3D_MODEL_ONLY=1 (inference / evaluation of a trained checkpoint): the video-stage config resolves its model
without any training data or pretrained file in the workspace."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

SCRIPT = """
from vis4d.config import copy_and_resolve_references
from configs.training.unified_s2 import get_config
cfg = copy_and_resolve_references(get_config())
args = cfg.model['init_args']
assert 'build_unified_s2' in str(cfg.model['class_path']), cfg.model['class_path']
print('ok', args['depth_backend'], args['memory3d'])
"""


def test_model_only_config_needs_no_data(tmp_path):
    env = dict(os.environ, WT3D_WORKSPACE=str(tmp_path), WT3D_MODEL_ONLY='1', UNIFIED_DEPTH_BACKEND='lingbot',
               UNIFIED_LINGBOT_READOUT='boxer', UNIFIED_MEM3D='points', UNIFIED_GPUS='1',
               PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / 'third_party' / 'sam3'), os.environ.get('PYTHONPATH', '')]))
    for key in ('WILDTRACK_WT3D_ROOT', 'WT3D_ROOT', 'UNIFIED_INIT', 'UNIFIED_READOUT_INIT'):
        env.pop(key, None)
    out = subprocess.run([sys.executable, '-c', SCRIPT], cwd=tmp_path, env=env, capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    assert 'ok lingbot points' in out.stdout
