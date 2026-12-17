"""Exercise the real local SAM components, without installing/editing the submodule."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / 'third_party/sam3', ROOT / 'third_party/sam3/tests_tracking'):
    sys.path.insert(0, str(path))


def pytest_sessionstart(session):
    import torch
    torch.set_num_threads(2)
