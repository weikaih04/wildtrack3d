"""Build (first run) or time (later runs) the S1 training dataset with WILDDET3D_SAMPLE_CACHE set."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'third_party/sam3')]

from vis4d.config import instantiate_classes
from configs.training.unified_s1 import get_config

for attempt in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2):
    t = time.time()
    data = instantiate_classes(get_config().data.train_dataloader.init_args.dataset)
    print(f'attempt {attempt}: {len(data)} samples in {time.time() - t:.1f}s', flush=True)
