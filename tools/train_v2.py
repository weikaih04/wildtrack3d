"""Repository-local V2 launch; shares the original Vis4D training loop."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/sam3'))
sys.path.insert(0, str(ROOT))

from tools.train_video import main

if __name__ == '__main__':
    main(default_config='configs.training.video_3d')
