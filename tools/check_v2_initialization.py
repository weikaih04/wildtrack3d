"""Load a real native-mask checkpoint strictly, without starting training."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/sam3'))
sys.path.insert(0, str(ROOT))

from wilddet3d.training.native_mask_build import build_native_mask_router


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    model = build_native_mask_router(args.checkpoint, phase='head')
    video = model.video_model
    native_parameters = [p for name, p in video.tracker.named_parameters() if '.depth_proj.' not in name]
    assert not any(p.requires_grad for p in native_parameters)
    assert not video.tracker.training
    assert video.tracker.mem_dim == 256
    record = dict(strict_native_load=True, native_tracker_frozen=True,
        initialization=model.initialization,
        native_parameters=sum(p.numel() for p in native_parameters),
        trainable_depth_parameters=sum(p.numel() for name, p in video.named_parameters()
                                       if p.requires_grad and 'depth_proj.' in name),
        trainable_3d_parameters=sum(p.numel() for p in video.bbox3d_head.parameters()),
        scope='Checkpoint/config initialization only; no quality evaluation or optimizer update')
    text = json.dumps(record, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text+'\n')


if __name__ == '__main__':
    main()
