"""Original image configuration plus the native-mask V2 video task."""
import importlib
import json
import os
from pathlib import Path

from vis4d.config import class_config, copy_and_resolve_references
from configs.training.video_3d import get_config as video_config
from wilddet3d.training.configuration import plain_config
from wilddet3d.training.connectors import TaskDataConnector
from wilddet3d.training.task_loss import TaskLossAdapter


def get_config():
    name, checkpoint = os.environ.get('WILDTRACK_IMAGE_CONFIG'), os.environ.get('WILDTRACK_IMAGE_CHECKPOINT')
    if not name or not checkpoint or not Path(checkpoint).is_file():
        raise ValueError('an existing image config and strict image checkpoint are required')
    image = copy_and_resolve_references(importlib.import_module(name).get_config())
    cfg = video_config()
    cfg.model.init_args.image_model = image.model
    cfg.model.init_args.image_init_checkpoint = str(Path(checkpoint).resolve())
    cfg.model.init_args.image_auxiliary_3d = True
    data = cfg.data.train_dataloader.init_args
    data.image_loader = image.data.train_dataloader
    data.image_batches = int(os.environ.get('WILDTRACK_IMAGE_BATCHES', '100'))
    data.video_batches = int(os.environ.get('WILDTRACK_VIDEO_BATCHES', '100'))
    if min(data.image_batches, data.video_batches) <= 0:
        raise ValueError('positive image/video update budgets are required')
    cfg.train_data_connector = class_config(TaskDataConnector, image_connector=image.train_data_connector)
    cfg.test_data_connector = cfg.train_data_connector
    cfg.loss = class_config(TaskLossAdapter, video_loss=cfg.loss.init_args.video_loss, image_loss=image.loss)
    metadata = cfg.callbacks[0].init_args.metadata
    metadata.update(image_config=name, image_checkpoint=str(Path(checkpoint).resolve()))
    metadata.model_config_json = json.dumps(plain_config(cfg.model), sort_keys=True)
    metadata.loss_config_json = json.dumps(plain_config(cfg.loss), sort_keys=True)
    metadata.data_config_json = json.dumps(plain_config(cfg.data), sort_keys=True)
    return copy_and_resolve_references(cfg)
