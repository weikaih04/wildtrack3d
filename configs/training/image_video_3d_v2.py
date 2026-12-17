"""Old name of ``configs.training.image_video_3d`` (renamed 2026-10-10; kept so existing launchers keep working).

This name is an alias of that module (same object), so monkeypatches through either name agree.
"""
import sys

from configs.training import image_video_3d as _module

sys.modules[__name__] = _module
