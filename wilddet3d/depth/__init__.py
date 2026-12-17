"""Depth estimation backends."""

from .base import GeometryBackendBase, GeometryBackendOutput
from .optional_depth import OptionalDepthFusion

__all__ = [
    "GeometryBackendBase",
    "GeometryBackendOutput",
    "LingbotDepthBackend",
    "OptionalDepthFusion",
]


def __getattr__(name):
    if name == "LingbotDepthBackend":
        from .lingbot_backend import LingbotDepthBackend
        return LingbotDepthBackend
    raise AttributeError(name)
