"""Resolve config objects even when they occur inside lists."""
from collections.abc import Mapping
from ml_collections import ConfigDict, FieldReference


def plain_config(value):
    if isinstance(value, FieldReference):
        return plain_config(value.get())
    if isinstance(value, (ConfigDict, Mapping)):
        return {key: plain_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_config(item) for item in value]
    return value
