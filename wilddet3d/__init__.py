"""WildDet3D: Open-Vocabulary Monocular 3D Object Detection in the Wild."""

import sys
from pathlib import Path

# Add third_party submodules to Python path
_third_party = Path(__file__).parent.parent / "third_party"
_sam3_path = str(_third_party / "sam3")
_lingbot_path = str(_third_party / "lingbot_depth")
_moge_path = str(_third_party / "moge")

if _sam3_path not in sys.path:
    sys.path.insert(0, _sam3_path)
if _lingbot_path not in sys.path:
    sys.path.insert(0, _lingbot_path)
if _moge_path not in sys.path:
    sys.path.insert(0, _moge_path)

# Keep optional depth / tracking utilities usable without importing LingBot,
# vis4d or constructing any detector dependencies.
_EXPORTS = {
    "WildDet3D": (".model", "WildDet3D"),
    "WildDet3DPredictor": (".inference", "WildDet3DPredictor"),
    "build_model": (".inference", "build_model"),
    "build_optional_depth_model": (".inference", "build_optional_depth_model"),
    "preprocess": (".preprocessing", "preprocess"),
    "optimize_for_inference": (".optimize", "optimize_for_inference"),
    **{name: (".data_types", name) for name in
       ("Det3DOut", "WildDet3DInput", "WildDet3DOut")},
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    from importlib import import_module
    module, symbol = _EXPORTS[name]
    value = getattr(import_module(module, __name__), symbol)
    globals()[name] = value
    return value
