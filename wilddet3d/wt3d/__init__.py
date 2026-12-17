"""WT3D data: the one format, readers and rules shared by every converter, the training loader and the evaluation.

Modules: ``schema`` (WT3D-Video v1 format, validation, read/write, prompted view), ``frames`` (the RGB
reader), ``depth`` (V2 depth caches), ``masks`` (packed COCO RLE), ``boxes`` (WildDet3D box conventions),
``protocol`` (the shared prompt rule), ``heldout`` (held-out registry and split roles),
``model_inputs`` (model input assembly shared by training and evaluation). See docs/WT3D_DATA.md.
"""
