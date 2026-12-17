# WildTrack3D Gradio demo

Box-prompted 3D tracking of a video, on one GPU, with the inference API of `wilddet3d/tracker.py` (monocular
depth, no depth input).

```bash
bash demo/wildtrack3d/run_demo.sh CKPT [PORT] [--share | --selftest DIR]
```

Pick an example (fills the intrinsics and the prompt boxes) or upload a video (intrinsics from a horizontal field
of view, editable), click two corners per object on the first frame, then **Track**. The page shows the video with
masks and projected 3D boxes (depth and W x H x L in metres), a top view of the object centres in the camera frame,
and a JSON file with the boxes of every frame.

Example clips (mp4 + intrinsics + first-frame boxes) are exported from WT3D-Video splits:

```bash
python demo/wildtrack3d/export_examples.py --out OUT/examples --splits hoi4d/val --per-split 6
WT3D_DEMO_EXAMPLES=OUT/examples bash demo/wildtrack3d/run_demo.sh CKPT
```

`run_demo.sh` sets the model switches itself. `--selftest DIR` first runs one example end to end and writes the
result video to `DIR`. Gradio and Plotly are read from `$WT3D_DEMO_DEPS` when they are not installed in the
environment.
