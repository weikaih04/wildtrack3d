# ScanNet v2 (posed frames for EmbodiedScan)

EmbodiedScan annotates every 10th frame of each ScanNet scan (`posed_images/<scene>/NNNNN.{jpg,png,txt}`, ≈3 FPS).

```bash
HF_TOKEN=... bash scripts/data_prep/scannet/download_scannet_posed_frames.sh <SCANNET_ROOT>
```
Output `<SCANNET_ROOT>/posed_images/<scene>/`: `NNNNN.jpg` colour (1296×968), `NNNNN.png` depth (640×480, mm),
`NNNNN.txt` camera-to-world pose, `intrinsic.txt` / `depth_intrinsic.txt`. 1,513 scenes, 53 GB; all 486,218 image +
depth paths referenced by EmbodiedScan train/val/test are present.

Official route: sign the ScanNet Terms of Use (scannet@googlegroups.com), get `download-scannet.py`, download the
`.sens` files and run EmbodiedScan's `embodiedscan/converter/generate_image_scannet.py --fast`. The script above uses
an unofficial HF mirror (`the-Lin/scannet_hf`) with the same layout. Box annotations: see `../embodiedscan/`.
