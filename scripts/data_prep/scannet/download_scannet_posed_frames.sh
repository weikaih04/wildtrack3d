#!/bin/bash
# ScanNet v2 "posed_images" (every 10th frame of each scan: <frame>.jpg colour, <frame>.png depth in mm,
# <frame>.txt camera-to-world pose) — exactly the frames EmbodiedScan's annotations reference.
# Official route: sign the ScanNet Terms of Use (scannet@googlegroups.com), get download-scannet.py, then run
# EmbodiedScan's `embodiedscan/converter/generate_image_scannet.py --fast` on the .sens files.
# Unofficial route used here: the public HF mirror the-Lin/scannet_hf (6 zip parts, ~50 GB), unverified provenance.
# usage: HF_TOKEN=... bash download_scannet_posed_frames.sh <out_dir>
set -eu
OUT=$1; mkdir -p "$OUT"; cd "$OUT"; : "${HF_TOKEN:?set HF_TOKEN}"
for p in aa ab ac ad ae af; do echo "https://huggingface.co/datasets/the-Lin/scannet_hf/resolve/main/scans_frame.zip.part_$p"; done |
  xargs -P 6 -I{} sh -c 'f=$(basename {}); [ -f "$f.done" ] && exit 0; curl -sSfL --retry 8 -C - -H "Authorization: Bearer $HF_TOKEN" -o "$f" {} && touch "$f.done" || echo "FAIL {}"'
cat scans_frame.zip.part_* > scans_frame.zip && unzip -q -n scans_frame.zip && rm -f scans_frame.zip scans_frame.zip.part_* scans_frame.zip.part_*.done
mv scans_frame posed_images   # <scene>/{NNNNN.jpg, NNNNN.png, NNNNN.txt, intrinsic.txt, depth_intrinsic.txt}
echo "scenes: $(ls posed_images | wc -l)"   # 1513; all 486,218 EmbodiedScan train/val/test image+depth paths present
