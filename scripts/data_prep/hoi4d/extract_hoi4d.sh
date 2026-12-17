#!/bin/bash
# Verify and extract the HOI4D parts used for 3D box tracking.
#   RGB videos  HOI4D_release/<ZY..>/H*/C*/N*/S*/s*/T*/align_rgb/image.mp4        (2,973 sequences)
#   depth       HOI4D_depth_video/<same path>/align_depth/depth_video.avi          (2,973 sequences)
#   boxes       HOI4D_annotations/<same path>/objpose/<frame>.json — per-frame 3D boxes:
#               dataList[{id, label, center{x,y,z}, dimensions{length,width,height}, rotation{x,y,z}}]
#   actions     HOI4D_annotations/<same path>/action/
# The annotation zip also holds 2D masks / segmentation (not extracted here; keep the zip if needed).
# usage: bash extract_hoi4d.sh <raw_dir from download_hoi4d_onedrive.py> <out_dir> [--delete-archives]
set -eu
RAW=$1; OUT=$2; mkdir -p "$OUT"
cat "$RAW"/depth/HOI4D_depth_video.tar.gz{0,1,2,3,4,5,6} | gzip -t && echo "depth archive OK"
unzip -q -n "$RAW/rgb/HOI4D_release.zip" -d "$OUT"
cat "$RAW"/depth/HOI4D_depth_video.tar.gz{0,1,2,3,4,5,6} | tar xz -C "$OUT"
unzip -q -n "$RAW/annotations/HOI4D_annotations.zip" '*/objpose/*' '*/action/*' -d "$OUT"
unzip -q -n "$RAW/cad/HOI4D_CAD_Model_for_release.zip" -d "$OUT"
unzip -q -n "$RAW/camera_params/camera_params.zip" -d "$OUT"
n_rgb=$(find "$OUT/HOI4D_release" -name image.mp4 | wc -l); n_d=$(find "$OUT/HOI4D_depth_video" -name depth_video.avi | wc -l)
echo "rgb videos $n_rgb, depth videos $n_d"
if [ "${3:-}" = "--delete-archives" ] && [ "$n_rgb" -eq "$n_d" ] && [ "$n_rgb" -gt 0 ]; then
  rm -f "$RAW/rgb/HOI4D_release.zip" "$RAW"/depth/HOI4D_depth_video.tar.gz?; echo "deleted rgb zip + depth chunks"
fi
