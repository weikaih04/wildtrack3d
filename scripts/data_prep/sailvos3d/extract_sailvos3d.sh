#!/bin/bash
# Extract the SAIL-VOS 3D download (the authors' download_sailvos3d.sh / download_sailvos3d_depth.sh file set),
# component by component, deleting each archive once it is unpacked.
#   images / depth: <name>.tar.NNN --cat|tar x--> <name>.zip --unzip--> <out>/sailvos3d/<video>/...
#   meshes:          same, but unpacked into <out>/mesh/{train,val}/<video>/... with one unzip per video in parallel
#                    (the train mesh zip has 2.64 M small .obj entries; a single unzip creates them at ~120 files/s on
#                    a network filesystem, ~6 h; 48 parallel unzips are IO-parallel and finish in minutes).
# Re-runnable: unzip -n skips files that already exist. Voxel archives are skipped if absent.
# usage: bash extract_sailvos3d.sh <download_dir> <out_dir> [parallel=48]
set -eu
RAW=$1; OUT=$2; P=${3:-48}; mkdir -p "$OUT/sailvos3d" "$OUT/annotation" "$OUT/split" "$OUT/mesh"
cd "$RAW"
join_tar() { ls sailvos3d_$1.tar.* >/dev/null 2>&1 && cat sailvos3d_$1.tar.* | tar xf - && rm -f sailvos3d_$1.tar.*; return 0; }
for c in train_images val_images train_depth val_depth; do
  join_tar $c
  [ -f sailvos3d_$c.zip ] && unzip -q -n sailvos3d_$c.zip -d "$OUT/sailvos3d" && rm -f sailvos3d_$c.zip && echo "$(date -u +%T) extracted $c"
done
for s in train val; do
  join_tar ${s}_mesh; z=sailvos3d_${s}_mesh.zip
  [ -f "$z" ] || continue
  mkdir -p "$OUT/mesh/$s"
  python3 -c "import zipfile,sys; print('\n'.join(sorted({n.split('/')[1] for n in zipfile.ZipFile(sys.argv[1]).namelist() if n.count('/')>=2})))" "$z" > "$OUT/mesh/$s.videos.txt"
  xargs -P "$P" -I{} unzip -q -n "$z" "sailvos3d_${s}_mesh/{}/*" -d "$OUT/mesh/.tmp_$s" < "$OUT/mesh/$s.videos.txt"
  n_zip=$(python3 -c "import zipfile,sys; print(sum(1 for i in zipfile.ZipFile(sys.argv[1]).infolist() if not i.is_dir()))" "$z")
  n_out=$(find "$OUT/mesh/.tmp_$s" -type f | wc -l)
  echo "$(date -u +%T) $s mesh files: zip $n_zip, extracted $n_out"
  if [ "$n_zip" -eq "$n_out" ]; then
    mv "$OUT/mesh/.tmp_$s/sailvos3d_${s}_mesh"/* "$OUT/mesh/$s/" && rm -rf "$OUT/mesh/.tmp_$s" && rm -f "$z"
  else
    echo "mesh count mismatch for $s — keeping $z"; exit 1
  fi
done
for z in sailvos3d_train_visible.zip sailvos3d_val_visible.zip sailvos3d_train_camera.zip sailvos3d_val_camera.zip \
         sailvos3d_train_rage_matrices.zip sailvos3d_val_rage_matrices.zip; do
  [ -f "$z" ] && unzip -q -n "$z" -d "$OUT/sailvos3d" && echo "$(date -u +%T) extracted $z"
done
for f in train_24.json val_24.json; do [ -f $f ] && cp $f "$OUT/annotation/"; done
for f in split_train.txt split_val.txt; do [ -f $f ] && cp $f "$OUT/split/"; done
echo "$(date -u +%T) done"
