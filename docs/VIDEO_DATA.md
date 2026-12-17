# Video training data (WildTrack3D-2M)

The video stage trains on 14 sources, 238K videos and 2.29M object tracks in total, all in the WT3D-Video format
([WT3D_FORMAT.md](WT3D_FORMAT.md)). This page says where each source comes from and how to put it on disk.

## Folders

```bash
export WT3D_ROOT=/path/to/wt3d            # annotations, depth caches and media
export WT3D_RAW_ROOT=$WT3D_ROOT/media     # downloads and the videos the annotations point to
```

```
$WT3D_ROOT/heldout_registry.json                    benchmark videos, never used for training
$WT3D_ROOT/wt3d_v1/splits.json                      role of every split
$WT3D_ROOT/wt3d_v1/<dataset>/<split>/index.jsonl    one line per video
$WT3D_ROOT/wt3d_v1/<dataset>/<split>/videos/*.npz   annotations
$WT3D_ROOT/wt3d_v1/<dataset>/<split>/depth/*.npz    depth caches
$WT3D_ROOT/full_depth/v1/<dataset>/<split>/<id>/    full-resolution depth (16-bit PNG per frame)
$WT3D_ROOT/media/...                                videos and frames
```

## What you download from us, and what from the source

| Dataset | Train videos | Annotations | Depth | Video | Licence |
|---|---|---|---|---|---|
| `sav` (WildTrack3D-SA-V) | 46,724 | ours | ours | SA-V, from Meta | CC BY 4.0 |
| `droid` (WildTrack3D-DROID) | 50,610 | ours | ours | ours | CC BY 4.0 |
| `kubric5d` (WildTrack3D-Kubric) | 78,400 | ours | ours | ours | CC BY 4.0, asset list in the data repository |
| `simactor` (WildTrack3D-Real-to-Sim) | 8,356 | ours | ours | ours | CC BY 4.0 |
| `taco` | 20,483 | ours | ours | TACO | CC BY 4.0 |
| `form_hoi` | 16,540 | ours | ours | FORM-HOI | CC BY 4.0 |
| `oakink2` | 2,508 | ours | none | OakInk2 | CC BY-SA 4.0 |
| `hoi4d` | 1,044 | ours | ours | HOI4D | CC BY-NC 4.0 |
| `nuscenes` | 4,114 | ours | ours | nuScenes | CC BY-NC-SA 4.0 |
| `embodiedscan` | 1,857 | ours | script | ScanNet, 3RScan | CC BY-NC-SA 4.0 |
| `waymo` | 2,390 | ours, gated repository | script | Waymo Open Dataset | Waymo non-commercial |
| `ca1m` | 3,157 | script | script | CA-1M | CC BY-NC-ND 4.0 |
| `sailvos3d` | 1,900 | script | script | SAIL-VOS 3D | non-commercial, on request |
| `adt` | 214 | script | script | Aria Digital Twin | non-commercial |

"ours" is in [weikaih/WildTrack3D-2M](https://huggingface.co/datasets/weikaih/WildTrack3D-2M); the Waymo
annotations are in [weikaih/WildTrack3D-2M-Waymo](https://huggingface.co/datasets/weikaih/WildTrack3D-2M-Waymo),
which asks you to confirm your Waymo Open Dataset registration. "script" means the terms of the source do not let
us share converted files, so you run the conversion yourself.

```bash
hf download weikaih/WildTrack3D-2M --repo-type dataset --local-dir wt3d_download
mkdir -p $WT3D_ROOT/wt3d_v1
cp wt3d_download/heldout_registry.json $WT3D_ROOT/
cp wt3d_download/wt3d_v1/splits.json $WT3D_ROOT/wt3d_v1/
find wt3d_download/shards -name 'shard-*.tar' -print0 | xargs -0 -n1 -P8 tar -C $WT3D_ROOT -xf
```

## Official sources

| Dataset | Where to get it |
|---|---|
| SA-V | [ai.meta.com/datasets/segment-anything-video](https://ai.meta.com/datasets/segment-anything-video/) |
| DROID | [droid-dataset.github.io](https://droid-dataset.github.io/) (our re-encoded videos are in the data repository) |
| TACO | [taco2024.github.io](https://taco2024.github.io/), files on [Hugging Face](https://huggingface.co/datasets/leolyliu/TACO) |
| FORM-HOI | [huggingface.co/datasets/nvidia/form-hoi](https://huggingface.co/datasets/nvidia/form-hoi) |
| OakInk2 | [oakink.net/v2](https://oakink.net/v2/), files on [Hugging Face](https://huggingface.co/datasets/kelvin34501/OakInk-v2) |
| HOI4D | [hoi4d.github.io](https://hoi4d.github.io/) |
| nuScenes | [nuscenes.org/nuscenes](https://www.nuscenes.org/nuscenes) (account required) |
| EmbodiedScan | [github.com/OpenRobotLab/EmbodiedScan](https://github.com/OpenRobotLab/EmbodiedScan); frames from [ScanNet](http://www.scan-net.org/) and [3RScan](https://waldjohannau.github.io/RIO/) |
| Waymo Open Dataset | [waymo.com/open](https://waymo.com/open/) (registration required) |
| CA-1M | [github.com/apple/ml-cubifyanything](https://github.com/apple/ml-cubifyanything) |
| SAIL-VOS 3D | [sailvos.web.illinois.edu](https://sailvos.web.illinois.edu/_site/_site/index.html) (links on request from the authors) |
| Aria Digital Twin | [projectaria.com/datasets/adt](https://www.projectaria.com/datasets/adt/) |
| Objectron (benchmark only) | [github.com/google-research-datasets/Objectron](https://github.com/google-research-datasets/Objectron) |
| ARKitScenes (benchmark only) | [github.com/apple/ARKitScenes](https://github.com/apple/ARKitScenes) |
| Argoverse 2 (benchmark only) | [argoverse.org/av2](https://www.argoverse.org/av2.html) |
| DynOPETs (benchmark only) | [github.com/Launch-on-Titania/DynOPETs](https://github.com/Launch-on-Titania/DynOPETs) |
| HOT3D (benchmark only) | [facebookresearch.github.io/hot3d](https://facebookresearch.github.io/hot3d/) |

## Benchmark-only datasets

The WT3D benchmark ([WT3D_BENCHMARK.md](WT3D_BENCHMARK.md)) also evaluates on five datasets that are never used for
training. We do not host them; the scripts below download them from the official sources and convert them. Raw data
goes to `$WT3D_ROOT/raw/<dataset>`.

| Dataset | Split | Steps (in `scripts/data_prep/wt3d/`) |
|---|---|---|
| Objectron | `objectron/test`, 2,870 videos | `download_objectron.py plan`, `download`, `verify`; `convert_objectron.py --split test` |
| ARKitScenes | `arkitscenes/val`, 117 videos | clone the official repository to `raw/arkitscenes/_official_repo/ARKitScenes`; `download_arkitscenes.py metadata`, `select`, `download`, `verify`; `convert_arkitscenes.py --split val` |
| Argoverse 2 | `argoverse2/val`, 150 videos | `download_argoverse2.py list`, `select`, `download`, `verify`; `convert_argoverse2.py` |
| DynOPETs | `dynopets/cope119_test` (35), `dynopets/uope56` (40) | `download_dynopets.py manifest`, `select`, `fetch-gt`, `fetch-data`; `convert_dynopets.py` |
| HOT3D | `hot3d/train`, 1,516 videos | `download_hot3d.py --all`; `convert_hot3d.py` |

`docs/benchmark_videos/<dataset>__<split>.txt` lists the video ids of every benchmark split, 7,625 in total, including
the splits of the training datasets. Use them to check that your conversion covers the same videos. Three points
to watch:

- The download scripts select a small subset by default. For the full splits raise the selection size
  (`plan --k` for Objectron, `select --k 150` for Argoverse 2) and the disk budget.
- `arkitscenes/val` is a fixed subset of the official validation scenes (110 scenes, 117 videos) and
  `dynopets/uope56` has 40 of the 56 sequences. Take the ids from the lists above.
- These scripts were run once to build the benchmark and have not been re-run from scratch since.

## Full-resolution depth

The released recipe trains the depth branch on full-resolution depth, read from
`UNIFIED_FULL_DEPTH_ROOT` (`configs/final/wildtrack3d.env.sh`):

```bash
export UNIFIED_FULL_DEPTH_ROOT=$WT3D_ROOT/full_depth/v1
```

The data repository has it for `sav`, `droid`, `kubric5d`, `simactor`, `taco`, `form_hoi`, `hoi4d` and `nuscenes`
(`shards/<dataset>/full_depth/`, about 820 GB in total). For the datasets you convert yourself, and for
`embodiedscan` and `waymo`, the converters write it when `WT3D_FULL_DEPTH_WRITE` is set
(`wilddet3d/wt3d/full_depth.py`). Without the variable a clip only carries the 72x72 depth cache.

## Training on a subset

The splits and their sampling weights are two variables of the training config
(`configs/final/wildtrack3d.env.sh`): `UNIFIED_S2_SPLITS` and `UNIFIED_S2_DATASET_WEIGHTS`. Remove a dataset from
both to train without it.

`ca1m`, `sailvos3d` and `adt` together have a sampling weight of 0.08. They can be left out; we have not measured
how the result changes without them. Their benchmark splits (`ca1m/val`, `sailvos3d/heldout`, `adt/heldout`) are
part of the WT3D benchmark, so evaluating on those three still needs the conversion.

## Videos of the datasets whose annotations we host

Each annotation file names the video it belongs to, relative to `$WT3D_ROOT`: `source.path` for a video file,
`frame_path` for datasets stored as frames. Put the media at that path.

| Dataset | Download | Steps |
|---|---|---|
| `sav` | SA-V from Meta (`sav_000.tar` ... for training, plus the validation and test sets) | extract each tar to `media/sa-v/extracted/sav_XXX/`, giving `media/sa-v/extracted/sav_000/sav_train/sav_000/sav_000001.mp4` |
| `taco` | TACO from Hugging Face (`leolyliu/TACO`) | `scripts/data_prep/hoi/taco/index_taco.py`, `export_taco_slim.py`, then `scripts/data_prep/wt3d/undistort_taco_alloc.py` |
| `form_hoi` | FORM-HOI from Hugging Face (`nvidia/form-hoi`) | `scripts/data_prep/hoi/form_hoi/export_form_hoi_slim.py` |
| `oakink2` | OakInk2 from Hugging Face (`kelvin34501/OakInk-v2`) | `scripts/data_prep/hoi/oakink2/export_oakink2_slim.py` |
| `hoi4d` | HOI4D release | `scripts/data_prep/hoi4d/download_hoi4d_onedrive.py`, `extract_hoi4d.sh` |
| `nuscenes` | nuScenes v1.0-trainval (needs a login) | extract to `media/nuscenes/`, keeping the official `samples/` layout |
| `embodiedscan` | ScanNet posed frames, 3RScan | `scripts/data_prep/scannet/download_scannet_posed_frames.sh`; 3RScan to `media/3rscan/scans/` |
| `waymo` | Waymo Open Dataset v2: camera image, camera box, pose and LiDAR components | `scripts/data_prep/waymo/slim_waymo_v2_camera.py`, `waymo_lidar_depth.py` |

The export scripts re-encode the source videos to the size the annotations were made for; every script lists its
arguments at the top of the file and with `--help`.

## Datasets you convert yourself

Run from the repository root with `PYTHONPATH=.`. The converter of a dataset writes
`$WT3D_ROOT/wt3d_v1/<dataset>/<split>/`.

**CA-1M** (CC BY-NC-ND 4.0)

```bash
bash scripts/data_prep/ca1m/download_ca1m.sh
python scripts/data_prep/ca1m/index_ca1m_tars.py
python scripts/data_prep/ca1m/ca1m_to_video.py --src <download dir> --out $WT3D_RAW_ROOT/ca1m_video
python scripts/data_prep/wt3d/convert_ca1m.py --split train
```

**SAIL-VOS 3D** (ask the authors for the download links; requires owning GTA V)

```bash
python scripts/data_prep/sailvos3d/download_sailvos3d.py
bash scripts/data_prep/sailvos3d/extract_sailvos3d.sh
python scripts/data_prep/wt3d/convert_sailvos3d.py --split train
```

**Aria Digital Twin** (download links from projectaria.com)

```bash
python scripts/data_prep/adt/adt_raw_to_video.py --links ADT_download_urls.json
python scripts/data_prep/wt3d/convert_adt.py --split train
```

**Waymo and EmbodiedScan depth**: after the media steps above,
`python scripts/data_prep/wt3d/convert_waymo.py --split train` and `convert_embodiedscan.py --split train` write the
depth caches next to the annotations. They also rewrite the annotation files; keep the downloaded ones if you want
the exact files the released model was trained on.

Notes on reproducing our files:

- The train split of a dataset is its pool minus the videos in `heldout_registry.json`, so keep the registry we
  ship. `scripts/data_prep/wt3d/build_heldout_registry.py` and `select_heldout_adt_es_sailvos.py` are the scripts
  that made it.
- The CA-1M training files of the released model were written by an earlier revision of `convert_ca1m.py`; the
  current script chooses the prompt frame of some tracks differently, so its output is close to ours but not
  identical. The same holds for the Waymo and EmbodiedScan files, which is why we host those.
- `convert_hoi4d.py` reads the gravity direction estimated by `scripts/data_prep/wt3d/estimate_gravity.py`, which
  runs a model; the hosted HOI4D files already contain it.
