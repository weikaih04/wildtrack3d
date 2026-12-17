"""COCO 3D API."""

from __future__ import annotations

import contextlib
import io
import json
import os
import pickle
import time
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from pycocotools.coco import COCO
from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation as R
from vis4d.common.logging import rank_zero_info, rank_zero_warn
from vis4d.common.typing import ArgsType, DictStrAny
from vis4d.data.const import AxisMode
from vis4d.data.const import CommonKeys as K
from vis4d.data.datasets.base import Dataset
from vis4d.data.datasets.util import (
    CacheMappingMixin,
    im_decode,
    print_class_histogram,
)
from vis4d.data.typing import DictData


FINAL_SAMPLE_CACHE_ENV = "WILDDET3D_SAMPLE_CACHE"
FINAL_SAMPLE_CACHE_VERSION = 1


def _simple_state(obj):
    """Deterministic repr of an object's plain attributes (the mapping/filter inputs)."""
    def plain(v):
        if isinstance(v, (str, int, float, bool, type(None))):
            return v
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
        return None
    return {k: plain(v) for k, v in sorted(vars(obj).items()) if plain(v) is not None or v is None}


def final_cache_path(obj, source_file, extra=None):
    """Cache file for an object's processed samples, or None when caching is off.

    The key covers the class, every plain attribute set before mapping (dataset name, roots,
    keys, filter thresholds, class maps, ...), the size/mtime of the vis4d mapping cache it is
    derived from, and `extra` (e.g. mask annotation files). Any change gives a new file.
    """
    root = os.environ.get(FINAL_SAMPLE_CACHE_ENV)
    if not root or source_file is None or not os.path.exists(source_file):
        return None
    import hashlib
    import json as _json
    st = os.stat(source_file)
    payload = dict(version=FINAL_SAMPLE_CACHE_VERSION, cls=f"{type(obj).__module__}.{type(obj).__qualname__}",
                   state=_simple_state(obj), source=[os.path.abspath(source_file), st.st_size, int(st.st_mtime)],
                   extra=extra)
    key = hashlib.sha256(_json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:20]
    return os.path.join(root, f"{getattr(obj, 'dataset_name', type(obj).__name__)}_{key}")


def load_final_samples(obj, build, source_file, extra=None):
    """vis4d's serialized sample list, built once and memory-mapped afterwards.

    Building (mapping + filter + serialization, and vis4d's rank-0 broadcast) takes minutes
    for the large datasets on every rank; the cached arrays are memory-mapped by all ranks.
    """
    from vis4d.data.datasets.util import DatasetFromList
    path = final_cache_path(obj, source_file, extra)
    if path is not None and os.path.exists(path + ".addr.npy"):
        samples = DatasetFromList.__new__(DatasetFromList)
        samples._copy, samples._serialize = False, True
        samples._lst = np.load(path + ".lst.npy", mmap_mode="r")
        samples._addr = np.load(path + ".addr.npy")
        rank_zero_info(f"{obj.dataset_name}: {len(samples)} samples from final cache {path}")
        return samples
    samples = build()
    # Rank 0 alone writes: on 2026-10-27 every rank wrote, and ranks whose broadcasts had paired with
    # another dataset's stored that dataset's samples under this key (e.g. V3Det held InTheWild's).
    from vis4d.common.distributed import get_rank
    if path is not None and getattr(samples, "_serialize", False) and get_rank() == 0:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        np.save(tmp + ".lst.npy", np.asarray(samples._lst))
        np.save(tmp + ".addr.npy", np.asarray(samples._addr))
        os.replace(tmp + ".lst.npy", path + ".lst.npy")   # addr last: its presence marks completion
        os.replace(tmp + ".addr.npy", path + ".addr.npy")
    return samples


def apply_sample_overrides(samples, name, exclude_image_basenames=None, depth_path_replace=None):
    """Post-load sample edits that must not depend on (or invalidate) the mapping cache.

    `samples` is vis4d's serialized DatasetFromList; edits are made on deserialized
    copies and re-wrapped, so the result is again a DatasetFromList.
    """
    if exclude_image_basenames is None and depth_path_replace is None:
        return samples
    from vis4d.data.datasets.util import DatasetFromList
    samples = [samples[i] for i in range(len(samples))]
    if exclude_image_basenames is not None:
        if isinstance(exclude_image_basenames, str) and exclude_image_basenames.endswith(".json"):
            # The WT3D held-out registry: its nuScenes benchmark camera files.
            from wilddet3d.wt3d.heldout import load_registry
            registry = load_registry(exclude_image_basenames)
            exclude_image_basenames = registry["datasets"]["nuscenes"]["exclude_image_names"]
        elif isinstance(exclude_image_basenames, str):
            with open(exclude_image_basenames) as stream:
                exclude_image_basenames = [line.strip() for line in stream if line.strip()]
        excluded = set(exclude_image_basenames)
        before = len(samples)
        samples = [s for s in samples if os.path.basename(s["img"]["file_path"]) not in excluded]
        rank_zero_info(f"{name}: excluded {before - len(samples)} images by basename")
    if depth_path_replace is not None:
        old, new = depth_path_replace
        changed = 0
        for sample in samples:
            path = sample.get("depth_filename")
            if path is not None:
                if old not in path:
                    raise ValueError(f"{name}: depth path {path!r} lacks {old!r}")
                sample["depth_filename"] = path.replace(old, new, 1)
                changed += 1
        rank_zero_info(f"{name}: depth paths {old!r} -> {new!r} for {changed} samples")
    return DatasetFromList(samples)


class COCO3DDataset(CacheMappingMixin, Dataset):
    """3D Object Detection Dataset using coco annotation files."""

    def __init__(
        self,
        data_root: str,
        dataset_name: str,
        class_map: dict[str, int],
        det_map: dict[str, int],
        keys_to_load: Sequence[str] = (K.images, K.boxes2d, K.boxes3d),
        with_depth: bool = False,
        max_depth: float = 80.0,
        depth_scale: float = 256.0,
        remove_empty: bool = False,
        data_prefix: str | None = None,
        text_prompt_mapping: dict[str, dict[str, str]] | None = None,
        cache_as_binary: bool = False,
        cached_file_path: str | None = None,
        # Omni3DAPI filtering thresholds (passed to COCO3D)
        truncation_thres: float = 0.33333333,
        visibility_thres: float = 0.33333333,
        min_height_thres: float = 0.0625,
        max_height_thres: float = 1.50,
        # Applied after (cached) mapping: drop whole images by file basename (a list, a text
        # file with one name per line, or a held-out registry .json: its nuScenes benchmark
        # camera files), and rewrite depth paths (old, new) substring.
        exclude_image_basenames: Sequence[str] | str | None = None,
        depth_path_replace: tuple[str, str] | None = None,
        **kwargs: ArgsType,
    ) -> None:
        """Creates an instance of the class."""
        super().__init__(**kwargs)
        self.data_root = data_root
        self.dataset_name = dataset_name
        self.annotation_file = f"{dataset_name}.json"

        self.keys_to_load = list(keys_to_load)
        self.remove_empty = remove_empty

        self.class_map = class_map  # Class mapping in the annotation file
        self.det_map = det_map  # Class mapping for detection
        self.categories = sorted(self.det_map, key=self.det_map.get)

        self.data_prefix = data_prefix
        self.text_prompt_mapping = text_prompt_mapping

        # Omni3DAPI filtering thresholds
        self.truncation_thres = truncation_thres
        self.visibility_thres = visibility_thres
        self.min_height_thres = min_height_thres
        self.max_height_thres = max_height_thres

        # Metric Depth
        if with_depth and not K.depth_maps in keys_to_load:
            self.keys_to_load.append(K.depth_maps)

        self.max_depth = max_depth
        self.depth_scale = depth_scale

        # Load annotations
        # Post-load overrides are part of the cached result (re-applying them deserializes every
        # sample: ~85 s for Waymo), so they and the exclusion file's identity enter the key.
        overrides = dict(exclude=exclude_image_basenames, replace=depth_path_replace)
        if isinstance(exclude_image_basenames, str) and os.path.exists(exclude_image_basenames):
            st = os.stat(exclude_image_basenames)
            overrides["exclude_file"] = [st.st_size, int(st.st_mtime)]
        self.samples = load_final_samples(
            self, lambda: apply_sample_overrides(self._load_mapping(
                self._generate_data_mapping, self._filter_data,
                cache_as_binary=cache_as_binary, cached_file_path=cached_file_path)[0],
                dataset_name, exclude_image_basenames, depth_path_replace),
            cached_file_path if cache_as_binary else None, extra=overrides)
        self._mapping_cache_file = cached_file_path if cache_as_binary else None

    def _load_mapping(self, generate_map_func, filter_func=lambda x: x, cache_as_binary=False,
                      cached_file_path=None):
        """Every rank reads an existing mapping cache itself instead of vis4d's rank-0 broadcast.

        The broadcasts are paired by call order across all ranks; on 2026-10-27 one rank of a
        4-node run received FoundationPose's sample list for InTheWild and crashed on a missing
        file. Reading the shared cache file on each rank removes those collectives.
        """
        if not (cache_as_binary and cached_file_path and os.path.exists(cached_file_path)):
            return super()._load_mapping(generate_map_func, filter_func, cache_as_binary=cache_as_binary,
                                         cached_file_path=cached_file_path)
        from vis4d.data.datasets.util import DatasetFromList
        with open(cached_file_path, "rb") as stream:
            data = pickle.loads(stream.read())
        return DatasetFromList(filter_func(data)), len(data)

    def __repr__(self) -> str:
        """Concise representation of the dataset."""
        return self.dataset_name

    def _filter_data(self, data: list[DictStrAny]) -> list[DictStrAny]:
        """Remove empty samples."""
        samples = []

        frequencies = {cat: 0 for cat in sorted(self.det_map)}

        empty_samples = 0
        no_depth_samples = 0
        for sample in data:
            if self.remove_empty and len(sample["anns"]) == 0:
                empty_samples += 1
                continue

            if (
                K.depth_maps in self.keys_to_load
                and "depth_filename" not in sample
            ):
                empty_samples += 1
                no_depth_samples += 1
                continue

            for ann in sample["anns"]:
                frequencies[ann["category_name"]] += 1

            samples.append(sample)

        rank_zero_info(
            f"Propocessing {self.dataset_name} with {len(samples)} samples."
        )
        rank_zero_info(f"No depth samples: {no_depth_samples}")
        rank_zero_info(f"Filtered {empty_samples} empty samples")
        print_class_histogram(frequencies)

        return samples

    def _get_cat_id(
        self, img: DictStrAny, ann: DictStrAny, cat_name: str
    ) -> None:
        """Get the category id from the category name."""
        ann["category_id"] = self.det_map[cat_name]

    def _generate_data_mapping(self) -> list[DictStrAny]:
        """Generates the data mapping."""
        # Load annotations
        with contextlib.redirect_stdout(io.StringIO()):
            coco_api = COCO3D(
                os.path.join(
                    self.data_root, "annotations", self.annotation_file
                ),
                self.categories,
                truncation_thres=self.truncation_thres,
                visibility_thres=self.visibility_thres,
                min_height_thres=self.min_height_thres,
                max_height_thres=self.max_height_thres,
            )

        cats_map = {v: k for k, v in self.class_map.items()}

        img_ids = sorted(coco_api.getImgIds())
        imgs = coco_api.loadImgs(img_ids)

        samples = []
        for img_id, img in zip(img_ids, imgs):
            # Fix file path for Omni3D
            if self.data_prefix is not None:
                img["file_path"] = os.path.join(
                    self.data_prefix, img["file_path"]
                )

            valid_anns = []
            anns = coco_api.imgToAnns[img_id]

            boxes = []
            boxes3d = np.empty((0, 10), dtype=np.float32)[1:]
            class_ids = np.empty((0,), dtype=np.int64)[1:]
            ignore_boxes = []
            ignore_class_ids_list = []
            for ann in anns:
                cat_name = cats_map[ann["category_id"]]
                assert cat_name == ann["category_name"]

                if cat_name in {"dontcare", "ignore", "void"}:
                    continue

                if ann["ignore"]:
                    # Preserve ignore box 2D coords and class ID
                    # for negative loss suppression during training.
                    # Only keep objects that are actually visible in
                    # the image — skip behind_camera and degenerate bbox.
                    if (
                        cat_name in self.det_map
                        and not ann.get("behind_camera", False)
                    ):
                        x1, y1, w, h = ann["bbox"]
                        if w > 0 and h > 0:
                            ignore_boxes.append(
                                (x1, y1, x1 + w, y1 + h)
                            )
                            ignore_class_ids_list.append(
                                self.det_map[cat_name]
                            )
                    continue

                # Box 3D
                center = ann["center_cam"]
                width, height, length = ann["dimensions"]

                # Check if the rotation matrix is valid
                try:
                    x, y, z, w = R.from_matrix(
                        np.array(ann["R_cam"])
                    ).as_quat()
                except Exception as e:
                    rank_zero_warn(
                        f"Error processing rotation matrix for annotation {ann['id']}: {e}"
                    )
                    continue

                orientation = Quaternion([w, x, y, z])

                boxes3d = np.concatenate(
                    [
                        boxes3d,
                        np.array(
                            [
                                [
                                    *center,
                                    width,
                                    length,
                                    height,
                                    *orientation.elements,
                                ]
                            ],
                            dtype=np.float32,
                        ),
                    ]
                )

                # Box 2D
                x1, y1, width, height = ann["bbox"]
                x2, y2 = x1 + width, y1 + height
                boxes.append((x1, y1, x2, y2))

                # Class
                self._get_cat_id(img, ann, cat_name)

                class_ids = np.concatenate(
                    [
                        class_ids,
                        np.array([ann["category_id"]], dtype=np.int64),
                    ]
                )

                valid_anns.append(ann)

            boxes2d = (
                np.empty((0, 4), dtype=np.float32)
                if not boxes
                else np.array(boxes, dtype=np.float32)
            )

            depth_filename = self.get_depth_filenames(img)

            ignore_boxes2d = (
                np.empty((0, 4), dtype=np.float32)
                if not ignore_boxes
                else np.array(ignore_boxes, dtype=np.float32)
            )
            ignore_class_ids = np.array(
                ignore_class_ids_list, dtype=np.int64
            )

            sample = {
                "img_id": img_id,
                "img": img,
                "anns": valid_anns,
                "boxes2d": boxes2d,
                "boxes3d": boxes3d,
                "class_ids": class_ids,
                "ignore_boxes2d": ignore_boxes2d,
                "ignore_class_ids": ignore_class_ids,
            }

            if depth_filename is not None and (
                self.data_backend.exists(depth_filename)
                or os.path.exists(depth_filename)
            ):
                sample["depth_filename"] = depth_filename

            samples.append(sample)

        return samples

    def get_depth_filenames(self, img: DictStrAny) -> str | None:
        """Get the depth filenames.

        Since not every data has depth.
        """
        return None

    def get_cat_ids(self, idx: int) -> list[int]:
        """Return the samples."""
        return self.samples[idx]["class_ids"].tolist()

    def __len__(self) -> int:
        """Total number of samples of data."""
        return len(self.samples)

    def prompt_stats(self, idx: int) -> tuple[int, int]:
        """(categories present, text vocabulary size) of sample idx, without decoding it.

        Used by the rank-balanced sampler to estimate the collator's prompt count.
        """
        return len(np.unique(self.samples[idx]["class_ids"])), len(self.categories)

    def get_depth_map(self, sample: DictStrAny) -> np.ndarray:
        """Get the depth map."""
        depth_bytes = self.data_backend.get(sample["depth_filename"])
        depth_array = im_decode(depth_bytes)

        depth = np.ascontiguousarray(depth_array, dtype=np.float32)

        depth = depth / self.depth_scale

        return depth

    def __getitem__(self, idx: int) -> DictData:
        """Get single sample.

        Args:
            idx (int): Index of sample.

        Returns:
            DictData: sample at index in Vis4D input format.
        """
        sample = self.samples[idx]
        data_dict: DictData = {}

        # Get image info
        data_dict[K.sample_names] = sample["img_id"]

        data_dict["dataset_name"] = self.dataset_name
        data_dict[K.boxes2d_names] = self.categories
        data_dict["text_prompt_mapping"] = self.text_prompt_mapping

        if K.images in self.keys_to_load:
            im_bytes = self.data_backend.get(sample["img"]["file_path"])
            image = np.ascontiguousarray(
                im_decode(im_bytes, mode=self.image_channel_mode),
                dtype=np.float32,
            )[None]

            data_dict[K.images] = image
            data_dict[K.input_hw] = (image.shape[1], image.shape[2])

            data_dict[K.original_images] = image
            data_dict[K.original_hw] = (image.shape[1], image.shape[2])

            # Get camera info
            intrinsics = np.array(sample["img"]["K"], dtype=np.float32)
            data_dict[K.intrinsics] = intrinsics
            data_dict["original_intrinsics"] = intrinsics

        data_dict[K.boxes2d] = sample["boxes2d"]
        data_dict[K.boxes2d_classes] = sample["class_ids"]
        data_dict[K.boxes3d] = sample["boxes3d"]
        data_dict[K.boxes3d_classes] = sample["class_ids"]
        data_dict[K.axis_mode] = AxisMode.OPENCV

        # Ignore boxes for negative loss suppression (backward compat)
        data_dict["ignore_boxes2d"] = sample.get(
            "ignore_boxes2d", np.empty((0, 4), dtype=np.float32)
        )
        data_dict["ignore_class_ids"] = sample.get(
            "ignore_class_ids", np.empty((0,), dtype=np.int64)
        )

        if K.depth_maps in self.keys_to_load:
            depth = self.get_depth_map(sample)

            depth[depth > self.max_depth] = 0

            data_dict[K.depth_maps] = depth

        data_dict["tokens_positive"] = None

        self.data_backend.close()

        return data_dict


class COCO3D(COCO):
    """COCO API with 3D annotations."""

    def __init__(
        self,
        annotation_files: Sequence[str] | str,
        category_names: Sequence[str] | None = None,
        ignore_names: Sequence[str] = ("dontcare", "ignore", "void"),
        truncation_thres: float = 0.33333333,
        visibility_thres: float = 0.33333333,
        min_height_thres: float = 0.0625,
        max_height_thres: float = 1.50,
        modal_2D_boxes: bool = False,
        trunc_2D_boxes: bool = True,
        max_depth: int = 1e8,
    ) -> None:
        """Creates an instance of the class."""
        self.dataset, self.anns, self.cats, self.imgs = {}, {}, {}, {}
        self.imgToAnns, self.catToImgs = defaultdict(list), defaultdict(list)

        self.truncation_thres = truncation_thres
        self.visibility_thres = visibility_thres
        self.min_height_thres = min_height_thres
        self.max_height_thres = max_height_thres
        self.max_depth = max_depth

        if isinstance(annotation_files, str):
            annotation_files = [annotation_files]

        cats_ids_master = []
        cats_master = []

        for annotation_file in annotation_files:
            _, tail = os.path.split(annotation_file)
            name, _ = os.path.splitext(tail)

            print(f"loading {name} annotations into memory...")
            tic = time.time()

            with open(annotation_file, "r") as f:
                dataset = json.load(f)

            assert (
                type(dataset) == dict
            ), f"annotation file format {type(dataset)} not supported"
            print(f"Done (t={time.time() - tic:.2f}s)")

            if "info" not in dataset:
                dataset["info"] = {"description": name}

            if type(dataset["info"]) == list:
                dataset["info"] = dataset["info"][0]

            dataset["info"]["known_category_ids"] = [
                cat["id"] for cat in dataset["categories"]
            ]

            # first dataset
            if len(self.dataset) == 0:
                self.dataset = dataset
            # concatenate datasets
            else:
                if type(self.dataset["info"]) == dict:
                    self.dataset["info"] = [self.dataset["info"]]

                self.dataset["info"] += [dataset["info"]]
                self.dataset["annotations"] += dataset["annotations"]
                self.dataset["images"] += dataset["images"]

            # sort through categories
            for cat in dataset["categories"]:
                if not cat["id"] in cats_ids_master:
                    cats_ids_master.append(cat["id"])
                    cats_master.append(cat)

        # category names are provided to us
        if category_names is not None:
            self.dataset["categories"] = [
                cats_master[i]
                for i in np.argsort(cats_ids_master)
                if cats_master[i]["name"] in category_names
            ]
        # no categories are provided, so assume use ALL available.
        else:
            self.dataset["categories"] = [
                cats_master[i] for i in np.argsort(cats_ids_master)
            ]

            category_names = [
                cat["name"] for cat in self.dataset["categories"]
            ]

        # determine which categories we may actually use for filtering.
        trainable_cats = set(ignore_names) | set(category_names)

        valid_anns = []
        im_height_map = {}

        for im_obj in self.dataset["images"]:
            im_height_map[im_obj["id"]] = im_obj["height"]

        # Filter out annotations
        for anno_idx, anno in enumerate(self.dataset["annotations"]):

            im_height = im_height_map[anno["image_id"]]

            # tightly annotated 2D boxes are not always available.
            if (
                modal_2D_boxes
                and "bbox2D_tight" in anno
                and anno["bbox2D_tight"][0] != -1
            ):
                bbox2D = anno["bbox2D_tight"]
            elif (
                trunc_2D_boxes
                and "bbox2D_trunc" in anno
                and not np.all([val == -1 for val in anno["bbox2D_trunc"]])
            ):
                bbox2D = anno["bbox2D_trunc"]
            elif anno["bbox2D_proj"][0] != -1:
                bbox2D = anno["bbox2D_proj"]
            elif anno["bbox2D_tight"][0] != -1:
                bbox2D = anno["bbox2D_tight"]
            else:
                continue

            # convert to xywh
            bbox2D[2] = bbox2D[2] - bbox2D[0]
            bbox2D[3] = bbox2D[3] - bbox2D[1]

            ignore = self.is_ignore(anno, bbox2D, ignore_names, im_height)

            width = bbox2D[2]
            height = bbox2D[3]

            self.dataset["annotations"][anno_idx]["area"] = width * height
            self.dataset["annotations"][anno_idx]["iscrowd"] = False
            self.dataset["annotations"][anno_idx]["ignore"] = ignore
            self.dataset["annotations"][anno_idx]["ignore2D"] = ignore
            self.dataset["annotations"][anno_idx]["ignore3D"] = ignore

            self.dataset["annotations"][anno_idx]["bbox"] = bbox2D
            self.dataset["annotations"][anno_idx]["bbox3D"] = anno[
                "bbox3D_cam"
            ]
            self.dataset["annotations"][anno_idx]["depth"] = anno[
                "center_cam"
            ][2]

            category_name = anno["category_name"]

            if category_name in trainable_cats:
                valid_anns.append(self.dataset["annotations"][anno_idx])

        self.dataset["annotations"] = valid_anns

        self.createIndex()

    def is_ignore(
        self,
        anno,
        bbox2D: list[float, float, float, float],
        ignore_names: Sequence[str] | None,
        image_height: int,
    ) -> bool:
        ignore = anno["behind_camera"]
        ignore |= not bool(anno["valid3D"])

        if ignore:
            return ignore

        ignore |= anno["dimensions"][0] <= 0
        ignore |= anno["dimensions"][1] <= 0
        ignore |= anno["dimensions"][2] <= 0
        ignore |= anno["center_cam"][2] > self.max_depth
        ignore |= anno["lidar_pts"] == 0
        ignore |= anno["segmentation_pts"] == 0
        ignore |= anno["depth_error"] > 0.5

        ignore |= bbox2D[3] <= self.min_height_thres * image_height
        ignore |= bbox2D[3] >= self.max_height_thres * image_height

        ignore |= (
            anno["truncation"] >= 0
            and anno["truncation"] >= self.truncation_thres
        )
        ignore |= (
            anno["visibility"] >= 0
            and anno["visibility"] <= self.visibility_thres
        )

        if ignore_names is not None:
            ignore |= anno["category_name"] in ignore_names

        return ignore
