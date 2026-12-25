"""Grain data pipeline with timm-style OpenCV augmentations.

Images are decoded to RGB NumPy arrays with OpenCV and yielded as normalized
float32 NHWC batches, or as uint8 batches for device-side normalization. Grain
handles sharding and batching.
"""

import fcntl
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import cv2
import grain
import jax
import numpy as np
from absl import flags

from .augment import (
    AugmentOp,
    AugMixAugment,
    AutoAugment,
    Mixup,
    MixupCutmix,
    RandAugment,
    TrivialAugmentWide,
    augment_and_mix_transform,
    augmix_ops,
    auto_augment_policy,
    auto_augment_policy_3a,
    auto_augment_policy_original,
    auto_augment_policy_originalr,
    auto_augment_policy_v0,
    auto_augment_policy_v0r,
    auto_augment_transform,
    build_auto_augment,
    center_crop_or_pad,
    color_jitter,
    gaussian_blur,
    interp_mode_to_str,
    rand_augment_choices,
    rand_augment_ops,
    rand_augment_transform,
    random_crop_or_pad,
    random_erasing,
    random_flip_left_right,
    random_flip_up_down,
    random_grayscale,
    random_resized_crop,
    resize_keep_ratio,
    resolve_interpolation,
    str_to_interp_mode,
    str_to_pil_interp,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

# Ensure OpenCV worker processes do not spawn competing internal thread pools
cv2.setNumThreads(0)
_INV_255 = np.float32(1.0 / 255.0)
_IMAGE_SUFFIXES = frozenset(
    {
        ".avif",
        ".bmp",
        ".gif",
        ".jpeg",
        ".jpg",
        ".jp2",
        ".png",
        ".tif",
        ".tiff",
        ".webp",
    }
)
_IMAGE_CACHE_ROOT = Path(os.environ.get("JIMM_CACHE_DIR", "~/.cache/jimm/image-cache")).expanduser()


def _ensure_absl_flags_parsed():
    if not flags.FLAGS.is_parsed():
        flags.FLAGS.mark_as_parsed()


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "AugMixAugment",
    "AugmentOp",
    "AutoAugment",
    "ImageFolder",
    "Loader",
    "Mixup",
    "MixupCutmix",
    "RandAugment",
    "TrivialAugmentWide",
    "_DecodeTransform",
    "augment_and_mix_transform",
    "augmix_ops",
    "auto_augment_policy",
    "auto_augment_policy_3a",
    "auto_augment_policy_original",
    "auto_augment_policy_originalr",
    "auto_augment_policy_v0",
    "auto_augment_policy_v0r",
    "auto_augment_transform",
    "build_auto_augment",
    "center_crop_or_pad",
    "color_jitter",
    "create_dataset",
    "create_loader",
    "gaussian_blur",
    "interp_mode_to_str",
    "rand_augment_choices",
    "rand_augment_ops",
    "rand_augment_transform",
    "random_crop_or_pad",
    "random_erasing",
    "random_flip_left_right",
    "random_flip_up_down",
    "random_grayscale",
    "random_resized_crop",
    "resize_keep_ratio",
    "resolve_interpolation",
    "str_to_interp_mode",
    "str_to_pil_interp",
]


def _is_within(root: Path, path: Path) -> bool:
    """Keep directory entries lexically under root, including trusted symlinks."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _decode_image(raw: bytes) -> np.ndarray:
    if not raw:
        raise ValueError("unable to decode empty image bytes")
    encoded = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR_RGB)
    if image is None and raw.startswith(b"\xff\xd8"):
        # Fallback: truncated JPEG recovery (append the missing EOI marker).
        image = cv2.imdecode(np.frombuffer(raw + b"\xff\xd9", dtype=np.uint8), cv2.IMREAD_COLOR_RGB)
    if image is None:
        raise ValueError("unable to decode image bytes")
    return image


def _resize_shorter(image: np.ndarray, size: int, interpolation: int) -> np.ndarray:
    """torchvision ``Resize(size)``: scale the shorter edge, preserving aspect ratio."""
    height, width = image.shape[:2]
    short, long = (width, height) if width <= height else (height, width)
    if short == size:
        return image
    new_long = int(size * long / short)
    new_size = (size, new_long) if width <= height else (new_long, size)
    return cv2.resize(image, new_size, interpolation=interpolation)


def _read_image(path: Path) -> np.ndarray:
    """Read a file directly; OpenCV's file reader tolerates some JPEG truncation."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR_RGB)
    if image is None:
        raise ValueError(f"unable to decode image file {path}")
    return image


def _decode_file(path: Path) -> np.ndarray:
    try:
        with path.open("rb") as file:
            raw = file.read()
        try:
            return _decode_image(raw)
        except ValueError:
            return _read_image(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"unable to cache image {path}") from exc


def _cache_key(root: Path, samples) -> str:
    digest = hashlib.sha256()
    digest.update(b"full-resolution-v1\0")
    digest.update(str(root).encode())
    digest.update(b"\0")
    for path, label in samples:
        try:
            stat = path.stat()
        except OSError as exc:
            raise ValueError(f"unable to stat image {path}") from exc
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(f"{label}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        digest.update(b"\0")
    return digest.hexdigest()


class _MemmapImageCache:
    """Read-only decoded images backed by one file shared across Grain workers."""

    def __init__(self, data_path, records, total_bytes):
        self.data_path = str(data_path)
        self.records = records
        self.total_bytes = total_bytes
        self._mmap = None

    def _data(self):
        if self._mmap is None:
            self._mmap = np.memmap(
                self.data_path,
                mode="r",
                dtype=np.uint8,
                shape=(self.total_bytes,),
            )
        return self._mmap

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        offset, size, shape, label = self.records[index]
        image = self._data()[offset : offset + size].reshape(shape)
        return image, label

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mmap"] = None
        return state


def _load_memmap_cache(data_path: Path, metadata_path: Path):
    try:
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
        if data_path.stat().st_size != metadata["total_bytes"]:
            raise ValueError("cache size mismatch")
        records = [
            (int(offset), int(size), tuple(shape), int(label))
            for offset, size, shape, label in metadata["records"]
        ]
        return _MemmapImageCache(data_path, records, metadata["total_bytes"])
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _build_memmap_cache(root: Path, samples):
    key = _cache_key(root, samples)
    cache_dir = _IMAGE_CACHE_ROOT
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_path = cache_dir / f"{key}.bin"
    metadata_path = cache_dir / f"{key}.json"
    cache = _load_memmap_cache(data_path, metadata_path)
    if cache is not None:
        return cache

    lock_path = cache_dir / f"{key}.lock"
    with lock_path.open("w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache = _load_memmap_cache(data_path, metadata_path)
        if cache is not None:
            return cache
        data_tmp = metadata_tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=cache_dir, prefix=f"{key}.", suffix=".bin.tmp", delete=False
            ) as data_file:
                data_tmp = Path(data_file.name)
                offset = 0
                records = []
                for path, label in samples:
                    image = _decode_file(path)
                    image = np.ascontiguousarray(image, dtype=np.uint8)
                    size = image.nbytes
                    data_file.write(memoryview(image).cast("B"))
                    records.append((offset, size, list(image.shape), label))
                    offset += size
                data_file.flush()
                os.fsync(data_file.fileno())
            metadata = {"version": 1, "total_bytes": offset, "records": records}
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=cache_dir,
                prefix=f"{key}.",
                suffix=".json.tmp",
                delete=False,
            ) as metadata_file:
                metadata_tmp = Path(metadata_file.name)
                json.dump(metadata, metadata_file, separators=(",", ":"))
                metadata_file.flush()
                os.fsync(metadata_file.fileno())
            os.replace(data_tmp, data_path)
            os.replace(metadata_tmp, metadata_path)
            cache = _load_memmap_cache(data_path, metadata_path)
            if cache is None:
                raise ValueError(f"unable to load image cache {data_path}")
            return cache
        finally:
            for path in (data_tmp, metadata_tmp):
                if path is not None:
                    path.unlink(missing_ok=True)


class ImageFolder(grain.sources.RandomAccessDataSource):
    """Folder dataset: ``root/class_name/image`` -> image bytes and label."""

    def __init__(self, root, in_memory=False, img_size=None):
        self.root = Path(root).expanduser().resolve()
        try:
            classes = sorted(
                (
                    path
                    for path in self.root.iterdir()
                    if path.is_dir() and _is_within(self.root, path)
                ),
                key=lambda path: path.name,
            )
        except OSError as exc:
            raise ValueError(f"unable to scan dataset root {root!r}") from exc
        if not classes:
            raise ValueError(f"no class subdirectories under {root!r}")
        self.class_to_idx = {path.name: i for i, path in enumerate(classes)}
        samples = []
        for class_dir in classes:
            try:
                with os.scandir(class_dir) as entries:
                    # Reuse directory type metadata, retaining Path's handling
                    # of broken or looping symlinks.
                    files = []
                    for entry in entries:
                        path = Path(entry.path)
                        is_file = path.is_file() if entry.is_symlink() else entry.is_file()
                        if is_file and path.suffix.lower() in _IMAGE_SUFFIXES:
                            files.append(path)
                    files.sort(key=lambda path: path.name)
            except OSError as exc:
                raise OSError(f"unable to scan class directory {class_dir}") from exc
            samples.extend((path, self.class_to_idx[class_dir.name]) for path in files)
        if not samples:
            raise ValueError(f"no image files under class directories in {root!r}")
        self.samples = samples
        self._cache = _build_memmap_cache(self.root, self.samples) if in_memory else None

    def __len__(self):
        return len(self._cache) if self._cache is not None else len(self.samples)

    def __getitem__(self, index):
        if self._cache is not None:
            image, label = self._cache[index]
            return {"image": image, "label": label}
        path, label = self.samples[index]
        try:
            with path.open("rb") as file:
                content = file.read()
        except OSError as exc:
            raise OSError(f"unable to read image {path}") from exc
        return {"image": content, "label": label}


def _validate_prob(name, value):
    if value is None:
        return None
    try:
        prob = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be between 0 and 1") from exc
    if not np.isfinite(prob) or not 0 <= prob <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return prob


def _parse_color_jitter(values, hue):
    if values is None:
        return None
    if isinstance(values, (tuple, list)):
        if len(values) not in (3, 4):
            raise ValueError("color_jitter must have 3 or 4 values")
        brightness, contrast, saturation = values[:3]
        return brightness, contrast, saturation, values[3] if len(values) == 4 else hue
    return values, values, values, hue


def _build_aa_params(img_size, mean, interpolation, auto_augment):
    # Geometric ops fill with the mean color and translate up to 45% (30% for AugMix).
    params = {
        "translate_const": int(img_size * 0.45),
        "img_mean": tuple(min(255, round(255 * float(value))) for value in mean),
    }
    if interpolation and interpolation != "random":
        params["interpolation"] = interpolation
    if str(auto_augment).startswith("augmix"):
        params["translate_pct"] = 0.3
    return params


class _DecodeTransform(grain.transforms.RandomMap):
    """Decode one sample, apply image augmentation, and optionally normalize to NHWC."""

    def __init__(
        self,
        img_size=224,
        is_training=False,
        crop_pct=0.875,
        scale=(0.08, 1.0),
        ratio=(3.0 / 4.0, 4.0 / 3.0),
        interpolation="random",
        train_crop_mode="rrc",
        hflip=0.5,
        vflip=0.0,
        color_jitter=0.4,
        color_jitter_prob=None,
        hue=0.0,
        grayscale_prob=0.0,
        gaussian_blur_prob=0.0,
        auto_augment=None,
        force_color_jitter=False,
        re_prob=0.2,
        re_mode="const",
        re_count=1,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        normalize=True,
    ):
        self.img_size = img_size
        self.normalize = normalize
        self.is_training = is_training
        self.scale = scale
        self.ratio = ratio
        self.interpolation = interpolation
        self.train_crop_mode = train_crop_mode
        self.hflip = _validate_prob("hflip", hflip)
        self.vflip = _validate_prob("vflip", vflip)
        self.color_jitter_values = color_jitter
        self.color_jitter_prob = _validate_prob("color_jitter_prob", color_jitter_prob)
        self.hue = hue
        self.grayscale_prob = _validate_prob("grayscale_prob", grayscale_prob)
        self.gaussian_blur_prob = _validate_prob("gaussian_blur_prob", gaussian_blur_prob)
        self.re_prob = _validate_prob("re_prob", re_prob)
        if is_training and train_crop_mode not in ("rrc", "rkrc", "rkrr"):
            raise ValueError(f"unknown train_crop_mode: {train_crop_mode}")
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        if self.mean.shape != (3,) or self.std.shape != (3,):
            raise ValueError("mean and std must each contain three channels")
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.std)):
            raise ValueError("mean and std values must be finite")
        if np.any(self.std <= 0):
            raise ValueError("std values must be positive")
        aa_params = _build_aa_params(img_size, self.mean, interpolation, auto_augment)
        self.auto_augment = build_auto_augment(auto_augment, aa_params)
        # Color jitter is disabled with AutoAugment except for 3-Augment policies.
        self.force_color_jitter = force_color_jitter or "3a" in str(auto_augment)
        self._color_jitter = (
            _parse_color_jitter(color_jitter, hue)
            if self.auto_augment is None or self.force_color_jitter
            else None
        )
        self.re_mode = re_mode
        self.re_count = re_count
        try:
            crop_pct = float(crop_pct)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("crop_pct must be a positive finite number") from exc
        if not np.isfinite(crop_pct) or crop_pct <= 0:
            raise ValueError("crop_pct must be a positive finite number")
        self.resize = math.floor(img_size / crop_pct)
        if isinstance(interpolation, (tuple, list)):
            self._eval_interp = None
        else:
            eval_mode = "bilinear" if interpolation in (None, "random") else interpolation
            self._eval_interp = resolve_interpolation(eval_mode)
        # Fused normalization: (x / 255 - mean) / std == x * inv_std * (1/255) + shift,
        # computed with in-place multiply/add instead of full-image temporaries.
        self._inv_std = (1.0 / self.std).astype(np.float32)
        self._shift = (-self.mean * self._inv_std).astype(np.float32)
        self._scale = (self._inv_std * _INV_255).astype(np.float32)

    @staticmethod
    def _coerce_image(raw):
        if isinstance(raw, bytes):
            return _decode_image(raw)
        image = np.asarray(raw, dtype=np.uint8)
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.ndim == 3 and image.shape[-1] == 4:
            return image[..., :3]
        return image

    def _augment_train(self, image, rng):
        if self.train_crop_mode == "rrc":
            image = random_resized_crop(
                image, self.img_size, self.scale, self.ratio, self.interpolation, rng=rng
            )
        elif self.train_crop_mode in ("rkrc", "rkrr"):
            image = resize_keep_ratio(
                image, self.img_size, self.scale, self.ratio, self.interpolation, rng=rng
            )
            image = (
                center_crop_or_pad(image, self.img_size)
                if self.train_crop_mode == "rkrc"
                else random_crop_or_pad(image, self.img_size, rng=rng)
            )
        else:
            raise ValueError(f"unknown train_crop_mode: {self.train_crop_mode}")
        image = random_flip_left_right(image, self.hflip, rng=rng)
        image = random_flip_up_down(image, self.vflip, rng=rng)
        if self.auto_augment is not None:
            image = self.auto_augment(image, rng=rng)
        if self._color_jitter is not None:
            brightness, contrast, saturation, hue = self._color_jitter
            image = color_jitter(
                image,
                brightness,
                contrast,
                saturation,
                hue,
                prob=self.color_jitter_prob,
                rng=rng,
            )
        image = random_grayscale(image, self.grayscale_prob, rng=rng)
        return gaussian_blur(image, self.gaussian_blur_prob, rng=rng)

    def _augment_eval(self, image, rng):
        interp = (
            self._eval_interp
            if self._eval_interp is not None
            else resolve_interpolation(self.interpolation, rng=rng)
        )
        return center_crop_or_pad(_resize_shorter(image, self.resize, interp), self.img_size)

    def _finalize(self, image, rng):
        if not self.normalize:
            # Device-side preprocessing normalizes and erases the uint8 batch.
            return np.ascontiguousarray(image)
        array = image.astype(np.float32)
        np.multiply(array, self._scale, out=array)
        np.add(array, self._shift, out=array)
        if self.is_training:
            # Erasing runs on normalized tensors, so constant fill is the dataset mean.
            array = random_erasing(
                array, self.re_prob, mode=self.re_mode, count=self.re_count, rng=rng
            )
        return array

    def map(self, element):  # type: ignore[override]
        """Apply the transform with a local RNG for direct callers and tests."""
        return self.random_map(element, np.random.default_rng())

    def random_map(self, element, rng):  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]
        image = self._coerce_image(element["image"])
        image = (
            self._augment_train(image, rng) if self.is_training else self._augment_eval(image, rng)
        )
        result = {
            "image": self._finalize(image, rng),
            "label": np.int32(element["label"]),
        }
        if "valid" in element:
            result["valid"] = np.bool_(element["valid"])
        return result


def create_dataset(root, in_memory=False, **kwargs):
    """Return a Grain source and transform for one folder split.

    The optional decoded-image cache preserves source resolution so training
    augmentations see the same input with and without caching.
    """
    source = ImageFolder(root, in_memory=in_memory)
    return source, _DecodeTransform(**kwargs)


class _PaddedDataSource(grain.sources.RandomAccessDataSource):
    """Pad a source to a batch-and-shard multiple and mark duplicate records."""

    def __init__(self, source, multiple):
        self._source = source
        self._num_records = len(source)
        self._length = -(-self._num_records // multiple) * multiple

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        if not 0 <= index < self._length:
            raise IndexError(index)
        valid = index < self._num_records
        element = dict(self._source[index if valid else 0])
        element["valid"] = np.bool_(valid)
        return element


class _OffsetSampler:
    """Apply a mutable global-record offset to an infinite training sampler."""

    def __init__(self, sampler):
        self._sampler = sampler
        self.offset = 0

    def __len__(self):
        return len(self._sampler)

    def __getitem__(self, index):
        return self._sampler[index + self.offset]

    def __repr__(self):
        return f"_OffsetSampler({self._sampler!r}, offset={self.offset})"


class _SamplerWithLength:
    """Expose the finite per-shard length expected by Grain DataLoader."""

    def __init__(self, sampler, length):
        self._sampler = sampler
        self._length = length

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        return self._sampler[index]

    def __repr__(self):
        return f"_SamplerWithLength({self._sampler!r}, length={self._length})"


class Loader:
    """Grain loader with a length property and explicit worker cleanup."""

    def __init__(
        self,
        loader,
        num_records,
        batch_size,
        drop_remainder,
        sampler=None,
        shard_count=1,
        dataset=None,
    ):
        self._loader = loader
        self._prefetched_iterator = None
        self._active_iterator = None
        self.num_records = num_records
        self.batch_size = batch_size
        self._drop = drop_remainder
        self._sampler = sampler
        self._shard_count = shard_count
        # Original random-access source (e.g. ImageFolder), for metadata such as
        # sample paths and class names without scanning the split twice.
        self.dataset = dataset

    @staticmethod
    def _close_iterator(iterator):
        close = getattr(iterator, "close", None)
        if close is None:
            close = getattr(getattr(iterator, "_iterator", None), "close", None)
        if close is not None:
            close()

    def start_prefetch(self):
        if self._prefetched_iterator is not None or self._active_iterator is not None:
            return
        iterator = iter(self._loader)
        iterator.start_prefetch()
        self._prefetched_iterator = iterator

    def set_start_step(self, step):
        """Start an infinite training stream at process-local batch ``step``."""
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 0:
            raise ValueError("step must be a non-negative integer")
        if self._sampler is None:
            raise ValueError("set_start_step is only available for training loaders")
        if self._prefetched_iterator is not None or self._active_iterator is not None:
            raise RuntimeError("set_start_step must be called before iterating the loader")
        self._sampler.offset = int(step) * self.batch_size * self._shard_count

    def __iter__(self):
        iterator = self._prefetched_iterator
        self._prefetched_iterator = None
        if iterator is None:
            iterator = iter(self._loader)
        self._active_iterator = iterator
        try:
            yield from iterator
        finally:
            if self._active_iterator is iterator:
                self._active_iterator = None
            self._close_iterator(iterator)

    def close(self):
        iterators = (self._prefetched_iterator, self._active_iterator)
        self._prefetched_iterator = None
        self._active_iterator = None
        for iterator in iterators:
            if iterator is not None:
                self._close_iterator(iterator)

    def __del__(self):
        try:
            self.close()
        except Exception:
            return

    def __len__(self):
        quotient, remainder = divmod(self.num_records, self.batch_size)
        return quotient if self._drop or remainder == 0 else quotient + 1


def _validate_loader_args(
    batch_size,
    img_size,
    num_workers,
    worker_buffer_size,
    drop_remainder,
    pad_remainder,
    no_aug,
    normalize,
):
    for name, value in (("batch_size", batch_size), ("img_size", img_size)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("num_workers", num_workers), ("worker_buffer_size", worker_buffer_size)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if worker_buffer_size == 0:
        raise ValueError("worker_buffer_size must be positive")
    if drop_remainder is not None and not isinstance(drop_remainder, bool):
        raise ValueError("drop_remainder must be a boolean or None")
    for name, value in (
        ("pad_remainder", pad_remainder),
        ("no_aug", no_aug),
        ("normalize", normalize),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")


def _build_eval_batched_source(
    source,
    transform,
    shard_options,
    records,
    local_records,
    record_remainder,
    batch_size,
    batch_drop,
    shuffle,
    seed,
):
    """Pre-batch a sharded random-access source so multi-worker eval workers decode full batches."""
    dataset = grain.MapDataset.source(source)
    start = (records // shard_options.shard_count) * shard_options.shard_index
    if not shard_options.drop_remainder:
        start += min(shard_options.shard_index, record_remainder)
    dataset = dataset.slice(slice(start, start + local_records))
    if shuffle:
        dataset = dataset.shuffle(seed=seed)
    batched = dataset.random_map(transform, seed=seed).batch(batch_size, drop_remainder=batch_drop)
    no_sharding = grain.sharding.NoSharding()  # Host sharding was applied before batching.
    sampler = grain.samplers.IndexSampler(
        num_records=len(batched),
        shard_options=no_sharding,
        num_epochs=1,
        shuffle=False,
        seed=seed,
    )
    return batched, sampler, no_sharding


def create_loader(
    root,
    batch_size,
    img_size=224,
    is_training=False,
    crop_pct=0.875,
    scale=(0.08, 1.0),
    ratio=(3.0 / 4.0, 4.0 / 3.0),
    interpolation="random",
    train_crop_mode="rrc",
    hflip=0.5,
    vflip=0.0,
    color_jitter=0.4,
    color_jitter_prob=None,
    hue=0.0,
    grayscale_prob=0.0,
    gaussian_blur_prob=0.0,
    auto_augment=None,
    force_color_jitter=False,
    re_prob=0.2,
    re_mode="const",
    re_count=1,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
    num_workers=4,
    worker_buffer_size=1,
    enable_profiling=False,
    seed=0,
    shuffle=None,
    shard_options=None,
    in_memory=False,
    drop_remainder=None,
    pad_remainder=False,
    no_aug=False,
    normalize=True,
):
    """Create a Grain loader with augmentation and JAX multi-host sharding options.

    Args:
      drop_remainder: Drop the final partial batch (and per-shard record
        remainder). Defaults to ``is_training``.
      pad_remainder: Pad the source across batches and shards, adding a boolean
        ``valid`` field so distributed evaluation can retain every record while
        using equal, full batches on every host.
      no_aug: Use evaluation transforms while keeping the training sampler,
        shuffling, and infinite epoch stream.
      normalize: Yield float32 images normalized with ``mean``/``std``. When
        False, yield uint8 RGB images and leave normalization and random
        erasing to the device (see ``jimm.preprocess``).
    """
    _ensure_absl_flags_parsed()
    _validate_loader_args(
        batch_size,
        img_size,
        num_workers,
        worker_buffer_size,
        drop_remainder,
        pad_remainder,
        no_aug,
        normalize,
    )
    drop = is_training if drop_remainder is None else drop_remainder
    shuffle = is_training if shuffle is None else shuffle
    if shard_options is None:
        shard_options = grain.sharding.ShardOptions(
            shard_index=jax.process_index(),
            shard_count=jax.process_count(),
            drop_remainder=drop,
        )
    source, transform = create_dataset(
        root,
        in_memory=in_memory,
        img_size=img_size,
        is_training=is_training and not no_aug,
        crop_pct=crop_pct,
        scale=scale,
        ratio=ratio,
        interpolation=interpolation,
        train_crop_mode=train_crop_mode,
        hflip=hflip,
        vflip=vflip,
        color_jitter=color_jitter,
        color_jitter_prob=color_jitter_prob,
        hue=hue,
        grayscale_prob=grayscale_prob,
        gaussian_blur_prob=gaussian_blur_prob,
        auto_augment=auto_augment,
        force_color_jitter=force_color_jitter,
        re_prob=re_prob,
        re_mode=re_mode,
        re_count=re_count,
        mean=mean,
        std=std,
        normalize=normalize,
    )
    source_dataset = source
    if pad_remainder:
        source = _PaddedDataSource(source, int(batch_size) * shard_options.shard_count)
    records = len(source)
    shard_count = shard_options.shard_count
    local_records, record_remainder = divmod(records, shard_count)
    if not shard_options.drop_remainder and shard_options.shard_index < record_remainder:
        local_records += 1
    sampler = grain.samplers.IndexSampler(
        num_records=records,
        shard_options=shard_options,
        shuffle=shuffle,
        seed=seed,
        num_epochs=None if is_training else 1,
    )
    if not is_training:
        # DataLoader divides sampler length evenly across shards. Advertise this
        # shard's actual length so non-divisible record remainders are retained.
        sampler = _SamplerWithLength(sampler, local_records * shard_count)
    offset_sampler = _OffsetSampler(sampler) if is_training else None
    loader_sampler = offset_sampler if offset_sampler is not None else sampler
    batch_drop = drop or pad_remainder
    operations = [transform, grain.transforms.Batch(batch_size, drop_remainder=batch_drop)]
    loader_shards = shard_options
    if (
        not is_training
        and num_workers > 1
        and local_records > 0
        and (not batch_drop or local_records >= batch_size)
    ):
        source, loader_sampler, loader_shards = _build_eval_batched_source(
            source,
            transform,
            shard_options,
            records,
            local_records,
            record_remainder,
            batch_size,
            batch_drop,
            shuffle,
            seed,
        )
        operations = []
    loader = grain.DataLoader(
        data_source=source,
        sampler=loader_sampler,
        operations=operations,
        worker_count=num_workers,
        worker_buffer_size=worker_buffer_size,
        shard_options=loader_shards,
        enable_profiling=enable_profiling,
    )
    return Loader(
        loader,
        local_records,
        batch_size,
        batch_drop,
        sampler=offset_sampler,
        shard_count=shard_count,
        dataset=source_dataset,
    )
