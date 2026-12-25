"""Image augmentation facade and host-side Mixup/CutMix.

Core OpenCV/NumPy image transforms live in :mod:`jimm._image_ops`, automated
policy builders live in :mod:`jimm.auto_augment`, and compiled JAX device-side
normalization/erasing/Mixup live in :mod:`jimm.preprocess`.
"""

import math

import numpy as np

from ._image_ops import (
    _as_float,
    _as_int,
    center_crop_or_pad,
    color_jitter,
    gaussian_blur,
    interp_mode_to_str,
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
from ._image_ops import _hue_range as _hue_range
from ._image_ops import _range as _range
from ._image_ops import _rgb as _rgb
from ._image_ops import _size as _size
from .auto_augment import (
    AugmentOp,
    AugMixAugment,
    AutoAugment,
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
    rand_augment_choices,
    rand_augment_ops,
    rand_augment_transform,
)

__all__ = [
    "AugMixAugment",
    "AugmentOp",
    "AutoAugment",
    "Mixup",
    "MixupCutmix",
    "RandAugment",
    "TrivialAugmentWide",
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


def _one_hot(labels, num_classes):
    values = np.asarray(labels)
    if values.ndim == 2:
        if not np.all(np.isfinite(values)):
            raise ValueError("soft labels must be finite")
        return values.astype(np.float32, copy=False)
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("class labels must contain integer class ids")
    if np.any(values < 0) or np.any(values >= num_classes):
        raise ValueError(f"class labels must be between 0 and {num_classes - 1}")
    result = np.zeros((values.shape[0], num_classes), dtype=np.float32)
    result[np.arange(values.shape[0]), values] = 1.0
    return result


def _cutmix_box(height, width, lam, minmax=None):
    if minmax is None:
        ratio = math.sqrt(max(0.0, 1.0 - lam))
        box_h, box_w = _as_int(round(height * ratio)), _as_int(round(width * ratio))
    else:
        box_h = _as_int(round(height * np.random.uniform(minmax[0], minmax[1])))
        box_w = _as_int(round(width * np.random.uniform(minmax[0], minmax[1])))
    center_y, center_x = np.random.randint(height), np.random.randint(width)
    top, left = max(0, center_y - box_h // 2), max(0, center_x - box_w // 2)
    bottom, right = min(height, center_y + box_h // 2), min(width, center_x + box_w // 2)
    actual = 1.0 - (bottom - top) * (right - left) / _as_float(height * width)
    return top, left, bottom, right, actual


class MixupCutmix:
    """Host-side batch Mixup/CutMix config and callable returning soft labels."""

    def __init__(
        self,
        mixup_alpha=0.8,
        cutmix_alpha=1.0,
        prob=1.0,
        switch_prob=0.5,
        mode="batch",
        label_smoothing=0.0,
        num_classes=1000,
        cutmix_minmax=None,
    ):
        if mode not in ("batch", "pair", "elem"):
            raise ValueError("mode must be batch, pair, or elem")
        self.mixup_alpha = _as_float(mixup_alpha)
        self.cutmix_alpha = _as_float(cutmix_alpha)
        self.prob = _as_float(prob)
        self.switch_prob = _as_float(switch_prob)
        self.mode = mode
        self.label_smoothing = _as_float(label_smoothing)
        self.num_classes = _as_int(num_classes)
        if (
            not math.isfinite(self.mixup_alpha)
            or self.mixup_alpha < 0
            or not math.isfinite(self.cutmix_alpha)
            or self.cutmix_alpha < 0
        ):
            raise ValueError("mixup_alpha and cutmix_alpha must be finite and non-negative")
        for name, value in (
            ("prob", self.prob),
            ("switch_prob", self.switch_prob),
            ("label_smoothing", self.label_smoothing),
        ):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if cutmix_minmax is not None:
            if not isinstance(cutmix_minmax, (tuple, list)) or len(cutmix_minmax) != 2:
                raise ValueError("cutmix_minmax must be a (min, max) pair")
            low, high = map(_as_float, cutmix_minmax)
            if not math.isfinite(low + high) or not 0 <= low <= high <= 1:
                raise ValueError("cutmix_minmax must satisfy 0 <= min <= max <= 1")
            cutmix_minmax = (low, high)
        self.cutmix_minmax = cutmix_minmax

    def __call__(self, images, labels):
        images = np.asarray(images)
        labels = np.asarray(labels)
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("images must have shape (batch, height, width, 3)")
        if labels.ndim not in (1, 2) or images.shape[0] != labels.shape[0]:
            raise ValueError("labels must have rank 1 or 2 and match the image batch size")
        if labels.ndim == 2 and labels.shape[1] != self.num_classes:
            raise ValueError("soft labels must have shape (batch, num_classes)")
        targets = _one_hot(labels, self.num_classes)
        if self.label_smoothing:
            targets = targets * (1.0 - self.label_smoothing)
            targets += self.label_smoothing / self.num_classes
        if np.random.rand() >= self.prob:
            return images, targets
        batch, height, width, _ = images.shape
        use_cutmix = self.cutmix_alpha > 0 and (
            self.mixup_alpha <= 0 or np.random.rand() < self.switch_prob
        )
        alpha = self.cutmix_alpha if use_cutmix else self.mixup_alpha
        if alpha <= 0:
            return images, targets
        indices = (
            np.arange(batch - 1, -1, -1) if self.mode == "pair" else np.random.permutation(batch)
        )
        if self.mode == "elem":
            mixed = images.copy()
            lambdas = np.empty(batch, dtype=np.float32)
            for index in range(batch):
                lam = _as_float(np.random.beta(alpha, alpha))
                if use_cutmix:
                    top, left, bottom, right, lam = _cutmix_box(
                        height, width, lam, self.cutmix_minmax
                    )
                    mixed[index, top:bottom, left:right] = images[
                        indices[index], top:bottom, left:right
                    ]
                else:
                    mixed[index] = lam * images[index] + (1.0 - lam) * images[indices[index]]
                lambdas[index] = lam
            return mixed, lambdas[:, None] * targets + (1.0 - lambdas[:, None]) * targets[indices]
        lam = _as_float(np.random.beta(alpha, alpha))
        if use_cutmix:
            mixed = images.copy()
            top, left, bottom, right, lam = _cutmix_box(height, width, lam, self.cutmix_minmax)
            mixed[:, top:bottom, left:right] = images[indices, top:bottom, left:right]
        else:
            mixed = lam * images + (1.0 - lam) * images[indices]
        return mixed, lam * targets + (1.0 - lam) * targets[indices]


Mixup = MixupCutmix
