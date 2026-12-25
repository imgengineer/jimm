"""Automated image augmentation policies: AutoAugment, RandAugment, AugMix, TrivialAugment."""

import math

import cv2
import numpy as np

from ._image_ops import (
    _FILL,
    _adjust_brightness,
    _adjust_contrast,
    _adjust_saturation,
    _adjust_sharpness,
    _as_float,
    _as_int,
    _auto_contrast,
    _equalize,
    _float_image,
    _posterize,
    _rgb,
    _RngAdapter,
    _solarize,
    _solarize_add,
    _uint8_image,
    resolve_interpolation,
)

__all__ = [
    "AugMixAugment",
    "AugmentOp",
    "AutoAugment",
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
    "rand_augment_choices",
    "rand_augment_ops",
    "rand_augment_transform",
]

_LEVEL_DENOM = 10.0

_ENHANCE_OPS = {
    "Brightness": _adjust_brightness,
    "Color": _adjust_saturation,
    "Contrast": _adjust_contrast,
    "Sharpness": _adjust_sharpness,
}


def _augmentation_strength(magnitude, hparams):
    maximum = _as_float(hparams.get("magnitude_max", _LEVEL_DENOM))
    return max(0.0, min(_as_float(magnitude), maximum)) / _LEVEL_DENOM


def _random_sign(value, rng=None):
    return -value if _RngAdapter(rng).rand() < 0.5 else value


def _warp_affine(image, data, hparams, rng):
    """PIL ``Image.transform(AFFINE, data)`` with mean-color fill.

    ``data`` maps output to input coordinates with PIL's pixel-corner origin;
    OpenCV samples at pixel centers, so the offsets shift by half a pixel.
    """
    a, b, c, d, e, f = data
    matrix = np.array(
        [[a, b, c + 0.5 * (a + b - 1.0)], [d, e, f + 0.5 * (d + e - 1.0)]], dtype=np.float64
    )
    height, width = image.shape[:2]
    interpolation = resolve_interpolation(hparams.get("interpolation", "random"), rng=rng)
    fill = tuple(_as_int(value) for value in hparams.get("img_mean", _FILL))
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=interpolation | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill,
    )


def _auto_rotate(image, level, hparams, rng):
    height, width = image.shape[:2]
    angle = -math.radians(_random_sign(30.0 * level, rng))
    cos, sin = math.cos(angle), math.sin(angle)
    center_x, center_y = width / 2.0, height / 2.0
    offset_x = center_x - cos * center_x - sin * center_y
    offset_y = center_y + sin * center_x - cos * center_y
    return _warp_affine(image, (cos, sin, offset_x, -sin, cos, offset_y), hparams, rng)


def _auto_shear(image, name, level, hparams, rng):
    factor = _random_sign(0.3 * level, rng)
    data = (
        (1.0, 0.0, 0.0, factor, 1.0, 0.0) if name == "ShearY" else (1.0, factor, 0.0, 0.0, 1.0, 0.0)
    )
    return _warp_affine(image, data, hparams, rng)


def _auto_translate(image, name, level, hparams, rng):
    height, width = image.shape[:2]
    if name.endswith("Rel"):
        pixels = _random_sign(level * _as_float(hparams.get("translate_pct", 0.45)), rng)
        pixels *= width if name == "TranslateXRel" else height
    else:
        pixels = _random_sign(level * _as_float(hparams.get("translate_const", 250)), rng)
    x, y = (pixels, 0.0) if name.startswith("TranslateX") else (0.0, pixels)
    return _warp_affine(image, (1.0, 0.0, x, 0.0, 1.0, y), hparams, rng)


_SIMPLE_AUTO_OPS = {
    "AutoContrast": lambda img, level, hp, rng: _auto_contrast(img),
    "Equalize": lambda img, level, hp, rng: _equalize(img),
    "Invert": lambda img, level, hp, rng: cv2.bitwise_not(img),
    "Solarize": lambda img, level, hp, rng: _solarize(img, min(256, int(level * 256))),
    "SolarizeIncreasing": lambda img, level, hp, rng: _solarize(
        img, 256 - min(256, int(level * 256))
    ),
    "SolarizeAdd": lambda img, level, hp, rng: _solarize_add(img, min(128, int(level * 110))),
    "Posterize": lambda img, level, hp, rng: _posterize(img, int(level * 4)),
    "PosterizeIncreasing": lambda img, level, hp, rng: _posterize(img, 4 - int(level * 4)),
    "PosterizeOriginal": lambda img, level, hp, rng: _posterize(img, int(level * 4) + 4),
    "Desaturate": lambda img, level, hp, rng: _adjust_saturation(
        img, 1.0 - min(1.0, 0.5 + 0.5 * level)
    ),
    "GaussianBlur": lambda img, level, hp, rng: cv2.GaussianBlur(
        img, (0, 0), sigmaX=min(2.0, 0.1 + 1.9 * level)
    ),
    "GaussianBlurRand": lambda img, level, hp, rng: cv2.GaussianBlur(
        img, (0, 0), sigmaX=_as_float(rng.uniform(*sorted((0.1, 2.0 * min(1.0, level)))))
    ),
    "Rotate": _auto_rotate,
}


def _auto_op(image, name, magnitude, hparams, rng=None):
    """Apply one AutoAugment operation with its magnitude-to-argument mapping."""
    rng = _RngAdapter(rng)
    image = _rgb(image)
    level = _augmentation_strength(magnitude, hparams)
    if (handler := _SIMPLE_AUTO_OPS.get(name)) is not None:
        return handler(image, level, hparams, rng)
    base = name.removesuffix("Increasing")
    if base in _ENHANCE_OPS:
        factor = (
            max(0.1, 1.0 + _random_sign(0.9 * level, rng))
            if name.endswith("Increasing")
            else 1.8 * level + 0.1
        )
        return _ENHANCE_OPS[base](image, factor)
    if name in ("ShearX", "ShearY"):
        return _auto_shear(image, name, level, hparams, rng)
    if name in ("TranslateX", "TranslateY", "TranslateXRel", "TranslateYRel"):
        return _auto_translate(image, name, level, hparams, rng)
    raise ValueError(f"unknown augmentation operation: {name}")


class AugmentOp:
    def __init__(self, name, prob=0.5, magnitude=10.0, hparams=None):
        self.name = name
        self.prob = _as_float(prob)
        self.magnitude = _as_float(magnitude)
        self.hparams = dict(hparams or {})

    def __call__(self, image, rng=None):
        rng = _RngAdapter(rng)
        if self.prob < 1.0 and rng.rand() >= self.prob:
            return image
        magnitude = self.magnitude
        std = self.hparams.get("magnitude_std", 0.0)
        if std == math.inf:
            magnitude = rng.uniform(0.0, magnitude)
        elif std:
            magnitude = rng.normal(magnitude, std)
        return _auto_op(image, self.name, magnitude, self.hparams, rng=rng)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(name={self.name!r}, prob={self.prob}, "
            f"magnitude={self.magnitude})"
        )


# Searched AutoAugment policies and automated policy builders.
_V0_POLICY = [
    [("Equalize", 0.8, 1), ("ShearY", 0.8, 4)],
    [("Color", 0.4, 9), ("Equalize", 0.6, 3)],
    [("Color", 0.4, 1), ("Rotate", 0.6, 8)],
    [("Solarize", 0.8, 3), ("Equalize", 0.4, 7)],
    [("Solarize", 0.4, 2), ("Solarize", 0.6, 2)],
    [("Color", 0.2, 0), ("Equalize", 0.8, 8)],
    [("Equalize", 0.4, 8), ("SolarizeAdd", 0.8, 3)],
    [("ShearX", 0.2, 9), ("Rotate", 0.6, 8)],
    [("Color", 0.6, 1), ("Equalize", 1.0, 2)],
    [("Invert", 0.4, 9), ("Rotate", 0.6, 0)],
    [("Equalize", 1.0, 9), ("ShearY", 0.6, 3)],
    [("Color", 0.4, 7), ("Equalize", 0.6, 0)],
    [("Posterize", 0.4, 6), ("AutoContrast", 0.4, 7)],
    [("Solarize", 0.6, 8), ("Color", 0.6, 9)],
    [("Solarize", 0.2, 4), ("Rotate", 0.8, 9)],
    [("Rotate", 1.0, 7), ("TranslateYRel", 0.8, 9)],
    [("ShearX", 0.0, 0), ("Solarize", 0.8, 4)],
    [("ShearY", 0.8, 0), ("Color", 0.6, 4)],
    [("Color", 1.0, 0), ("Rotate", 0.6, 2)],
    [("Equalize", 0.8, 4), ("Equalize", 0.0, 8)],
    [("Equalize", 1.0, 4), ("AutoContrast", 0.6, 2)],
    [("ShearY", 0.4, 7), ("SolarizeAdd", 0.6, 7)],
    [("Posterize", 0.8, 2), ("Solarize", 0.6, 10)],
    [("Solarize", 0.6, 8), ("Equalize", 0.6, 1)],
    [("Color", 0.8, 6), ("Rotate", 0.4, 5)],
]
_ORIGINAL_POLICY = [
    [("PosterizeOriginal", 0.4, 8), ("Rotate", 0.6, 9)],
    [("Solarize", 0.6, 5), ("AutoContrast", 0.6, 5)],
    [("Equalize", 0.8, 8), ("Equalize", 0.6, 3)],
    [("PosterizeOriginal", 0.6, 7), ("PosterizeOriginal", 0.6, 6)],
    [("Equalize", 0.4, 7), ("Solarize", 0.2, 4)],
    [("Equalize", 0.4, 4), ("Rotate", 0.8, 8)],
    [("Solarize", 0.6, 3), ("Equalize", 0.6, 7)],
    [("PosterizeOriginal", 0.8, 5), ("Equalize", 1.0, 2)],
    [("Rotate", 0.2, 3), ("Solarize", 0.6, 8)],
    [("Equalize", 0.6, 8), ("PosterizeOriginal", 0.4, 6)],
    [("Rotate", 0.8, 8), ("Color", 0.4, 0)],
    [("Rotate", 0.4, 9), ("Equalize", 0.6, 2)],
    [("Equalize", 0.0, 7), ("Equalize", 0.8, 8)],
    [("Invert", 0.6, 4), ("Equalize", 1.0, 8)],
    [("Color", 0.6, 4), ("Contrast", 1.0, 8)],
    [("Rotate", 0.8, 8), ("Color", 1.0, 2)],
    [("Color", 0.8, 8), ("Solarize", 0.8, 7)],
    [("Sharpness", 0.4, 7), ("Invert", 0.6, 8)],
    [("ShearX", 0.6, 5), ("Equalize", 1.0, 9)],
    [("Color", 0.4, 0), ("Equalize", 0.6, 3)],
    [("Equalize", 0.4, 7), ("Solarize", 0.2, 4)],
    [("Solarize", 0.6, 5), ("AutoContrast", 0.6, 5)],
    [("Invert", 0.6, 4), ("Equalize", 1.0, 8)],
    [("Color", 0.6, 4), ("Contrast", 1.0, 8)],
    [("Equalize", 0.8, 8), ("Equalize", 0.6, 3)],
]


def _policy_ops(policy, hparams=None):
    config = dict(hparams or {})
    return [
        [AugmentOp(name, probability, magnitude, config) for name, probability, magnitude in row]
        for row in policy
    ]


def _replace_policy_op(policy, old, new):
    return [
        [
            (new if name == old else name, probability, magnitude)
            for name, probability, magnitude in row
        ]
        for row in policy
    ]


def auto_augment_policy_v0(hparams=None):
    return _policy_ops(_V0_POLICY, hparams)


def auto_augment_policy_v0r(hparams=None):
    return _policy_ops(_replace_policy_op(_V0_POLICY, "Posterize", "PosterizeIncreasing"), hparams)


def auto_augment_policy_original(hparams=None):
    return _policy_ops(_ORIGINAL_POLICY, hparams)


def auto_augment_policy_originalr(hparams=None):
    return _policy_ops(
        _replace_policy_op(_ORIGINAL_POLICY, "PosterizeOriginal", "PosterizeIncreasing"), hparams
    )


def auto_augment_policy_3a(hparams=None):
    policy = [[("Solarize", 1.0, 5)], [("Desaturate", 1.0, 10)], [("GaussianBlurRand", 1.0, 10)]]
    return _policy_ops(policy, hparams)


def auto_augment_policy(name="v0", hparams=None):
    policies = {
        "v0": auto_augment_policy_v0,
        "v0r": auto_augment_policy_v0r,
        "original": auto_augment_policy_original,
        "originalr": auto_augment_policy_originalr,
        "3a": auto_augment_policy_3a,
    }
    try:
        return policies[name](hparams)
    except KeyError as exc:
        raise ValueError(f"unknown AutoAugment policy: {name}") from exc


class AutoAugment:
    def __init__(self, policy, hparams=None):
        self.policy = policy
        self.hparams = dict(hparams or {})

    def __call__(self, image, rng=None):
        rng = _RngAdapter(rng)
        row = self.policy[rng.randint(len(self.policy))]
        for op in row:
            if isinstance(op, AugmentOp):
                image = op(image, rng=rng)
            else:
                name, probability, magnitude = op
                image = AugmentOp(name, probability, magnitude, self.hparams)(image, rng=rng)
        return image

    def __repr__(self):
        return f"{self.__class__.__name__}(policy={self.policy!r})"


def auto_augment_transform(config_str="v0", hparams=None):
    parts = config_str.split("-")
    config = dict(hparams or {})
    for part in parts[1:]:
        if part.startswith("mstd"):
            config["magnitude_std"] = _as_float(part[4:])
        elif part:
            raise ValueError(f"unknown AutoAugment config section: {part}")
    return AutoAugment(auto_augment_policy(parts[0], config), config)


_RAND_TRANSFORMS = [
    "AutoContrast",
    "Equalize",
    "Invert",
    "Rotate",
    "Posterize",
    "Solarize",
    "SolarizeAdd",
    "Color",
    "Contrast",
    "Brightness",
    "Sharpness",
    "ShearX",
    "ShearY",
    "TranslateXRel",
    "TranslateYRel",
]
_RAND_INCREASING_TRANSFORMS = [
    "AutoContrast",
    "Equalize",
    "Invert",
    "Rotate",
    "PosterizeIncreasing",
    "SolarizeIncreasing",
    "SolarizeAdd",
    "ColorIncreasing",
    "ContrastIncreasing",
    "BrightnessIncreasing",
    "SharpnessIncreasing",
    "ShearX",
    "ShearY",
    "TranslateXRel",
    "TranslateYRel",
]
_RAND_3A = ["SolarizeIncreasing", "Desaturate", "GaussianBlur"]
_RAND_WEIGHTED_3A = {
    "SolarizeIncreasing": 6,
    "Desaturate": 6,
    "GaussianBlur": 6,
    "Rotate": 3,
    "ShearX": 2,
    "ShearY": 2,
    "PosterizeIncreasing": 1,
    "AutoContrast": 1,
    "ColorIncreasing": 1,
    "SharpnessIncreasing": 1,
    "ContrastIncreasing": 1,
    "BrightnessIncreasing": 1,
    "Equalize": 1,
    "Invert": 1,
}
_RAND_WEIGHTED_0 = {
    "Rotate": 3,
    "ShearX": 2,
    "ShearY": 2,
    "TranslateXRel": 1,
    "TranslateYRel": 1,
    "ColorIncreasing": 0.25,
    "SharpnessIncreasing": 0.25,
    "AutoContrast": 0.25,
    "SolarizeIncreasing": 0.05,
    "SolarizeAdd": 0.05,
    "ContrastIncreasing": 0.05,
    "BrightnessIncreasing": 0.05,
    "Equalize": 0.05,
    "PosterizeIncreasing": 0.05,
    "Invert": 0.05,
}
_AUGMIX_TRANSFORMS = [
    "AutoContrast",
    "ColorIncreasing",
    "ContrastIncreasing",
    "BrightnessIncreasing",
    "SharpnessIncreasing",
    "Equalize",
    "Rotate",
    "PosterizeIncreasing",
    "SolarizeIncreasing",
    "ShearX",
    "ShearY",
    "TranslateXRel",
    "TranslateYRel",
]
_RAND_OPS = _RAND_TRANSFORMS


def _weighted_transforms(transforms):
    if not transforms:
        raise ValueError("weighted transforms must not be empty")
    names, weights = zip(*transforms.items())
    weights = np.asarray(weights, dtype=np.float64)
    total = weights.sum()
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or total <= 0:
        raise ValueError("transform weights must be finite, non-negative, and not all zero")
    weights /= total
    return list(names), weights


def _set_magnitude_std(config, value):
    value = _as_float(value)
    config["magnitude_std"] = math.inf if value > 100 else value


def rand_augment_choices(name, increasing=True):
    if name == "weights":
        return _RAND_WEIGHTED_0
    if name == "3aw":
        return _RAND_WEIGHTED_3A
    if name == "3a":
        return _RAND_3A
    return _RAND_INCREASING_TRANSFORMS if increasing else _RAND_TRANSFORMS


def rand_augment_ops(magnitude=10.0, prob=0.5, hparams=None, transforms=None):
    if transforms is None:
        transforms = _RAND_TRANSFORMS
    if isinstance(transforms, dict):
        transforms, _ = _weighted_transforms(transforms)
    return [AugmentOp(name, prob=prob, magnitude=magnitude, hparams=hparams) for name in transforms]


class RandAugment:
    def __init__(self, ops, num_layers=2, choice_weights=None):
        self.ops = ops
        self.num_layers = _as_int(num_layers)
        self.choice_weights = choice_weights

    def __call__(self, image, rng=None):
        rng = _RngAdapter(rng)
        count = min(max(self.num_layers, 0), len(self.ops))
        if count == 0:
            return image
        indices = rng.choice(
            len(self.ops), count, replace=self.choice_weights is None, p=self.choice_weights
        )
        for index in np.atleast_1d(indices):
            image = self.ops[_as_int(index)](image, rng=rng)
        return image

    def __repr__(self):
        return f"{self.__class__.__name__}(n={self.num_layers}, ops={self.ops!r})"


def rand_augment_transform(config_str="rand-m9-n2", hparams=None, transforms=None):
    magnitude, layers, prob = 10, 2, 0.5
    increasing = False
    config = dict(hparams or {})
    for part in config_str.split("-")[1:]:
        if part.startswith("mstd"):
            _set_magnitude_std(config, part[4:])
        elif part.startswith("mmax"):
            config["magnitude_max"] = _as_float(part[4:])
        elif part.startswith("inc"):
            increasing = bool(_as_int(part[3:] or 1))
        elif part.startswith("t"):
            if transforms is None:
                transforms = part[1:]
        elif part.startswith("m"):
            magnitude = _as_float(part[1:])
        elif part.startswith("n"):
            layers = _as_int(part[1:])
        elif part.startswith("p"):
            prob = _as_float(part[1:])
        elif part:
            raise ValueError(f"unknown RandAugment config section: {part}")
    if isinstance(transforms, str):
        transforms = rand_augment_choices(transforms, increasing)
    elif transforms is None:
        transforms = _RAND_INCREASING_TRANSFORMS if increasing else _RAND_TRANSFORMS
    weights = None
    if isinstance(transforms, dict):
        transforms, weights = _weighted_transforms(transforms)
    ops = rand_augment_ops(magnitude, prob, config, transforms)
    return RandAugment(ops, layers, weights)


class TrivialAugmentWide:
    def __init__(self, hparams=None):
        self.hparams = dict(hparams or {})

    def __call__(self, image, rng=None):
        rng = _RngAdapter(rng)
        name = _RAND_OPS[rng.randint(len(_RAND_OPS))]
        magnitude = _as_float(rng.uniform(0, 10))
        return AugmentOp(name, prob=1.0, magnitude=magnitude, hparams=self.hparams)(image, rng=rng)


def augmix_ops(magnitude=10.0, hparams=None, transforms=None):
    if transforms is None:
        transforms = _AUGMIX_TRANSFORMS
    if isinstance(transforms, dict):
        transforms = list(transforms)
    return [AugmentOp(name, prob=1.0, magnitude=magnitude, hparams=hparams) for name in transforms]


class AugMixAugment:
    def __init__(self, ops, alpha=1.0, width=3, depth=-1, blended=False):
        self.ops = ops
        self.alpha = _as_float(alpha)
        self.width = _as_int(width)
        self.depth = _as_int(depth)
        self.blended = bool(blended)

    def __call__(self, image, rng=None):
        rng = _RngAdapter(rng)
        weights = rng.dirichlet([self.alpha] * self.width)
        mix = _as_float(rng.beta(self.alpha, self.alpha))
        base = _float_image(image)  # one conversion shared by all blends
        mixed = np.zeros_like(base)
        for weight in weights:
            depth = self.depth if self.depth > 0 else rng.randint(1, 4)
            result = image
            for index in rng.choice(len(self.ops), depth, replace=True):
                result = self.ops[_as_int(index)](result, rng=rng)
            mixed += weight * _float_image(result)
        return _uint8_image((1.0 - mix) * base + mix * mixed)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(alpha={self.alpha}, width={self.width}, "
            f"depth={self.depth}, blended={self.blended})"
        )


def augment_and_mix_transform(config_str="augmix-m3-w3", hparams=None, transforms=None):
    magnitude, width, depth, alpha, blended = 3.0, 3, -1, 1.0, False
    config = dict(hparams or {})
    parts = iter(config_str.split("-")[1:])
    for part in parts:
        if part.startswith("mstd"):
            _set_magnitude_std(config, part[4:])
        elif part.startswith("m"):
            magnitude = _as_float(part[1:])
        elif part.startswith("w"):
            width = _as_int(part[1:])
        elif part.startswith("d"):
            # The negative sign in d-1 is also a configuration delimiter.
            depth = _as_int(part[1:] if part != "d" else "-" + next(parts, ""))
        elif part.startswith("a"):
            alpha = _as_float(part[1:])
        elif part.startswith("b"):
            blended = bool(_as_int(part[1:] or 1))
        elif part:
            raise ValueError(f"unknown AugMix config section: {part}")
    config.setdefault("magnitude_std", math.inf)
    ops = augmix_ops(magnitude, config, transforms)
    return AugMixAugment(ops, alpha=alpha, width=width, depth=depth, blended=blended)


def build_auto_augment(config, hparams=None):
    if not config or str(config).lower() in ("none", "off"):
        return None
    config = str(config)
    if config.startswith("rand"):
        return rand_augment_transform(config, hparams)
    if config.startswith("augmix"):
        return augment_and_mix_transform(config, hparams)
    if config.startswith(("ta", "trivial")):
        return TrivialAugmentWide(hparams)
    return auto_augment_transform(config, hparams)
