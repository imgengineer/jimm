"""Low-level OpenCV/NumPy image geometric and photometric augmentation primitives.

Images are RGB ``uint8`` NumPy arrays at the Grain worker boundary. Photometric
transforms follow PIL ``ImageEnhance``/``ImageOps`` semantics using OpenCV
uint8 lookup tables and blends.
"""

import math

import cv2
import numpy as np

_INTERPOLATIONS = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "box": cv2.INTER_AREA,
    "hamming": cv2.INTER_LINEAR,
    "lanczos": cv2.INTER_LANCZOS4,
}
_RANDOM_INTERPOLATIONS = ("bilinear", "bicubic")

_FILL = (128, 128, 128)
_UINT8_LUT = np.arange(256, dtype=np.uint8)
_IDENTITY_LUT = np.arange(256, dtype=np.float64)
_POSTERIZE_LUTS = tuple(
    np.bitwise_and(_UINT8_LUT, np.uint8((0xFF << (8 - bits)) & 0xFF)) for bits in range(9)
)
_SMOOTH_KERNEL = np.array([[1, 1, 1], [1, 5, 1], [1, 1, 1]], dtype=np.float32) / 13.0


class _RngAdapter:
    """Expose NumPy RandomState-style methods for Generator-backed transforms."""

    def __init__(self, rng=None):
        self._rng = (
            rng._rng if isinstance(rng, _RngAdapter) else (np.random if rng is None else rng)
        )

    def rand(self, *size):
        return self._rng.random(size or None)

    def randint(self, *args, **kwargs):
        integers = getattr(self._rng, "integers", None)
        if integers is not None:
            return integers(*args, **kwargs)
        return self._rng.randint(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._rng, name)


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid integer value: {value!r}") from exc


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid float value: {value!r}") from exc


def resolve_interpolation(interpolation="random", rng=None):
    rng = _RngAdapter(rng)
    if isinstance(interpolation, (tuple, list)):
        interpolation = interpolation[rng.randint(len(interpolation))]
    if interpolation is None or interpolation == "random":
        interpolation = _RANDOM_INTERPOLATIONS[rng.randint(len(_RANDOM_INTERPOLATIONS))]
    if isinstance(interpolation, str):
        try:
            return _INTERPOLATIONS[interpolation.lower()]
        except KeyError as exc:
            raise ValueError(f"unknown interpolation mode: {interpolation!r}") from exc
    return interpolation


str_to_interp_mode = str_to_pil_interp = resolve_interpolation


def interp_mode_to_str(mode):
    for name, value in _INTERPOLATIONS.items():
        if mode == value:
            return name
    raise ValueError(f"unknown interpolation mode: {mode!r}")


def _size(size):
    if isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise ValueError("size must be an int or (height, width)")
        return _as_int(size[0]), _as_int(size[1])
    value = _as_int(size)
    return value, value


def _rgb(image):
    array = np.asarray(image)
    if array.ndim == 2:
        array = cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    if array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ValueError("image must be HWC RGB/RGBA or HW grayscale")
    if array.shape[-1] == 4:
        array = array[..., :3]
    return np.asarray(array, dtype=np.uint8)


def _float_image(image):
    return _rgb(image).astype(np.float32) / 255.0


def _uint8_image(array):
    return np.clip(np.asarray(array) * 255.0, 0, 255).astype(np.uint8)


def random_resized_crop(
    image,
    size=224,
    scale=(0.08, 1.0),
    ratio=(3.0 / 4.0, 4.0 / 3.0),
    interpolation="random",
    rng=None,
):
    """Random area/aspect-ratio crop using OpenCV resize."""
    rng = _RngAdapter(rng)
    image = _rgb(image)
    height, width = image.shape[:2]
    area = height * width
    out_h, out_w = _size(size)
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target_area = rng.uniform(scale[0], scale[1]) * area
        aspect = math.exp(rng.uniform(log_ratio[0], log_ratio[1]))
        try:
            crop_w = _as_int(round(math.sqrt(target_area * aspect)))
            crop_h = _as_int(round(math.sqrt(target_area / aspect)))
        except (TypeError, ValueError, OverflowError, ZeroDivisionError):
            crop_w, crop_h = width, height
        if 0 < crop_w <= width and 0 < crop_h <= height:
            top = rng.randint(0, max(1, height - crop_h + 1))
            left = rng.randint(0, max(1, width - crop_w + 1))
            crop = image[top : top + crop_h, left : left + crop_w]
            return cv2.resize(
                crop, (out_w, out_h), interpolation=resolve_interpolation(interpolation, rng=rng)
            )

    input_ratio = width / height
    if input_ratio < ratio[0]:
        crop_w, crop_h = width, _as_int(round(width / ratio[0]))
    elif input_ratio > ratio[1]:
        crop_w, crop_h = _as_int(round(height * ratio[1])), height
    else:
        crop_w, crop_h = width, height
    left = max(0, (width - crop_w) // 2)
    top = max(0, (height - crop_h) // 2)
    crop = image[top : top + crop_h, left : left + crop_w]
    return cv2.resize(
        crop, (out_w, out_h), interpolation=resolve_interpolation(interpolation, rng=rng)
    )


def resize_keep_ratio(
    image, size=224, scale=(0.8, 1.0), ratio=(0.9, 1.0 / 0.9), interpolation="random", rng=None
):
    rng = _RngAdapter(rng)
    image = _rgb(image)
    target = min(_size(size)) * rng.uniform(scale[0], scale[1])
    aspect = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
    width = max(1, _as_int(round(target * math.sqrt(aspect))))
    height = max(1, _as_int(round(target / math.sqrt(aspect))))
    return cv2.resize(
        image, (width, height), interpolation=resolve_interpolation(interpolation, rng=rng)
    )


def _pad_to_size(image, target_h, target_w):
    height, width = image.shape[:2]
    if height >= target_h and width >= target_w:
        return image
    top = max(0, (target_h - height) // 2)
    bottom = max(0, target_h - height - top)
    left = max(0, (target_w - width) // 2)
    right = max(0, target_w - width - left)
    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_REFLECT_101)


def center_crop_or_pad(image, size=224):
    target_h, target_w = _size(size)
    image = _pad_to_size(_rgb(image), target_h, target_w)
    height, width = image.shape[:2]
    top = max(0, (height - target_h) // 2)
    left = max(0, (width - target_w) // 2)
    return image[top : top + target_h, left : left + target_w].copy()


def random_crop_or_pad(image, size=224, rng=None):
    rng = _RngAdapter(rng)
    target_h, target_w = _size(size)
    image = _pad_to_size(_rgb(image), target_h, target_w)
    height, width = image.shape[:2]
    top = rng.randint(0, max(1, height - target_h + 1))
    left = rng.randint(0, max(1, width - target_w + 1))
    return image[top : top + target_h, left : left + target_w].copy()


def _range(value, name):
    if value is None:
        return 0.0, 0.0
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} must be a scalar or 2-tuple")
        return _as_float(value[0]), _as_float(value[1])
    value = _as_float(value)
    return max(0.0, 1.0 - value), 1.0 + value


def _hue_range(value):
    if value is None:
        return 0.0, 0.0
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError("hue must be a scalar or 2-tuple")
        return _as_float(value[0]), _as_float(value[1])
    value = _as_float(value)
    return -value, value


def _lut(image, table):
    """Apply one rounded, saturated 256-entry table, or one table per RGB channel."""
    if table.dtype != np.uint8:
        table = np.clip(np.rint(table), 0, 255).astype(np.uint8)
    if table.ndim == 2:
        table = np.ascontiguousarray(table.T).reshape(1, 256, 3)
    return cv2.LUT(image, table)


def _blend(image, degenerate, factor):
    """PIL ``Image.blend(degenerate, image, factor)`` with uint8 saturation."""
    factor = _as_float(factor)
    return cv2.addWeighted(image, factor, degenerate, 1.0 - factor, 0.0)


def _grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _adjust_brightness(image, factor):
    """PIL ``ImageEnhance.Brightness``: blend with black."""
    return _lut(_rgb(image), _IDENTITY_LUT * _as_float(factor))


def _adjust_contrast(image, factor):
    """PIL ``ImageEnhance.Contrast``: blend with the rounded grayscale mean."""
    image = _rgb(image)
    mean = int(cv2.mean(_grayscale(image))[0] + 0.5)
    return _lut(image, mean + (_IDENTITY_LUT - mean) * _as_float(factor))


def _adjust_saturation(image, factor):
    """PIL ``ImageEnhance.Color``: blend with the grayscale image."""
    image = _rgb(image)
    return _blend(image, cv2.cvtColor(_grayscale(image), cv2.COLOR_GRAY2RGB), factor)


def _adjust_sharpness(image, factor):
    """PIL ``ImageEnhance.Sharpness``: blend with ``ImageFilter.SMOOTH``, keeping borders."""
    image = _rgb(image)
    smooth = cv2.filter2D(image, -1, _SMOOTH_KERNEL, borderType=cv2.BORDER_REPLICATE)
    smooth[[0, -1]] = image[[0, -1]]
    smooth[:, [0, -1]] = image[:, [0, -1]]
    return _blend(image, smooth, factor)


def _adjust_hue(image, factor):
    """Rotate the uint8 HSV hue channel by ``factor`` turns."""
    hsv = cv2.cvtColor(_rgb(image), cv2.COLOR_RGB2HSV_FULL)
    shift = int(_as_float(factor) * 255) % 256
    if shift:
        hsv[..., 0] += np.uint8(shift)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB_FULL)


def _auto_contrast(image):
    """PIL ``ImageOps.autocontrast``: stretch each channel's value range to [0, 255]."""
    low = image.min(axis=(0, 1)).astype(np.float64)
    high = image.max(axis=(0, 1)).astype(np.float64)
    channels = np.flatnonzero(high > low)
    if not len(channels):
        return image.copy()
    tables = np.broadcast_to(_UINT8_LUT[:, None], (256, 3)).copy()
    for channel in channels:
        scale = 255.0 / (high[channel] - low[channel])
        tables[:, channel] = np.clip(
            np.floor(_IDENTITY_LUT * scale - low[channel] * scale), 0, 255
        ).astype(np.uint8)
    return cv2.LUT(image, tables.reshape(1, 256, 3))


def _equalize(image):
    """PIL ``ImageOps.equalize``: equalize each RGB channel histogram."""
    tables = np.broadcast_to(_UINT8_LUT[:, None], (256, 3)).copy()
    for channel in range(3):
        histogram = np.bincount(image[..., channel].ravel(), minlength=256)
        used = histogram[histogram > 0]
        step = (int(used.sum()) - int(used[-1])) // 255 if len(used) > 1 else 0
        if step:
            counts = np.concatenate(([0], np.cumsum(histogram[:-1])))
            tables[:, channel] = np.clip((step // 2 + counts) // step, 0, 255).astype(np.uint8)
    return cv2.LUT(image, tables.reshape(1, 256, 3))


def _solarize(image, threshold):
    """PIL ``ImageOps.solarize``: invert values at or above ``threshold``."""
    cutoff = max(0, min(256, math.ceil(threshold)))
    if cutoff == 256:
        return image.copy()
    table = _UINT8_LUT.copy()
    table[cutoff:] = 255 - table[cutoff:]
    return cv2.LUT(image, table)


def _solarize_add(image, add, threshold=128):
    cutoff = max(0, min(256, math.ceil(threshold)))
    if cutoff == 0:
        return image.copy()
    table = _UINT8_LUT.copy()
    table[:cutoff] = np.clip(np.rint(_IDENTITY_LUT[:cutoff] + add), 0, 255).astype(np.uint8)
    return cv2.LUT(image, table)


def _posterize(image, bits):
    """PIL ``ImageOps.posterize`` keeping ``bits`` most significant bits (0-8)."""
    if bits >= 8:
        return image
    return cv2.LUT(image, _POSTERIZE_LUTS[max(0, int(bits))])


def color_jitter(
    image,
    brightness=0.0,
    contrast=0.0,
    saturation=0.0,
    hue=0.0,
    prob=None,
    random_order=True,
    rng=None,
):
    """Apply ``ColorJitter`` to a uint8 RGB image.

    Scalar brightness, contrast, and saturation values sample blend factors from
    ``[max(0, 1 - value), 1 + value]``; pairs give the factor range directly. Hue
    samples a fraction of a turn from ``[-hue, hue]``. Identity ranges are skipped.
    """
    rng = _RngAdapter(rng)
    image = _rgb(image)
    if prob is not None and rng.rand() >= prob:
        return image
    operations = [
        (_adjust_brightness, _range(brightness, "brightness"), brightness, 1.0),
        (_adjust_contrast, _range(contrast, "contrast"), contrast, 1.0),
        (_adjust_saturation, _range(saturation, "saturation"), saturation, 1.0),
        (_adjust_hue, _hue_range(hue), hue, 0.0),
    ]
    operations = [
        (operation, bounds)
        for operation, bounds, value, identity in operations
        if value is not None and bounds != (identity, identity)
    ]
    if random_order:
        rng.shuffle(operations)
    for operation, bounds in operations:
        image = operation(image, rng.uniform(*bounds))
    return image


def random_flip_left_right(image, prob=0.5, rng=None):
    rng = _RngAdapter(rng)
    image = _rgb(image)
    if prob <= 0 or rng.rand() >= prob:
        return image
    return cv2.flip(image, 1)


def random_flip_up_down(image, prob=0.0, rng=None):
    rng = _RngAdapter(rng)
    image = _rgb(image)
    if prob <= 0 or rng.rand() >= prob:
        return image
    return cv2.flip(image, 0)


def random_grayscale(image, prob=0.0, rng=None):
    rng = _RngAdapter(rng)
    image = _rgb(image)
    if prob <= 0 or rng.rand() >= prob:
        return image
    return cv2.cvtColor(_grayscale(image), cv2.COLOR_GRAY2RGB)


def gaussian_blur(image, prob=0.0, sigma=(0.1, 2.0), rng=None):
    rng = _RngAdapter(rng)
    image = _rgb(image)
    if prob <= 0 or rng.rand() >= prob:
        return image
    radius = _as_float(rng.uniform(sigma[0], sigma[1]))
    kernel = max(3, _as_int(round(radius * 6)))
    if kernel % 2 == 0:
        kernel += 1
    return cv2.GaussianBlur(image, (kernel, kernel), sigmaX=radius)


def random_erasing(
    array, prob=0.0, sl=0.02, sh=1 / 3, r1=0.3, mode="const", count=1, value=0.0, rng=None
):
    """RandomErasing for normalized HWC float images.

    Erases one to ``count`` boxes sharing an area drawn from ``[sl, sh]`` of the
    image, with log-uniform aspect ratios in ``[r1, 1 / r1]``. ``const`` fills
    with ``value`` (zero is the dataset mean after normalization), ``rand`` with
    one normal color per box, ``pixel`` with per-pixel normal noise, and ``mean``
    with the image mean.
    """
    rng = _RngAdapter(rng)
    if rng.rand() >= prob:
        return array
    height, width, channels = array.shape
    result = array.copy()
    max_count = max(1, _as_int(count))
    boxes = 1 if max_count == 1 else _as_int(rng.randint(1, max_count + 1))
    for _ in range(boxes):
        for _ in range(10):
            target_area = rng.uniform(sl, sh) * height * width / boxes
            try:
                aspect = math.exp(rng.uniform(math.log(r1), -math.log(r1)))
                erase_h = _as_int(round(math.sqrt(target_area * aspect)))
                erase_w = _as_int(round(math.sqrt(target_area / aspect)))
            except (TypeError, ValueError, OverflowError, ZeroDivisionError):
                erase_h, erase_w = 0, 0
            if 0 < erase_h < height and 0 < erase_w < width:
                top = rng.randint(0, height - erase_h + 1)
                left = rng.randint(0, width - erase_w + 1)
                if mode == "pixel":
                    fill = rng.normal(size=(erase_h, erase_w, channels))
                elif mode == "rand":
                    fill = rng.normal(size=(1, 1, channels))
                elif mode == "mean":
                    fill = result.mean(axis=(0, 1), keepdims=True)
                else:
                    fill = value
                result[top : top + erase_h, left : left + erase_w] = fill
                break
    return result
