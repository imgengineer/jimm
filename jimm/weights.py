"""Weights conversion and pretrained checkpoint loading for jimm models.

Converts standard PyTorch/timm weight formats into JAX/Flax NNX native layout:
  - Conv2D weights: PyTorch (Out, In, H, W) -> JAX (H, W, In, Out)
  - Linear weights: PyTorch (Out, In) -> JAX (In, Out)
  - Parameter paths: PyTorch hierarchical keys -> Flax NNX attribute trees
"""

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from flax import nnx

__all__ = ["load_pretrained", "load_state_dict"]


_KEY_REPLACEMENTS = (
    # ResNet / ConvNeXt stage mapping
    ("layer1.", "stages.0."),
    ("layer2.", "stages.1."),
    ("layer3.", "stages.2."),
    ("layer4.", "stages.3."),
    # Shortcuts / downsamples
    ("downsample.0.", "shortcut.conv."),
    ("downsample.1.", "shortcut.bn."),
    ("downsample.", "shortcut."),
    # Batch norm running stats
    ("running_mean", "mean"),
    ("running_var", "var"),
    # ViT / Transformer layers
    ("transformer.layers.", "blocks."),
    ("layers.", "blocks."),
)
_KERNEL_HINTS = ("conv", "fc", "head", "qkv", "proj", "stem", "mlp", "classifier")
_SCALE_HINTS = ("bn", "norm")


def _convert_key(k: str) -> list[str]:
    """Map a PyTorch state_dict parameter key to Flax NNX path parts."""
    for old, new in _KEY_REPLACEMENTS:
        k = k.replace(old, new)
    parts = k.split(".")
    if parts[-1] == "weight":
        if any(hint in k for hint in _KERNEL_HINTS):
            parts[-1] = "kernel"
        elif any(hint in k for hint in _SCALE_HINTS):
            parts[-1] = "scale"
    return parts


def _convert_tensor(k: str, v: np.ndarray | Any, *, target_attr: str | None = None) -> np.ndarray:
    """Convert tensor layout from PyTorch (OIHW / OI) to JAX (HWIO / IO)."""
    a = np.asarray(v)
    # 4D Conv: PyTorch (O, I, H, W) -> JAX (H, W, I, O)
    if a.ndim == 4:
        return a.transpose(2, 3, 1, 0)
    # 2D Linear: PyTorch (O, I) -> JAX (I, O)
    attr = target_attr if target_attr is not None else _convert_key(k)[-1]
    if a.ndim == 2 and attr == "kernel":
        return a.T
    return a


def _resolve_variable(model: nnx.Module, parts: list[str]) -> nnx.Variable | None:
    curr: Any = model
    for part in parts[:-1]:
        if part.isdigit():
            idx = int(part)
            if not isinstance(curr, (list, nnx.List)) or idx >= len(curr):
                return None
            curr = curr[idx]
        elif hasattr(curr, part):
            curr = getattr(curr, part)
        else:
            return None
    node = getattr(curr, parts[-1], None)
    return node if isinstance(node, nnx.Variable) else None


def load_state_dict(
    model: nnx.Module,
    state_dict: dict[str, Any],
    strict: bool = False,
) -> tuple[list[str], list[str]]:
    """Load a dictionary of PyTorch-style parameter arrays into an NNX model.

    Args:
        model: Live Flax NNX model instance.
        state_dict: Parameter dictionary mapping key strings to arrays.
        strict: If True, raises when encountering missing or unmatched parameters.

    Returns:
        Tuple of (loaded_keys, missing_keys).
    """
    loaded: list[str] = []
    missing: list[str] = []
    updates: list[tuple[str, nnx.Variable, Any]] = []

    for k, v in state_dict.items():
        parts = _convert_key(k)
        node = _resolve_variable(model, parts)
        if node is None:
            missing.append(k)
            continue

        converted_v = _convert_tensor(k, v, target_attr=parts[-1])
        target = node.get_value()
        value = jnp.asarray(converted_v, dtype=getattr(target, "dtype", None))
        if value.ndim == 4 and value.shape[:2] == (1, 1) and getattr(target, "ndim", 0) == 2:
            value = value[0, 0]  # a 1x1 conv kernel loaded into a Linear (SE, LeViT conv)
        if not hasattr(target, "shape") or target.shape == value.shape:
            updates.append((k, node, value))
        else:
            missing.append(k)

    if strict:
        supplied = {id(node) for _, node, _ in updates}
        absent = [
            ".".join(map(str, path))
            for path, node in nnx.graph.iter_graph(model)
            if isinstance(node, (nnx.Param, nnx.BatchStat)) and id(node) not in supplied
        ]
        if missing or absent:
            raise RuntimeError(
                f"Failed to load weights strictly: unmatched keys: {missing[:10]}; "
                f"missing model parameters/statistics: {absent[:10]}"
            )

    for key, node, value in updates:
        node.set_value(value)
        loaded.append(key)

    return loaded, missing


def load_pretrained(
    model: nnx.Module,
    checkpoint_path: str,
) -> tuple[list[str], list[str]]:
    """Load pretrained model weights from a local `.npz` archive.

    Args:
        model: Target Flax NNX model.
        checkpoint_path: Path to `.npz` weight file.

    Returns:
        Tuple of (loaded_keys, missing_keys).
    """
    checkpoint = Path(checkpoint_path).expanduser()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not checkpoint.is_file() or checkpoint.suffix.lower() != ".npz":
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path} (expected .npz)")
    with np.load(checkpoint) as data:
        state_dict = {k: data[k] for k in data.files}
    return load_state_dict(model, state_dict)
