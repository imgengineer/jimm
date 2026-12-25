"""Distributed training entry: Optax + Flax NNX + Grain + Orbax.

Supports:
  - Single-device training (1 GPU / CPU)
  - Single-node multi-GPU data-parallel training (DDP with SPMD Data Mesh)
  - Multi-node multi-GPU distributed data-parallel training (Multi-host JAX + Grain Sharding)
  - FSDP (Fully Sharded Data Parallel / ZeRO-3 parameter and optimizer state sharding)
  - MaxText / MaxDiffusion style async Host-to-Device prefetching (double buffering)
  - XLA compilation timing, steady-state throughput (img/s, step_time) & JAX profiler integration

Examples:
  # Standard DDP on all available GPUs on the node:
  python -m jimm.train --model resnet50 --data-dir /path/to/imagenet --epochs 90

  # Keep only the 3 most recent epoch checkpoints (plus the best-val-accuracy one):
  python -m jimm.train --model resnet50 --data-dir /path/to/imagenet --epochs 90 --max-to-keep 3

  # Resume an interrupted run from the latest checkpoint under --output:
  python -m jimm.train --model resnet50 --data-dir /path/to/imagenet --epochs 90 --resume

  # FSDP mode (ZeRO-3: shards weights and optimizer states across devices to save memory):
  python -m jimm.train --model eva02_large_patch14_224 --data-dir /path/to/imagenet --fsdp

  # Multi-node training (e.g. Node 0 of 2 nodes, 8 GPUs each):
  python -m jimm.train --model convnext_tiny --data-dir /path/to/imagenet \\
      --dist-coordinator-address 192.168.1.100:12345 --dist-num-processes 2 --dist-process-id 0

  # Profile execution with JAX profiler / Perfetto:
  python -m jimm.train --model resnet50 --data-dir /path/to/imagenet --profile-step 5 --profile-dir ./profiles

Structure: argument parsing lives in :mod:`jimm.train_cli`, mixed-precision
helpers in :mod:`jimm.amp`, device-side batch preprocessing in
:mod:`jimm.preprocess`, and the host-to-device prefetch loop in
:mod:`jimm.prefetch`; this module owns the distributed setup and the compiled
train/eval step functions.
"""

import functools
import gc
import os
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml
from flax import nnx

from .amp import (
    DynamicLossScale,
    LossScaleState,
    forward_with_precision,
    resolve_amp_dtype,
)
from .attention import set_attention_autotuning
from .checkpoint import CheckpointManager
from .compilation import configure_compilation_cache
from .data import MixupCutmix, create_loader
from .loss import _cross_entropy_losses, cross_entropy
from .optim import create_optimizer, make_optimizer
from .prefetch import prefetch_stream
from .preprocess import ImagePreprocess, mixup_cutmix, preprocess_images
from .registry import create_model
from .train_cli import parse_args

_forward_with_precision = forward_with_precision

__all__ = [
    "DynamicLossScale",
    "ImagePreprocess",
    "LossScaleState",
    "StepMetrics",
    "create_optimizer",
    "cross_entropy",
    "eval_step",
    "fsdp_shard_model",
    "init_distributed",
    "main",
    "make_cached_eval_step",
    "make_cached_train_step",
    "make_optimizer",
    "prefetch_to_device",
    "resolve_amp_dtype",
    "train_step",
    "train_step_with_metrics",
]


class StepMetrics(NamedTuple):
    """Structured metrics returned by training step."""

    loss: jax.Array
    accuracy: jax.Array
    grad_norm: jax.Array


def init_distributed(coordinator_address=None, num_processes=None, process_id=None):
    """Initializes multi-node JAX distributed cluster if configured."""
    if coordinator_address is not None:
        jax.distributed.initialize(
            coordinator_address=coordinator_address,
            num_processes=num_processes,
            process_id=process_id,
        )
    elif "JAX_COORDINATOR_ADDRESS" in os.environ or "SLURM_JOB_ID" in os.environ:
        try:
            jax.distributed.initialize()
        except Exception as e:
            if jax.process_index() == 0:
                print(f"[Warning] Auto jax.distributed.initialize() skipped: {e}")


def _fsdp_sharding(val, mesh, mesh_axis):
    num_devices = len(mesh.devices)
    P = jax.sharding.PartitionSpec
    if val.shape[0] % num_devices == 0:
        spec = P(mesh_axis, *(None,) * (val.ndim - 1))
    elif val.ndim == 4 and val.shape[-1] % num_devices == 0:
        # Shard 4D Conv kernels (H, W, In, Out) along the output channel axis
        spec = P(None, None, None, mesh_axis)
    else:
        spec = P()  # replicate if leading dimension is not evenly divisible
    return jax.sharding.NamedSharding(mesh, spec)


def fsdp_shard_model(model_or_opt, mesh, mesh_axis="data"):
    """Shards parameters and optimizer states across the mesh axis (ZeRO-3 / FSDP)."""

    def _shard(val):
        if isinstance(val, (jax.Array, np.ndarray)) and val.ndim >= 1:
            return jax.device_put(val, _fsdp_sharding(val, mesh, mesh_axis))
        return val

    nnx.update(model_or_opt, jax.tree.map(_shard, nnx.state(model_or_opt)))


def prefetch_to_device(
    data_iter, data_sharding, label_sharding, prefetch_size=2, mask_sharding=None
):
    """Asynchronously prefetches and shards host data onto devices (double buffering).

    MaxText/MaxDiffusion pattern: overlaps host CPU data loading/decoding & Host-to-Device (H2D)
    transfer with on-device accelerator execution, preventing GPU/TPU idle starvation bubbles.
    """
    if (
        isinstance(prefetch_size, bool)
        or not isinstance(prefetch_size, (int, np.integer))
        or prefetch_size <= 0
    ):
        raise ValueError("prefetch_size must be a positive integer")

    def _put(batch):
        images = jax.make_array_from_process_local_data(data_sharding, batch["image"])
        labels = jax.make_array_from_process_local_data(label_sharding, batch["label"])
        if mask_sharding is not None:
            valid = jax.make_array_from_process_local_data(mask_sharding, batch["valid"])
            return images, labels, valid
        return images, labels

    yield from prefetch_stream(data_iter, _put, prefetch_size)


def _accuracy(logits, labels):
    target = jnp.argmax(labels, axis=-1) if labels.ndim == logits.ndim else labels
    return jnp.mean(jnp.argmax(logits, -1) == target)


def _validate_batch(images, labels, *, allow_accum=False):
    if allow_accum and images.ndim == 5:
        if images.shape[0] <= 0 or images.shape[-1] != 3:
            raise ValueError("accumulated images must have (K, B, H, W, 3) shape with K > 0")
        if labels.ndim not in (2, 3) or images.shape[:2] != labels.shape[:2]:
            raise ValueError(
                "accumulated labels must have (K, B) or (K, B, C) shape matching images"
            )
        return
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("images must have NHWC shape with three channels")
    if labels.ndim not in (1, 2) or images.shape[0] != labels.shape[0]:
        raise ValueError("labels must be 1-D or 2-D and match the image batch size")


def _mean_metrics(losses, accuracies, counts=None):
    """Return finite mean loss/accuracy, optionally weighted by batch size."""
    if not losses or len(losses) != len(accuracies):
        raise ValueError("losses and accuracies must be non-empty and have equal length")
    metrics = jnp.stack((jnp.stack(losses), jnp.stack(accuracies)))
    if counts is None:
        values = np.asarray(jax.device_get(metrics.mean(axis=1)))
    else:
        invalid_msg = "counts must contain one positive finite value per batch"
        if len(counts) != len(losses) or any(jnp.ndim(count) != 0 for count in counts):
            raise ValueError(invalid_msg)
        if any(isinstance(count, jax.Array) for count in counts):
            device_weights = jnp.stack([jnp.asarray(c, dtype=jnp.float32) for c in counts])
            valid_counts = jnp.all(jnp.isfinite(device_weights)) & jnp.all(device_weights > 0)
            means = (metrics * device_weights).sum(axis=1) / device_weights.sum()
            values, counts_ok = jax.device_get((means, valid_counts))
            if not bool(counts_ok):
                raise ValueError(invalid_msg)
            values = np.asarray(values)
        else:
            weights = np.asarray(counts, dtype=np.float32)
            if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
                raise ValueError(invalid_msg)
            device_weights = jnp.asarray(weights)
            values = np.asarray(
                jax.device_get((metrics * device_weights).sum(axis=1) / device_weights.sum())
            )
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("non-finite epoch metrics")
    return float(values[0]), float(values[1])


def _snapshot_state(node, *filters):
    """Capture a detached pytree of current array references before in-place NNX mutations."""
    return jax.tree.map(lambda x: x, nnx.state(node, *filters))


def _prepare_batch(images, labels, preprocess, mixup, rng):
    images = preprocess_images(images, preprocess, rng, training=True)
    if mixup is not None:
        if rng is None:
            raise ValueError("rng is required when mixup or cutmix is enabled")
        images, labels = mixup_cutmix(images, labels, rng, mixup)
    return images, labels


def _value_and_grad(model, images, labels, smoothing, amp, scale):
    def loss_fn(m):
        logits = forward_with_precision(m, images, amp)
        loss = cross_entropy(logits, labels, smoothing)
        scaled = loss if scale is None else loss * scale
        return scaled, (loss, logits)

    (_, (loss, logits)), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    return loss, logits, grads


def _apply_optimizer_step(model, optimizer, grads, loss, old_batch_stats, loss_scale):
    if loss_scale is None:
        optimizer.update(model, grads)
        return grads
    inv_scale = jnp.reciprocal(loss_scale.scale[...])
    grads = jax.tree.map(lambda g: g.astype(jnp.float32) * inv_scale, grads)
    grads_finite = jax.tree.reduce(
        lambda a, b: a & b,
        jax.tree.map(lambda g: jnp.all(jnp.isfinite(g)), grads),
        jnp.isfinite(loss),
    )
    old_params = _snapshot_state(model, nnx.Param)
    old_opt = _snapshot_state(optimizer)
    safe_grads = jax.tree.map(lambda g: jnp.where(grads_finite, g, jnp.zeros_like(g)), grads)
    optimizer.update(model, safe_grads)

    def _select(new_state, old_state):
        return jax.tree.map(
            lambda new, old: jnp.where(grads_finite, new, old), new_state, old_state
        )

    nnx.update(model, _select(nnx.state(model, nnx.Param), old_params))
    if old_batch_stats:
        nnx.update(model, _select(nnx.state(model, nnx.BatchStat), old_batch_stats))
    nnx.update(optimizer, _select(nnx.state(optimizer), old_opt))
    loss_scale.update(grads_finite)
    return grads


def _accum_gradients(model, images, labels, smoothing, amp, mixup, rng, preprocess, scale):
    """Accumulate gradients and metrics over ``images.shape[0]`` micro-batches via ``lax.scan``."""
    num_micro = images.shape[0]
    graphdef, params, other_state = nnx.split(model, nnx.Param, ...)
    init_carry = (
        jax.tree.map(jnp.zeros_like, params),
        other_state,
        jnp.zeros((), jnp.float32),
        jnp.zeros((), jnp.float32),
    )

    def accum_body(carry, micro):
        g_acc, curr_other, l_acc, a_acc = carry
        micro_images, micro_labels, micro_idx = micro
        micro_rng = None if rng is None else jax.random.fold_in(rng, micro_idx)
        micro_images, micro_labels = _prepare_batch(
            micro_images, micro_labels, preprocess, mixup, micro_rng
        )
        sub_model = nnx.merge(graphdef, params, curr_other, copy=True)
        micro_loss, micro_logits, micro_grads = _value_and_grad(
            sub_model, micro_images, micro_labels, smoothing, amp, scale
        )
        _, _, next_other = nnx.split(sub_model, nnx.Param, ...)
        g_acc = jax.tree.map(jnp.add, g_acc, micro_grads)
        return (
            g_acc,
            next_other,
            l_acc + micro_loss,
            a_acc + _accuracy(micro_logits, micro_labels),
        ), None

    (grad_acc, final_other, loss_acc, acc_acc), _ = jax.lax.scan(
        accum_body, init_carry, (images, labels, jnp.arange(num_micro))
    )
    if final_other:
        nnx.update(model, final_other)
    inv_micro = jnp.asarray(1.0 / num_micro, jnp.float32)
    return (
        loss_acc * inv_micro,
        jax.tree.map(lambda g: g * inv_micro, grad_acc),
        acc_acc * inv_micro,
    )


def _train_step_impl(
    model,
    optimizer,
    images,
    labels,
    smoothing=0.0,
    amp=False,
    mixup=None,
    rng=None,
    preprocess=None,
    loss_scale=None,
):
    _validate_batch(images, labels, allow_accum=True)
    old_batch_stats = _snapshot_state(model, nnx.BatchStat) if loss_scale is not None else None
    scale = None if loss_scale is None else loss_scale.scale[...]

    if images.ndim == 5:
        loss, grads, acc = _accum_gradients(
            model, images, labels, smoothing, amp, mixup, rng, preprocess, scale
        )
        logits = None
    else:
        images, labels = _prepare_batch(images, labels, preprocess, mixup, rng)
        loss, logits, grads = _value_and_grad(model, images, labels, smoothing, amp, scale)
        acc = _accuracy(logits, labels)

    grads = _apply_optimizer_step(model, optimizer, grads, loss, old_batch_stats, loss_scale)
    return loss, logits, grads, acc


@nnx.jit(static_argnames=("smoothing", "amp", "mixup", "preprocess"))
def train_step(
    model,
    optimizer,
    images,
    labels,
    smoothing=0.0,
    amp=False,
    mixup=None,
    rng=None,
    preprocess=None,
    loss_scale=None,
):
    loss, _, _, acc = _train_step_impl(
        model, optimizer, images, labels, smoothing, amp, mixup, rng, preprocess, loss_scale
    )
    return loss, acc


@nnx.jit(static_argnames=("smoothing", "amp", "mixup", "preprocess"))
def train_step_with_metrics(
    model,
    optimizer,
    images,
    labels,
    smoothing=0.0,
    amp=False,
    mixup=None,
    rng=None,
    preprocess=None,
    loss_scale=None,
):
    """Executes a training step, computing pre-clipping grad_norm for monitoring."""
    loss, _, grads, acc = _train_step_impl(
        model, optimizer, images, labels, smoothing, amp, mixup, rng, preprocess, loss_scale
    )
    return StepMetrics(loss=loss, accuracy=acc, grad_norm=optax.tree.norm(grads))


def _train_step_with_loss_scale(
    model,
    optimizer,
    loss_scale,
    images,
    labels,
    smoothing=0.0,
    amp=False,
    mixup=None,
    rng=None,
    preprocess=None,
):
    loss, _, _, acc = _train_step_impl(
        model, optimizer, images, labels, smoothing, amp, mixup, rng, preprocess, loss_scale
    )
    return loss, acc


@nnx.jit(static_argnames=("amp", "preprocess"))
def eval_step(model, images, labels, amp=False, valid=None, preprocess=None):
    """Return mean loss and accuracy; ``preprocess`` normalizes uint8 images only."""
    _validate_batch(images, labels)
    if valid is not None and (valid.ndim != 1 or valid.shape != (images.shape[0],)):
        raise ValueError("valid mask must be 1-D and match the image batch size")
    images = preprocess_images(images, preprocess, None, training=False)
    logits = forward_with_precision(model, images, amp)
    losses = _cross_entropy_losses(logits, labels)
    if valid is None:
        return losses.mean(), _accuracy(logits, labels)
    weights = valid.astype(logits.dtype)
    valid_count = weights.sum()
    target = jnp.argmax(labels, axis=-1) if labels.ndim == logits.ndim else labels
    correct = (jnp.argmax(logits, -1) == target).astype(logits.dtype)
    return ((losses * weights).sum() / valid_count, (correct * weights).sum() / valid_count)


def make_cached_train_step(
    model, optimizer, amp=False, mixup=None, preprocess=None, *, loss_scale=None
):
    """Create one cached JIT train step with AMP, batch mixing, and preprocessing bound."""
    fn = _train_step_with_loss_scale if loss_scale is not None else train_step.__wrapped__
    bound = (model, optimizer, loss_scale) if loss_scale is not None else (model, optimizer)
    return nnx.jit_partial(
        functools.partial(fn, amp=amp, mixup=mixup, preprocess=preprocess),
        *bound,
        # jit_partial packs bound arguments into one leading argument; positional
        # smoothing follows images and labels at index 3 of the compiled call.
        static_argnums=(3,),
        static_argnames=("smoothing", "amp", "mixup", "preprocess"),
        graph=True,
        graph_updates=False,
    )


def make_cached_eval_step(model, amp=False, preprocess=None):
    """Create one cached JIT eval step with AMP and preprocessing bound at construction."""
    return nnx.jit_partial(
        functools.partial(eval_step.__wrapped__, amp=amp, preprocess=preprocess),
        model,
        static_argnames=("amp", "preprocess"),
        graph=True,
        graph_updates=False,
    )


class _Runtime(NamedTuple):
    rank: int
    world_size: int
    local_devices: list
    total_devices: list


class _Shardings(NamedTuple):
    mesh: jax.sharding.Mesh
    train_data: jax.sharding.NamedSharding
    train_label: jax.sharding.NamedSharding
    eval_data: jax.sharding.NamedSharding
    eval_label: jax.sharding.NamedSharding


class _StepProfiler:
    """Manage single-step JAX profiler capture and guaranteed trace teardown."""

    def __init__(self, profile_dir, profile_step, rank):
        self.profile_dir = profile_dir
        self.profile_step = profile_step
        self.rank = rank
        self.active = False

    def maybe_start(self, global_step):
        if self.profile_dir and global_step == self.profile_step:
            if self.rank == 0:
                print(
                    f"  [Profiler] Starting JAX trace at global step {global_step} "
                    f"-> {self.profile_dir}"
                )
            jax.profiler.start_trace(self.profile_dir)
            self.active = True

    def maybe_stop(self, signal=None):
        if not self.active:
            return
        if signal is not None:
            signal.block_until_ready()
        self.active = False
        jax.profiler.stop_trace()
        if signal is not None and self.rank == 0:
            print(f"  [Profiler] JAX trace completed and written to {self.profile_dir}")


def _init_runtime(args) -> _Runtime:
    """Configure compilation caching and the cluster; return the device facts."""
    configure_compilation_cache(args.compilation_cache)
    init_distributed(args.dist_coordinator_address, args.dist_num_processes, args.dist_process_id)
    if args.attn_autotune:
        set_attention_autotuning(True)
    return _Runtime(
        rank=jax.process_index(),
        world_size=jax.process_count(),
        local_devices=jax.local_devices(),
        total_devices=jax.devices(),
    )


def _print_setup(args, runtime: _Runtime, global_batch_size, amp_dtype=None):
    """Print the MaxText-style run banner on the coordinator host."""
    if runtime.rank != 0:
        return
    amp_label = "disabled (float32)" if amp_dtype is None else jnp.dtype(amp_dtype).name
    if amp_dtype == jnp.float16:
        amp_label += " + dynamic loss scaling"
    local_batch_label = (
        f"{args.batch_size} x {args.grad_accum_steps} accum"
        if args.grad_accum_steps > 1
        else str(args.batch_size)
    )
    print("=== JAX Distributed Training Setup (MaxText / MaxDiffusion Pipeline) ===")
    print(
        f"  Parallel mode:       {'FSDP (ZeRO-3 Sharded)' if args.fsdp else 'DDP (Replicated Weights)'}"
    )
    print(f"  Hosts (processes):   {runtime.world_size}")
    print(
        f"  Total devices:       {len(runtime.total_devices)} "
        f"(devices: {[d.id for d in runtime.total_devices]})"
    )
    print(f"  Local devices/host:  {len(runtime.local_devices)}")
    print(f"  Process-local batch: {local_batch_label}")
    print(f"  Global batch size:   {global_batch_size}")
    print(f"  Architecture:        {args.model} (classes: {args.num_classes})")
    print(f"  AMP precision:       {amp_label}")
    print("=========================================================================")


def _create_mixup(args):
    """Return the batch Mixup/CutMix config, or None when mixing is disabled."""
    if args.mixup_alpha <= 0 and args.cutmix_alpha <= 0 and args.cutmix_minmax is None:
        return None
    return MixupCutmix(
        mixup_alpha=args.mixup_alpha,
        cutmix_alpha=1.0 if args.cutmix_minmax is not None else args.cutmix_alpha,
        prob=args.mixup_prob,
        switch_prob=args.mixup_switch_prob,
        mode=args.mixup_mode,
        cutmix_minmax=args.cutmix_minmax,
        label_smoothing=args.smoothing,
        num_classes=args.num_classes,
    )


def _create_preprocess(args):
    """Device-side preprocessing matching the ``normalize=False`` loaders."""
    return ImagePreprocess(
        mean=tuple(args.mean),
        std=tuple(args.std),
        re_prob=0.0 if args.no_aug else args.reprob,
        re_mode=args.remode,
        re_count=args.recount,
    )


def _create_shardings(total_devices, grad_accum_steps=1) -> _Shardings:
    """Build the 1-D data-parallel mesh and the SPMD shardings used by the run."""
    mesh = jax.sharding.Mesh(total_devices, ("data",))
    P = jax.sharding.PartitionSpec
    eval_data = jax.sharding.NamedSharding(mesh, P("data", None, None, None))
    eval_label = jax.sharding.NamedSharding(mesh, P("data"))
    if grad_accum_steps > 1:
        train_data = jax.sharding.NamedSharding(mesh, P(None, "data", None, None, None))
        train_label = jax.sharding.NamedSharding(mesh, P(None, "data"))
    else:
        train_data, train_label = eval_data, eval_label
    return _Shardings(mesh, train_data, train_label, eval_data, eval_label)


def _stack_microbatches(data_iter, grad_accum_steps):
    """Group ``grad_accum_steps`` micro-batches along a leading axis for scanned accumulation."""
    if grad_accum_steps <= 1:
        yield from data_iter
        return
    while True:
        micros = []
        for _ in range(grad_accum_steps):
            try:
                micros.append(next(data_iter))
            except StopIteration:
                return
        yield {key: np.stack([batch[key] for batch in micros], axis=0) for key in micros[0]}


def _create_model(args):
    """Instantiate the model, passing regularization/pooling overrides only if requested.

    Like timm, the optional overrides are omitted rather than set to defaults because
    not every architecture accepts them.
    """
    model_kwargs = dict(args.model_kwargs)
    if args.drop:
        model_kwargs["drop_rate"] = args.drop
    if args.drop_path:
        model_kwargs["drop_path_rate"] = args.drop_path
    if args.global_pool is not None:
        model_kwargs["global_pool"] = args.global_pool
    model = create_model(
        args.model,
        pretrained=args.initial_checkpoint or False,
        num_classes=args.num_classes,
        rngs=nnx.Rngs(args.seed),
        **model_kwargs,
    )
    model.train()
    return model


def _create_train_loader(args, rank, local_devices):
    """Build the training loader and return it with the number of steps per epoch."""
    if args.batch_size % len(local_devices) != 0:
        raise ValueError(
            f"batch_size {args.batch_size} must be divisible by local device count "
            f"{len(local_devices)} for SPMD data sharding (each device gets "
            f"batch_size / num_devices examples)"
        )
    loader = create_loader(
        os.path.join(args.data_dir, args.train_split),
        args.batch_size,
        img_size=args.img_size,
        is_training=True,
        auto_augment=args.auto_augment,
        no_aug=args.no_aug,
        train_crop_mode=args.train_crop_mode,
        scale=args.scale,
        ratio=args.ratio,
        interpolation=args.train_interpolation,
        crop_pct=args.crop_pct,
        mean=args.mean,
        std=args.std,
        hflip=args.hflip,
        vflip=args.vflip,
        color_jitter=args.color_jitter,
        color_jitter_prob=args.color_jitter_prob,
        grayscale_prob=args.grayscale_prob,
        gaussian_blur_prob=args.gaussian_blur_prob,
        num_workers=args.workers,
        seed=args.seed + rank,
        normalize=False,
    )
    steps_per_epoch = (
        args.steps_per_epoch
        if args.steps_per_epoch is not None
        else max(1, len(loader) // args.grad_accum_steps)
    )
    return loader, steps_per_epoch


def _create_val_loader(args, local_devices):
    """Build the validation loader, or return None when the split is missing."""
    if not os.path.isdir(os.path.join(args.data_dir, args.val_split)):
        return None
    if args.validation_batch_size % len(local_devices) != 0:
        raise ValueError("validation_batch_size must be divisible by local device count")
    # pad_remainder keeps the SPMD batch shape static on the last partial batch.
    return create_loader(
        os.path.join(args.data_dir, args.val_split),
        args.validation_batch_size,
        img_size=args.img_size,
        is_training=False,
        interpolation=args.interpolation,
        crop_pct=args.crop_pct,
        mean=args.mean,
        std=args.std,
        num_workers=args.workers,
        pad_remainder=True,
        normalize=False,
    )


def _restore_run(args, model, optimizer, ckpt_manager, rank):
    """Restore weights for ``--resume`` and return the first epoch to run."""
    if not args.resume:
        return 0
    if isinstance(args.resume, str) and os.path.abspath(args.resume) != ckpt_manager.directory:
        with CheckpointManager(args.resume) as source:
            step, epoch = source.restore_latest(model, optimizer)
        if step is None:
            raise ValueError(f"no checkpoints found in resume directory: {args.resume}")
    else:
        step, epoch = ckpt_manager.restore_latest(model, optimizer)
    if step is not None and isinstance(epoch, int):
        if rank == 0:
            print(f"  [Resume] Restored checkpoint at epoch {epoch}; resuming at epoch {epoch + 1}")
        return epoch + 1
    if rank == 0:
        print("  [Resume] No checkpoint found; starting fresh")
    return 0


def _write_run_config(args, output_dir):
    """Persist the resolved arguments next to the checkpoints."""
    with open(os.path.join(output_dir, "args.yaml"), "w") as file:
        yaml.safe_dump(
            {key: value for key, value in vars(args).items() if key not in ("config", "data")},
            file,
            sort_keys=True,
        )


def _validate(args, val_loader, cached_eval_step, shardings: _Shardings):
    """Run one validation pass and return its finite mean loss and accuracy.

    Every host must execute the SPMD validation step; the caller reports it on rank 0.
    Validation batches reuse the async host-to-device prefetch pipeline so transfer
    overlaps compute, like the training loop.
    """
    v_losses, v_accuracies, v_counts = [], [], []
    val_stream = prefetch_to_device(
        iter(val_loader),
        shardings.eval_data,
        shardings.eval_label,
        prefetch_size=args.prefetch,
        mask_sharding=shardings.eval_label,
    )
    for v_images, v_labels, v_valid in val_stream:
        val_loss, val_acc = cached_eval_step(v_images, v_labels, valid=v_valid)
        v_losses.append(val_loss)
        v_accuracies.append(val_acc)
        v_counts.append(v_valid.sum())
    if not v_losses:
        raise ValueError("validation loader produced no batches")
    return _mean_metrics(v_losses, v_accuracies, v_counts)


def _log_step(epoch, step, steps_per_epoch, loss, acc, global_batch_size, t_steady, steady_steps):
    # Single batched device-to-host sync waits for async work before measuring throughput.
    step_loss, step_acc = jax.device_get((loss, acc))
    elapsed = time.perf_counter() - t_steady
    step_time_ms = (elapsed / steady_steps) * 1000.0
    img_per_sec = (global_batch_size * steady_steps) / max(elapsed, 1e-6)
    print(
        f"epoch {epoch:>3} [{step + 1:>4}/{steps_per_epoch}]: "
        f"loss {float(step_loss):.4f} acc {float(step_acc):.4f} | "
        f"{img_per_sec:7.1f} img/s ({step_time_ms:.1f}ms/step)",
        flush=True,
    )


def _run_epoch(
    epoch,
    *,
    args,
    rank,
    global_batch_size,
    steps_per_epoch,
    global_step,
    compiled_first_step,
    device_data_stream,
    cached_train_step,
    train_rng,
    profiler: _StepProfiler,
):
    """Run one training epoch and return ``(loss_avg, acc_avg, epoch_time, global_step, compiled)``."""
    t_epoch_start = time.perf_counter()
    losses, accuracies = [], []
    t_steady_start = t_epoch_start if compiled_first_step else None
    steady_steps = 0

    for step in range(steps_per_epoch):
        profiler.maybe_start(global_step)
        t_step_start = time.perf_counter()
        images, labels = next(device_data_stream)

        if train_rng is not None:
            step_rng = jax.random.fold_in(train_rng, global_step)
            loss, acc = cached_train_step(images, labels, args.smoothing, rng=step_rng)
        else:
            loss, acc = cached_train_step(images, labels, args.smoothing)

        if not compiled_first_step:
            # Block on the first step to measure XLA compilation time accurately.
            loss.block_until_ready()
            compile_time = time.perf_counter() - t_step_start
            if rank == 0:
                print(f"  [XLA] Step 0 compiled and executed in {compile_time:.2f}s", flush=True)
            compiled_first_step = True
            # Objects alive now (modules, compiled steps, data pipeline) last the
            # whole run. Freezing them stops the cyclic GC, which allocations in
            # every step dispatch trigger, from rescanning them: with Tokamax
            # imported before the first compile, RepViT-M0.9 steps took 19.8 ms
            # instead of 13.0 ms.
            gc.collect()
            gc.freeze()
            t_steady_start = time.perf_counter()
        else:
            steady_steps += 1

        losses.append(loss)
        accuracies.append(acc)
        del images, labels

        if (
            (step + 1) % args.log_interval == 0
            and rank == 0
            and t_steady_start is not None
            and steady_steps > 0
        ):
            _log_step(
                epoch,
                step,
                steps_per_epoch,
                loss,
                acc,
                global_batch_size,
                t_steady_start,
                steady_steps,
            )

        # Capture exactly the requested step, including its input transfer.
        profiler.maybe_stop(loss)
        global_step += 1

    loss_avg, acc_avg = _mean_metrics(losses, accuracies)
    return loss_avg, acc_avg, time.perf_counter() - t_epoch_start, global_step, compiled_first_step


def main(argv=None):
    """Build the run, then train (and validate) for ``--epochs`` epochs."""
    args = parse_args(argv)
    runtime = _init_runtime(args)
    amp_dtype = resolve_amp_dtype(args.amp, args.amp_dtype)
    global_batch_size = args.batch_size * args.grad_accum_steps * runtime.world_size
    _print_setup(args, runtime, global_batch_size, amp_dtype=amp_dtype)

    mixup = _create_mixup(args)
    # Loaders yield uint8 images; compiled steps normalize them and erase training
    # samples on device, like timm's prefetcher.
    preprocess = _create_preprocess(args)
    shardings = _create_shardings(runtime.total_devices, args.grad_accum_steps)

    model = _create_model(args)
    train_loader, steps_per_epoch = _create_train_loader(args, runtime.rank, runtime.local_devices)
    val_loader = _create_val_loader(args, runtime.local_devices)
    optimizer = make_optimizer(
        model,
        args.lr,
        args.weight_decay,
        args.epochs,
        steps_per_epoch,
        clip_grad=args.clip_grad,
        eps=args.opt_eps,
        betas=args.opt_betas,
        warmup_epochs=args.warmup_epochs,
        warmup_lr=args.warmup_lr,
        min_lr=args.min_lr,
    )
    loss_scale = DynamicLossScale() if amp_dtype == jnp.float16 else None
    output_dir = os.path.join(args.output, args.experiment or args.model)
    ckpt_manager = CheckpointManager(
        output_dir,
        max_to_keep=args.max_to_keep,
        best_fn=(lambda m: m["val_acc"]) if val_loader is not None else None,
        best_mode="max",
    )
    profiler = _StepProfiler(args.profile_dir, args.profile_step, runtime.rank)

    try:
        start_epoch = _restore_run(args, model, optimizer, ckpt_manager, runtime.rank)
        if runtime.rank == 0:
            _write_run_config(args, output_dir)

        global_step = start_epoch * steps_per_epoch
        train_loader.set_start_step(global_step * args.grad_accum_steps)
        train_loader.start_prefetch()

        # Apply FSDP sharding after any resume so restored arrays get sharded too.
        if args.fsdp:
            fsdp_shard_model(model, shardings.mesh)
            fsdp_shard_model(optimizer, shardings.mesh)

        model.train()
        cached_train_step = make_cached_train_step(
            model,
            optimizer,
            amp=amp_dtype,
            mixup=mixup,
            preprocess=preprocess,
            loss_scale=loss_scale,
        )
        train_rng = (
            jax.random.fold_in(jax.random.key(args.seed), runtime.rank)
            if mixup is not None or preprocess.re_prob > 0
            else None
        )
        model.eval()
        cached_eval_step = (
            make_cached_eval_step(model, amp=amp_dtype, preprocess=preprocess)
            if val_loader is not None
            else None
        )
        model.train()

        device_data_stream = prefetch_to_device(
            _stack_microbatches(iter(train_loader), args.grad_accum_steps),
            shardings.train_data,
            shardings.train_label,
            prefetch_size=args.prefetch,
        )

        compiled_first_step = False
        for epoch in range(start_epoch, args.epochs):
            loss_avg, acc_avg, epoch_time, global_step, compiled_first_step = _run_epoch(
                epoch,
                args=args,
                rank=runtime.rank,
                global_batch_size=global_batch_size,
                steps_per_epoch=steps_per_epoch,
                global_step=global_step,
                compiled_first_step=compiled_first_step,
                device_data_stream=device_data_stream,
                cached_train_step=cached_train_step,
                train_rng=train_rng,
                profiler=profiler,
            )
            epoch_img_per_sec = (global_batch_size * steps_per_epoch) / max(epoch_time, 1e-6)
            msg = (
                f"epoch {epoch:>3} summary: loss {loss_avg:.4f} acc {acc_avg:.4f} "
                f"| {epoch_img_per_sec:7.1f} img/s ({epoch_time:.2f}s)"
            )
            v_acc_avg = None
            if val_loader is not None and cached_eval_step is not None:
                v_loss_avg, v_acc_avg = _validate(args, val_loader, cached_eval_step, shardings)
                if runtime.rank == 0:
                    msg += f" | val loss {v_loss_avg:.4f} val acc {v_acc_avg:.4f}"

            if runtime.rank == 0:
                print(msg, flush=True)
            # Orbax synchronizes all hosts and writes their addressable shards.
            metrics = {"val_acc": v_acc_avg} if v_acc_avg is not None else None
            ckpt_manager.save(epoch, model, optimizer, metrics=metrics)

    finally:
        try:
            profiler.maybe_stop()
        finally:
            train_loader.close()
            if val_loader is not None:
                val_loader.close()
            ckpt_manager.close()


if __name__ == "__main__":
    main()
