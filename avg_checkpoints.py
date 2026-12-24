#!/usr/bin/env python3
"""Average model weights across checkpoints from a jimm training run.

The jimm equivalent of timm's ``avg_checkpoints.py``. Checkpoints must come
from the same architecture (same ``--model`` and ``--num-classes``).

Example:
    python avg_checkpoints.py --input ./output/resnet50 --model resnet50 \
        --output ./output/resnet50-avg -n 5
"""

import argparse
import os

import jax
import jax.numpy as jnp
from flax import nnx

from jimm.checkpoint import CheckpointManager, save_checkpoint
from jimm.registry import create_model
from jimm.scripts_common import ParseKwargs, print_result, setup_logging


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Average jimm checkpoints",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="jimm CheckpointManager directory")
    parser.add_argument("--model", required=True, help="model architecture name")
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--model-kwargs", nargs="*", default={}, action=ParseKwargs)
    parser.add_argument("--output", required=True, help="output checkpoint directory")
    parser.add_argument("-n", type=int, default=10, help="number of checkpoints to average")
    parser.add_argument(
        "--metric-key", default="val_acc", help="checkpoint metric used to rank checkpoints"
    )
    parser.add_argument("--no-sort", action="store_true", help="average the latest checkpoints")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    logger = setup_logging("avg_checkpoints")
    if args.n <= 0:
        raise SystemExit("-n must be positive")
    if os.path.exists(args.output) and not args.force:
        raise SystemExit(f"output already exists: {args.output} (use --force to overwrite)")

    with CheckpointManager(args.input) as manager:
        steps = manager.all_steps()
        if not steps:
            raise SystemExit(f"no checkpoints found in {args.input}")
        selected = None
        if not args.no_sort:
            ranked = [
                (float(metrics[args.metric_key]), step)
                for step in steps
                if args.metric_key in (metrics := manager.metrics(step) or {})
            ]
            if ranked:
                selected = [step for _, step in sorted(ranked)[-args.n :]]
            else:
                logger.warning(
                    "no %r metric in checkpoints; averaging the latest %d steps",
                    args.metric_key,
                    args.n,
                )
        if selected is None:
            selected = sorted(steps)[-args.n :]

        model = create_model(
            args.model, num_classes=args.num_classes, rngs=nnx.Rngs(0), **args.model_kwargs
        )
        total = None
        epochs = []
        for step in selected:
            epochs.append(manager.restore(step, model))
            state = nnx.to_pure_dict(nnx.state(model, (nnx.Param, nnx.BatchStat)))
            if total is None:
                total = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), state)
            else:
                total = jax.tree.map(lambda acc, x: acc + jnp.asarray(x, jnp.float32), total, state)
        nnx.update(model, jax.tree.map(lambda x: x / len(selected), total))
        save_checkpoint(args.output, model, epoch=max(epochs))

    result = {
        "model": args.model,
        "input": args.input,
        "steps": selected,
        "count": len(selected),
        "output": args.output,
    }
    logger.info("Averaged %d checkpoints into %s", len(selected), args.output)
    print_result(result)
    return result


if __name__ == "__main__":
    main()
