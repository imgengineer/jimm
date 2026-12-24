#!/usr/bin/env python3
"""Benchmark jimm model inference and training throughput.

Mirrors timm's ``benchmark.py`` for jimm: forward-only and compiled train-step
throughput on the active JAX device. Use ``bulk_runner.py`` to sweep models.

Example:
    python benchmark.py --model resnet50 -b 128 --img-size 224 --bench both --amp
"""

import argparse
import gc
import time

import jax
import jax.numpy as jnp
from flax import nnx

from jimm.amp import DynamicLossScale, forward_with_precision
from jimm.optim import make_optimizer
from jimm.scripts_common import (
    add_model_args,
    add_preprocess_args,
    add_runtime_args,
    check_device,
    configure_compilation_cache,
    create_eval_model,
    model_param_count,
    print_result,
    resolve_amp_dtype,
    resolve_data_config,
    resolve_model_list,
    setup_logging,
    write_results_file,
)
from jimm.train import make_cached_train_step


@nnx.jit(static_argnames=("amp",), graph=True, graph_updates=True)
def _infer(model, images, amp=False):
    return forward_with_precision(model, images, amp)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Benchmark jimm model throughput",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_model_args(parser)
    add_preprocess_args(parser)
    add_runtime_args(parser, log_freq=0)
    parser.add_argument("-b", "--batch-size", type=int, default=128, help="batch size")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--model-list", default="", help="model name filter or file of names")
    parser.add_argument("--bench", choices=("infer", "train", "both"), default="both")
    parser.add_argument("--num-warm-iter", type=int, default=5)
    parser.add_argument("--num-bench-iter", type=int, default=20)
    return parser.parse_args(argv)


def _time_step(fn, batch_size, warm_iter, bench_iter):
    result = None
    for _ in range(warm_iter):
        result = fn()
    if result is not None:
        jax.block_until_ready(result)
    start = time.perf_counter()
    for _ in range(bench_iter):
        result = fn()
    if result is not None:
        jax.block_until_ready(result)
    elapsed = time.perf_counter() - start
    return bench_iter * batch_size / max(elapsed, 1e-9)


def _bench_infer(model, images, args, amp_dtype):
    model.eval()
    infer = nnx.cached_partial(_infer, model, graph=True, graph_updates=True)
    return _time_step(
        lambda: infer(images, amp=amp_dtype),
        images.shape[0],
        args.num_warm_iter,
        args.num_bench_iter,
    )


def _bench_train(model, images, labels, args, amp_dtype):
    model.train()
    optimizer = make_optimizer(model, 1e-3, 0.01, 1, 1)
    loss_scale = DynamicLossScale() if amp_dtype == jnp.float16 else None
    step = make_cached_train_step(model, optimizer, amp=amp_dtype, loss_scale=loss_scale)
    return _time_step(
        lambda: step(images, labels, 0.0),
        images.shape[0],
        args.num_warm_iter,
        args.num_bench_iter,
    )


def _bench_one(name, args, amp_dtype):
    args.model = name
    data_config = resolve_data_config(args)
    size = data_config["img_size"]
    model = create_eval_model(args, data_config)
    images = jax.random.normal(
        jax.random.key(args.seed), (args.batch_size, size, size, 3), jnp.float32
    )
    labels = jax.random.randint(
        jax.random.key(args.seed + 1), (args.batch_size,), 0, data_config["num_classes"]
    ).astype(jnp.int32)
    result = {
        "model": name,
        "param_count": model_param_count(model),
        "img_size": size,
        "batch_size": args.batch_size,
        "amp": args.amp,
        "amp_dtype": None if amp_dtype is None else jnp.dtype(amp_dtype).name,
    }
    if args.bench in ("infer", "both"):
        result["infer_samples_per_sec"] = _bench_infer(model, images, args, amp_dtype)
        if args.bench == "both":
            gc.collect()
    if args.bench in ("train", "both"):
        result["train_samples_per_sec"] = _bench_train(model, images, labels, args, amp_dtype)
    return result


def main(argv=None):
    args = _parse_args(argv)
    logger = setup_logging("benchmark")
    check_device(args.device)
    configure_compilation_cache(args.compilation_cache)
    if args.batch_size <= 0 or args.num_bench_iter <= 0 or args.num_warm_iter < 0:
        raise SystemExit("invalid batch size or iteration counts")
    if args.pretrained:
        raise SystemExit(
            "no pretrained weights are registered in jimm; pass --checkpoint PATH instead"
        )
    if args.checkpoint and args.model_list:
        raise SystemExit("--checkpoint can only be used with a single --model")

    amp_dtype = resolve_amp_dtype(args.amp, args.amp_dtype)
    models = resolve_model_list(args.model_list) if args.model_list else [args.model]
    results = []
    for index, name in enumerate(models):
        try:
            result = _bench_one(name, args, amp_dtype)
        except Exception as error:  # continue a sweep when one model does not fit
            logger.error("%s: %s", name, error)
            results.append({"model": name, "error": str(error)})
        else:
            metrics = " ".join(
                f"{key} {value:.1f}"
                for key, value in result.items()
                if key.endswith("samples_per_sec")
            )
            logger.info("%s: params %d | %s", name, result["param_count"], metrics)
            results.append(result)
        finally:
            if len(models) > 1 and index + 1 < len(models):
                gc.collect()
                jax.clear_caches()

    successful = [result for result in results if "error" not in result]
    if args.results_file and successful:
        write_results_file(args.results_file, successful, args.results_format)
    print_result(results[0] if len(results) == 1 else results)
    return results


if __name__ == "__main__":
    main()
