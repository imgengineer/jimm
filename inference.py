#!/usr/bin/env python3
"""Run inference over an image folder and write top-k predictions to CSV/JSON.

Mirrors timm's ``inference.py`` for jimm's ImageFolder pipeline.

Example:
    python inference.py --data-dir /data/imagenet --split validation \
        --model resnet50 --checkpoint ./output/resnet50 --topk 5 \
        --results-dir ./results --results-file resnet50-val
"""

import argparse
import json
import os

import jax
import numpy as np
from flax import nnx

from jimm.amp import forward_with_precision
from jimm.preprocess import preprocess_images
from jimm.scripts_common import (
    add_data_args,
    add_model_args,
    add_preprocess_args,
    add_runtime_args,
    build_eval_loader,
    check_device,
    configure_compilation_cache,
    create_eval_model,
    eval_preprocess,
    prefetch_batches,
    print_result,
    resolve_amp_dtype,
    resolve_data_config,
    resolve_data_root,
    setup_logging,
    write_results_file,
)


@nnx.jit(
    static_argnames=("amp", "topk", "output_type", "preprocess"), graph=True, graph_updates=True
)
def _predict(model, images, amp=False, topk=1, output_type="prob", preprocess=None):
    images = preprocess_images(images, preprocess, None, training=False)
    logits = forward_with_precision(model, images, amp)
    scores = jax.nn.softmax(logits, axis=-1) if output_type == "prob" else logits
    return jax.lax.top_k(scores, topk)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run jimm image classification inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_data_args(parser)
    add_model_args(parser)
    add_preprocess_args(parser)
    add_runtime_args(parser, results=False)
    parser.add_argument("--topk", type=int, default=1, help="number of predictions per image")
    parser.add_argument(
        "--output-type", choices=("prob", "logit"), default="prob", help="score column values"
    )
    parser.add_argument("--output-col", default=None, help="score column name override")
    parser.add_argument("--results-file", default="", help="results filename (without extension)")
    parser.add_argument("--results-dir", default=None, help="directory for results files")
    parser.add_argument(
        "--results-format",
        nargs="+",
        choices=("csv", "json"),
        default=("csv",),
        help="one or more output formats",
    )
    parser.add_argument("--fullname", action="store_true", help="keep the path, not just basename")
    parser.add_argument(
        "--no-console-results", action="store_true", help="do not print per-image predictions"
    )
    return parser.parse_args(argv)


def _run_predictions(
    model, loader, *, amp, topk, output_type, preprocess, prefetch, log_freq, logger
):
    host_scores, host_indices = [], []
    pending = None

    def _flush(batch):
        batch_scores, batch_indices = jax.device_get(batch)
        host_scores.append(np.asarray(batch_scores))
        host_indices.append(np.asarray(batch_indices))

    try:
        predict = nnx.cached_partial(_predict, model, graph=True, graph_updates=True)
        for batch_index, (images, _) in enumerate(prefetch_batches(loader, prefetch)):
            next_pending = predict(
                images, amp=amp, topk=topk, output_type=output_type, preprocess=preprocess
            )
            # Transfer the previous batch while the current batch executes asynchronously,
            # keeping device memory O(1) instead of holding all dataset outputs in VRAM.
            if pending is not None:
                _flush(pending)
            pending = next_pending
            if log_freq > 0 and (batch_index + 1) % log_freq == 0:
                logger.info("Predict: [%d/%d]", batch_index + 1, len(loader))
        if pending is not None:
            _flush(pending)
    finally:
        loader.close()

    if not host_indices:
        raise RuntimeError("inference loader produced no batches")
    return np.concatenate(host_scores, axis=0), np.concatenate(host_indices, axis=0)


def _format_predictions(samples, scores, indices, class_names, *, topk, fullname, score_col):
    predictions = []
    for row in range(indices.shape[0]):
        path = samples[row][0]
        record = {"filename": str(path) if fullname else path.name}
        for rank in range(topk):
            suffix = "" if topk == 1 else f"_{rank}"
            pred = int(indices[row, rank])
            record[f"pred{suffix}"] = pred
            record[f"label{suffix}"] = class_names.get(pred, "<unknown>")
            record[f"{score_col}{suffix}"] = float(scores[row, rank])
        predictions.append(record)
    return predictions


def _export_predictions(
    predictions, *, model_name, img_size, results_file, results_dir, results_format
):
    results_file = results_file or f"{model_name}-{img_size}"
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
        results_file = os.path.join(results_dir, results_file)
    if os.path.splitext(results_file)[1] in (".csv", ".json"):
        results_file = os.path.splitext(results_file)[0]
    for fmt in results_format:
        write_results_file(f"{results_file}.{fmt}", predictions, fmt)
    return results_file


def main(argv=None):
    args = _parse_args(argv)
    logger = setup_logging("inference")
    check_device(args.device)
    configure_compilation_cache(args.compilation_cache)
    if args.batch_size <= 0 or args.workers < 0:
        raise SystemExit("--batch-size must be positive and --workers non-negative")
    if args.topk <= 0:
        raise SystemExit("--topk must be positive")

    amp = resolve_amp_dtype(args.amp, args.amp_dtype)
    root = resolve_data_root(args)
    data_config = resolve_data_config(args)
    model = create_eval_model(args, data_config)
    topk = min(args.topk, data_config["num_classes"])

    loader = build_eval_loader(args, data_config, root, normalize=False)
    dataset = loader.dataset
    if dataset is None:
        raise RuntimeError("loader did not expose its image folder metadata")
    scores, indices = _run_predictions(
        model,
        loader,
        amp=amp,
        topk=topk,
        output_type=args.output_type,
        preprocess=eval_preprocess(data_config),
        prefetch=args.prefetch,
        log_freq=args.log_freq,
        logger=logger,
    )
    if indices.shape[0] != len(dataset.samples):
        raise RuntimeError(
            f"loader produced {indices.shape[0]} predictions for {len(dataset.samples)} samples"
        )

    class_names = {index: name for name, index in dataset.class_to_idx.items()}
    predictions = _format_predictions(
        dataset.samples,
        scores,
        indices,
        class_names,
        topk=topk,
        fullname=args.fullname,
        score_col=args.output_col or args.output_type,
    )
    img_size = data_config["img_size"]
    results_file = _export_predictions(
        predictions,
        model_name=args.model,
        img_size=img_size,
        results_file=args.results_file,
        results_dir=args.results_dir,
        results_format=args.results_format,
    )
    if not args.no_console_results:
        print(json.dumps(predictions, indent=4))

    result = {
        "model": args.model,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "img_size": img_size,
        "samples": len(predictions),
        "topk": topk,
        "results_file": results_file,
    }
    print_result(result)
    return result


if __name__ == "__main__":
    main()
