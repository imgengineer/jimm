#!/usr/bin/env python3
"""Benchmark jimm (JAX/Flax NNX) against PyTorch timm (eager and torch.compile).

Runs each backend in an isolated subprocess so JAX and PyTorch do not contend
for GPU memory (important on 16 GB GPUs such as Google Colab Tesla T4).

Examples:
    # GPU comparison on Colab T4 (auto-selects FP16 on sm_75, BF16 on sm_80+)
    python scripts/benchmark_vs_pytorch.py -b 32 --amp --amp-dtype auto

    # Custom models and JSON output
    python scripts/benchmark_vs_pytorch.py --models resnet50,convnext_tiny \
        -b 32 --compile-mode default --output t4_results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_MODELS = (
    "resnet50",
    "convnext_tiny",
    "convnextv2_tiny",
    "vit_small_patch16_224",
    "swin_tiny_patch4_window7_224",
    "efficientnet_b0",
    "regnety_008",
)


def _parse_models(models_arg: str, model_list_path: str) -> list[str]:
    if model_list_path:
        return [
            line.strip()
            for line in Path(model_list_path).read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    if models_arg:
        return [m.strip() for m in models_arg.split(",") if m.strip()]
    return list(DEFAULT_MODELS)


def _time_sync(fn, sync_fn, batch_size: int, warm_iter: int, bench_iter: int) -> dict[str, float]:
    t0 = time.perf_counter()
    out = fn()
    sync_fn(out)
    first_s = time.perf_counter() - t0
    for _ in range(max(warm_iter - 1, 0)):
        out = fn()
        sync_fn(out)
    samples = []
    for _ in range(bench_iter):
        start = time.perf_counter()
        out = fn()
        sync_fn(out)
        samples.append(time.perf_counter() - start)
    med = statistics.median(samples)
    return {
        "ms": med * 1000.0,
        "ips": batch_size / max(med, 1e-9),
        "first_s": first_s,
    }


def _bench_one_jimm(name: str, args, amp_dtype, device, infer_jit) -> dict[str, object]:
    import jax
    import jax.numpy as jnp
    from flax import nnx

    import jimm
    from jimm.amp import DynamicLossScale
    from jimm.optim import make_optimizer
    from jimm.train import make_cached_train_step

    model = jimm.create_model(
        name, pretrained=False, num_classes=args.num_classes, rngs=nnx.Rngs(0)
    )
    images = jax.random.normal(
        jax.random.key(0), (args.batch_size, args.img_size, args.img_size, 3), jnp.float32
    )
    labels = jax.random.randint(jax.random.key(1), (args.batch_size,), 0, args.num_classes).astype(
        jnp.int32
    )
    entry: dict[str, object] = {}
    if args.bench in ("infer", "both"):
        model.eval()
        infer_fn = nnx.cached_partial(infer_jit, model, graph=True, graph_updates=True)
        entry["infer"] = _time_sync(
            lambda: infer_fn(images, amp=amp_dtype),
            jax.block_until_ready,
            args.batch_size,
            args.warm_iter,
            args.bench_iter,
        )
        gc.collect()
    if args.bench in ("train", "both"):
        model.train()
        opt = make_optimizer(
            model, 1e-3, 0.01, epochs=1, steps_per_epoch=100, warmup_epochs=0, min_lr=1e-3
        )
        loss_scale = DynamicLossScale() if amp_dtype == jnp.float16 else None
        step_fn = make_cached_train_step(model, opt, amp=amp_dtype, loss_scale=loss_scale)
        entry["train"] = _time_sync(
            lambda: step_fn(images, labels, args.smoothing),
            jax.block_until_ready,
            args.batch_size,
            args.warm_iter,
            args.bench_iter,
        )
    stats = device.memory_stats() or {}
    if "peak_bytes_in_use" in stats:
        entry["peak_mem_mb"] = stats["peak_bytes_in_use"] / (1024.0 * 1024.0)
    return entry


def _run_jimm_worker(args, models: list[str]) -> dict:
    import jax
    import jax.numpy as jnp
    from flax import nnx

    from jimm.amp import forward_with_precision, resolve_amp_dtype
    from jimm.compilation import configure_compilation_cache

    configure_compilation_cache(args.compilation_cache)
    amp_dtype = resolve_amp_dtype(args.amp, args.amp_dtype)
    device = jax.devices()[0]
    meta = {
        "backend": "jimm",
        "jax": jax.__version__,
        "device": f"{device.platform}:{device.device_kind}",
        "amp_dtype": "float32" if amp_dtype is None else jnp.dtype(amp_dtype).name,
    }

    @nnx.jit(static_argnames=("amp",), graph=True, graph_updates=True)
    def _infer(model, images, amp=False):
        return forward_with_precision(model, images, amp)

    rows = {}
    for name in models:
        rows[name] = _bench_one_jimm(name, args, amp_dtype, device, _infer)
        jax.clear_caches()
        gc.collect()
        print(f"[jimm] {name} done", flush=True)
    return {"meta": meta, "results": rows}


def _resolve_torch_amp(torch, device_type: str, amp: bool, amp_dtype: str):
    if not amp:
        return None
    if amp_dtype == "float16":
        return torch.float16
    if amp_dtype == "bfloat16":
        return torch.bfloat16
    if device_type == "cuda":
        major, _ = torch.cuda.get_device_capability()
        return torch.float16 if major < 8 else torch.bfloat16
    return torch.bfloat16


def _bench_one_torch(name: str, args, device, amp_dtype, use_compile: bool) -> dict[str, object]:
    import timm
    import torch
    import torch.nn.functional as F

    use_cuda = device.type == "cuda"

    def _sync(_out):
        if use_cuda:
            torch.cuda.synchronize()

    torch._dynamo.reset()
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    model = timm.create_model(name, pretrained=False, num_classes=args.num_classes).to(device)
    x = torch.randn(args.batch_size, 3, args.img_size, args.img_size, device=device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
        x = x.to(memory_format=torch.channels_last)
    y = torch.randint(0, args.num_classes, (args.batch_size,), device=device)

    entry: dict[str, object] = {}
    try:
        if args.bench in ("infer", "both"):
            model.eval()
            eval_model = torch.compile(model, mode=args.compile_mode) if use_compile else model

            def _eval_fn():
                with (
                    torch.no_grad(),
                    torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None),
                ):
                    return eval_model(x)

            entry["infer"] = _time_sync(
                _eval_fn, _sync, args.batch_size, args.warm_iter, args.bench_iter
            )
        if args.bench in ("train", "both"):
            torch._dynamo.reset()
            model.train()
            train_model = torch.compile(model, mode=args.compile_mode) if use_compile else model
            opt_kwargs = {"lr": 1e-3, "weight_decay": 0.01}
            if use_cuda:
                opt_kwargs["fused"] = True
            opt = torch.optim.AdamW(model.parameters(), **opt_kwargs)
            use_scaler = use_cuda and amp_dtype == torch.float16
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

            def _train_fn():
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device.type, dtype=amp_dtype, enabled=amp_dtype is not None
                ):
                    loss = F.cross_entropy(train_model(x), y, label_smoothing=args.smoothing)
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
                return loss

            entry["train"] = _time_sync(
                _train_fn, _sync, args.batch_size, args.warm_iter, args.bench_iter
            )
        if use_cuda:
            entry["peak_mem_mb"] = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    except Exception as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def _run_torch_worker(args, models: list[str], use_compile: bool) -> dict:
    import timm
    import torch

    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    amp_dtype = _resolve_torch_amp(torch, device.type, args.amp, args.amp_dtype)
    label = f"pt_compile({args.compile_mode})" if use_compile else "pt_eager"
    meta = {
        "backend": label,
        "torch": torch.__version__,
        "timm": timm.__version__,
        "device": torch.cuda.get_device_name(0) if use_cuda else f"cpu({torch.get_num_threads()}t)",
        "amp_dtype": "float32" if amp_dtype is None else str(amp_dtype).replace("torch.", ""),
    }

    rows = {}
    for name in models:
        rows[name] = _bench_one_torch(name, args, device, amp_dtype, use_compile)
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        print(f"[{label}] {name} done", flush=True)
    return {"meta": meta, "results": rows}


def _invoke_worker(python_exe: str, worker: str, args, out_file: Path) -> dict:
    cmd = [
        python_exe,
        str(Path(__file__).resolve()),
        "--worker",
        worker,
        "--worker-output",
        str(out_file),
        "--models",
        ",".join(_parse_models(args.models, args.model_list)),
        "--batch-size",
        str(args.batch_size),
        "--img-size",
        str(args.img_size),
        "--num-classes",
        str(args.num_classes),
        "--smoothing",
        str(args.smoothing),
        "--bench",
        args.bench,
        "--device",
        args.device,
        "--amp-dtype",
        args.amp_dtype,
        "--compile-mode",
        args.compile_mode,
        "--warm-iter",
        str(args.warm_iter),
        "--bench-iter",
        str(args.bench_iter),
        "--amp" if args.amp else "--no-amp",
        "--channels-last" if args.channels_last else "--no-channels-last",
    ]
    if args.compilation_cache:
        cmd.extend(["--compilation-cache", args.compilation_cache])
    env = os.environ.copy()
    if worker == "jimm":
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        if args.device == "cpu":
            env["JAX_PLATFORMS"] = "cpu"
    subprocess.run(cmd, env=env, check=True)
    return json.loads(out_file.read_text())


def _fmt_ips(entry: dict | None, phase: str) -> str:
    if not entry:
        return "—"
    if "error" in entry:
        return "ERR"
    val = entry.get(phase, {}).get("ips")
    return "—" if val is None else f"{val:,.1f}"


def _fmt_ratio(jimm_entry: dict | None, ref_entry: dict | None, phase: str) -> str:
    if not jimm_entry or not ref_entry or "error" in ref_entry:
        return "—"
    jv = jimm_entry.get(phase, {}).get("ips")
    rv = ref_entry.get(phase, {}).get("ips")
    if not jv or not rv:
        return "—"
    return f"{jv / rv:.2f}x"


def _print_summary(models: list[str], report: dict, bench: str) -> None:
    jimm_res = report["jimm"]["results"]
    eager_res = report["pt_eager"]["results"]
    comp_res = report.get("pt_compile", {}).get("results", {})
    has_comp = bool(comp_res)
    print("\n=== Environment ===")
    for key in ("jimm", "pt_eager", "pt_compile"):
        if key in report:
            print(f"  {key:10s}: {report[key]['meta']}")

    phases = ("infer", "train") if bench == "both" else (bench,)
    for phase in phases:
        title = "Inference" if phase == "infer" else "Training"
        print(f"\n### {title} Throughput (img/s, higher is better)\n")
        if has_comp:
            print(
                "| Model | jimm | PyTorch Eager | torch.compile | jimm / Eager | jimm / Compile |"
            )
            print("| --- | ---: | ---: | ---: | ---: | ---: |")
            for name in models:
                jr, er, cr = jimm_res.get(name), eager_res.get(name), comp_res.get(name)
                print(
                    f"| `{name}` | {_fmt_ips(jr, phase)} | {_fmt_ips(er, phase)} | "
                    f"{_fmt_ips(cr, phase)} | {_fmt_ratio(jr, er, phase)} | {_fmt_ratio(jr, cr, phase)} |"
                )
        else:
            print("| Model | jimm | PyTorch Eager | jimm / Eager |")
            print("| --- | ---: | ---: | ---: |")
            for name in models:
                jr, er = jimm_res.get(name), eager_res.get(name)
                print(
                    f"| `{name}` | {_fmt_ips(jr, phase)} | {_fmt_ips(er, phase)} | "
                    f"{_fmt_ratio(jr, er, phase)} |"
                )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", default="", help="Comma-separated model names")
    parser.add_argument("--model-list", default="", help="File containing one model name per line")
    parser.add_argument("-b", "--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--smoothing", type=float, default=0.0)
    parser.add_argument("--bench", choices=("infer", "train", "both"), default="both")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("auto", "float16", "bfloat16"), default="auto")
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune", "none"),
        default="default",
        help="torch.compile mode (pass 'none' to skip torch.compile)",
    )
    parser.add_argument("--warm-iter", type=int, default=5)
    parser.add_argument("--bench-iter", type=int, default=20)
    parser.add_argument("--compilation-cache", default="")
    parser.add_argument("--jimm-python", default=sys.executable)
    parser.add_argument("--torch-python", default=sys.executable)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    parser.add_argument(
        "--worker", choices=("jimm", "pt_eager", "pt_compile"), help=argparse.SUPPRESS
    )
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    models = _parse_models(args.models, args.model_list)
    if args.worker:
        if args.worker == "jimm":
            data = _run_jimm_worker(args, models)
        else:
            data = _run_torch_worker(args, models, use_compile=args.worker == "pt_compile")
        args.worker_output.write_text(json.dumps(data, indent=2))
        return data

    workers = [("jimm", args.jimm_python), ("pt_eager", args.torch_python)]
    if args.compile_mode != "none":
        workers.append(("pt_compile", args.torch_python))

    report: dict[str, dict] = {
        "config": {
            "models": models,
            "batch_size": args.batch_size,
            "img_size": args.img_size,
            "num_classes": args.num_classes,
            "smoothing": args.smoothing,
            "amp": args.amp,
            "amp_dtype": args.amp_dtype,
            "compile_mode": args.compile_mode,
            "channels_last": args.channels_last,
            "warm_iter": args.warm_iter,
            "bench_iter": args.bench_iter,
        }
    }
    with tempfile.TemporaryDirectory() as tmp:
        for worker, py_exe in workers:
            report[worker] = _invoke_worker(py_exe, worker, args, Path(tmp) / f"{worker}.json")

    _print_summary(models, report, args.bench)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(f"\nSaved full JSON report to {args.output}")
    return report


if __name__ == "__main__":
    main()
