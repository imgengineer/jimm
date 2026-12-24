"""Unit tests for jimm.train."""

import os
import shutil
import tempfile

import cv2  # pyright: ignore[reportMissingImports]
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pytest
from flax import nnx

from jimm.augment import MixupCutmix
from jimm.checkpoint import CheckpointManager
from jimm.data import create_loader
from jimm.models.nfnet import ScaledStdConv
from jimm.preprocess import ImagePreprocess, mixup_cutmix, normalize_images, random_erasing
from jimm.registry import create_model
from jimm.train import (
    StepMetrics,
    _mean_metrics,
    _validate_batch,
    cross_entropy,
    eval_step,
    fsdp_shard_model,
    init_distributed,
    main,
    make_cached_eval_step,
    make_cached_train_step,
    make_optimizer,
    prefetch_to_device,
    train_step,
    train_step_with_metrics,
)


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("custom_conv", [False, True])
def test_amp_compute_preserves_master_weights_and_batch_statistics(amp, custom_conv):
    class Model(nnx.Module):
        def __init__(self):
            rngs = nnx.Rngs(0)
            self.conv = (
                ScaledStdConv(3, 4, kernel=1, rngs=rngs)
                if custom_conv
                else nnx.Conv(3, 4, (1, 1), rngs=rngs)
            )
            self.bn = nnx.BatchNorm(4, rngs=rngs)
            self.fc = nnx.Linear(4, 2, rngs=rngs)

        def __call__(self, x):
            expected = jnp.bfloat16 if amp else jnp.float32
            x = self.conv(x)
            assert x.dtype == expected
            x = self.fc(self.bn(x).mean(axis=(1, 2)))
            assert x.dtype == expected
            return x

    model = Model()
    model.train()
    optimizer = make_optimizer(model, 0.01, 0.0, 1, 2)
    images = jnp.ones((2, 4, 4, 3))
    labels = jnp.array([0, 1])
    cached_train = make_cached_train_step(model, optimizer, amp=amp)
    for _ in range(2):
        loss, _ = cached_train(images, labels)
        assert loss.dtype == jnp.float32
        assert bool(jnp.isfinite(loss))
    model.eval()
    loss, _ = make_cached_eval_step(model, amp=amp)(images, labels)
    assert bool(jnp.isfinite(loss))
    assert model.bn.mean[...].dtype == model.bn.var[...].dtype == jnp.float32
    assert all(p.dtype == jnp.float32 for p in jax.tree.leaves(nnx.state(model, nnx.Param)))
    assert model.fc.dtype is None


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("mixing", [False, True])
def test_cached_training_matches_public_step_with_shared_rngs(amp, mixing):
    class Model(nnx.Module):
        def __init__(self):
            rngs = nnx.Rngs(0)
            self.fc1 = nnx.Linear(3, 8, rngs=rngs)
            self.bn = nnx.BatchNorm(8, rngs=rngs)
            self.drop1 = nnx.Dropout(0.2, rngs=rngs)
            self.drop2 = nnx.Dropout(0.2, rngs=rngs)
            self.fc2 = nnx.Linear(8, 2, rngs=rngs)

        def __call__(self, x):
            x = self.drop2(self.drop1(self.bn(self.fc1(x))))
            return self.fc2(x.mean(axis=(1, 2)))

    model = Model()
    model.train()
    reference = nnx.clone(model)
    optimizer = make_optimizer(model, 0.01, 0.01, 1, 10)
    reference_optimizer = make_optimizer(reference, 0.01, 0.01, 1, 10)
    mixup = MixupCutmix(mixup_alpha=0.4, cutmix_alpha=1.0, num_classes=2) if mixing else None
    cached = make_cached_train_step(model, optimizer, amp=amp, mixup=mixup)
    images = jax.random.normal(jax.random.key(1), (4, 4, 4, 3))
    labels = jnp.array([0, 1, 1, 0])
    for step in range(3):
        rng = jax.random.key(step + 2)
        actual = (
            cached(images, labels, 0.1, rng=rng)
            if step % 2 == 0
            else cached(images, labels, smoothing=0.1, rng=rng)
        )
        expected = train_step(
            reference,
            reference_optimizer,
            images,
            labels,
            smoothing=0.1,
            amp=amp,
            mixup=mixup,
            rng=rng,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
        actual_state = jax.tree.leaves(nnx.state((model, optimizer)))
        expected_state = jax.tree.leaves(nnx.state((reference, reference_optimizer)))
        assert len(actual_state) == len(expected_state)
        for actual_leaf, expected_leaf in zip(actual_state, expected_state):
            if jax.dtypes.issubdtype(actual_leaf.dtype, jax.dtypes.prng_key):
                actual_leaf = jax.random.key_data(actual_leaf)
                expected_leaf = jax.random.key_data(expected_leaf)
            np.testing.assert_allclose(actual_leaf, expected_leaf, rtol=1e-6, atol=1e-6)
    assert int(optimizer.step[...]) == 3
    assert model.fc1.dtype is model.fc2.dtype is None

    model.eval()
    reference.eval()
    np.testing.assert_allclose(
        make_cached_eval_step(model, amp=amp)(images, labels),
        eval_step(reference, images, labels, amp=amp),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.fixture
def temp_dataset():
    root = tempfile.mkdtemp()
    for split in ["train", "val"]:
        for cls in ["cat", "dog"]:
            os.makedirs(f"{root}/{split}/{cls}", exist_ok=True)
            for i in range(4):
                img = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
                cv2.imwrite(
                    f"{root}/{split}/{cls}/img_{i}.png",
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                )
    yield root
    shutil.rmtree(root, ignore_errors=True)


def test_cross_entropy():
    logits = jnp.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]], dtype=jnp.float32)
    labels = jnp.array([0, 1], dtype=jnp.int32)

    loss_plain = cross_entropy(logits, labels, smoothing=0.0)
    assert float(loss_plain) > 0.0

    loss_smooth = cross_entropy(logits, labels, smoothing=0.1)
    assert float(loss_smooth) > 0.0
    assert float(loss_smooth) != float(loss_plain)

    soft_labels = nnx.one_hot(labels, 3).astype(jnp.float32)
    loss_soft = cross_entropy(logits, soft_labels)
    assert float(loss_soft) > 0.0

    with pytest.raises(ValueError, match="labels shape"):
        cross_entropy(logits, jnp.array([0], dtype=jnp.int32))
    with pytest.raises(ValueError, match="logits must be 2-D"):
        cross_entropy(logits[None], labels)
    with pytest.raises(ValueError, match="labels shape"):
        cross_entropy(logits, jnp.ones((2, 2)))
    with pytest.raises(ValueError, match="integer class ids"):
        cross_entropy(logits, labels.astype(jnp.float32))
    with pytest.raises(ValueError, match="floating-point targets"):
        cross_entropy(logits, nnx.one_hot(labels, 3).astype(jnp.int32))
    with pytest.raises(ValueError, match="smoothing"):
        cross_entropy(logits, labels, smoothing=1.1)


def test_batch_validation_and_metric_aggregation():
    images = jnp.ones((2, 8, 8, 3))
    labels = jnp.array([0, 1])
    _validate_batch(images, labels)
    with pytest.raises(ValueError, match="NHWC"):
        _validate_batch(images[..., :1], labels)
    with pytest.raises(ValueError, match="batch size"):
        _validate_batch(images, labels[:1])

    assert _mean_metrics([1.0, 3.0], [0.2, 0.6]) == pytest.approx((2.0, 0.4))
    assert _mean_metrics([1.0, 3.0], [0.2, 0.6], [3, 1]) == pytest.approx((1.5, 0.3))
    with pytest.raises(ValueError, match="non-empty"):
        _mean_metrics([], [])
    with pytest.raises(ValueError, match="one positive"):
        _mean_metrics([1.0], [0.5], [0])
    with pytest.raises(FloatingPointError, match="non-finite"):
        _mean_metrics([jnp.nan], [0.5])


def test_make_optimizer():
    m = create_model("resnet18", num_classes=5, rngs=nnx.Rngs(0))
    opt1 = make_optimizer(
        m, lr=1e-3, weight_decay=0.01, epochs=1, steps_per_epoch=10, clip_grad=0.0
    )
    assert isinstance(opt1, nnx.Optimizer)

    opt2 = make_optimizer(
        m, lr=1e-3, weight_decay=0.01, epochs=1, steps_per_epoch=10, clip_grad=1.0
    )
    assert isinstance(opt2, nnx.Optimizer)

    one_step = make_optimizer(m, lr=1e-3, weight_decay=0.01, epochs=1, steps_per_epoch=1)
    assert isinstance(one_step, nnx.Optimizer)

    for kwargs in (
        {"lr": float("nan")},
        {"warmup_ratio": -1},
        {"min_lr_ratio": 2},
    ):
        options = dict(lr=1e-3, weight_decay=0.01, epochs=1, steps_per_epoch=10)
        options.update(kwargs)
        with pytest.raises(ValueError):
            make_optimizer(m, **options)


def test_make_optimizer_weight_decay_excludes_1d_params():
    """timm-style grouping: ndim<=1 params (bias/norm) get no weight decay."""

    @nnx.jit
    def zero_grad_step(model, optimizer):
        grads = nnx.grad(lambda m: jnp.zeros((), jnp.float32))(model)
        optimizer.update(model, grads)

    def run(weight_decay):
        m = create_model("resnet18", num_classes=5, rngs=nnx.Rngs(0))
        init = jax.tree.map(lambda p: jnp.array(p), nnx.to_pure_dict(nnx.state(m, nnx.Param)))
        opt = make_optimizer(m, lr=1e-3, weight_decay=weight_decay, epochs=1, steps_per_epoch=10)
        # step 0 is a no-op (warmup lr=0); step 1 applies lr=peak
        zero_grad_step(m, opt)
        zero_grad_step(m, opt)
        return init, nnx.to_pure_dict(nnx.state(m, nnx.Param))

    init, after_no_wd = run(0.0)
    _, after_wd = run(0.1)

    # zero grads + wd=0 -> nothing moves
    for path, leaf in jax.tree.flatten_with_path(after_no_wd)[0]:
        ref = {
            tuple(param_path): value for param_path, value in jax.tree.flatten_with_path(init)[0]
        }[tuple(path)]
        assert float(jnp.abs(jnp.asarray(leaf) - jnp.asarray(ref)).max()) == 0.0

    flat_init = {
        tuple(param_path): value for param_path, value in jax.tree.flatten_with_path(init)[0]
    }
    saw_kernel = False
    for path, leaf in jax.tree.flatten_with_path(after_wd)[0]:
        ref = flat_init[tuple(path)]
        diff = float(jnp.abs(jnp.asarray(leaf) - jnp.asarray(ref)).max())
        if leaf.ndim >= 2:
            saw_kernel = saw_kernel or diff > 0
        else:
            assert diff == 0.0, f"1-D param at {path} received weight decay"
    assert saw_kernel, "no kernel received weight decay"


def test_train_and_eval_step():
    m = create_model("resnet18", num_classes=5, rngs=nnx.Rngs(0))
    m.train()
    opt = make_optimizer(m, lr=1e-3, weight_decay=0.01, epochs=1, steps_per_epoch=10)

    images = jnp.ones((2, 224, 224, 3), dtype=jnp.float32)
    labels = jnp.array([0, 1], dtype=jnp.int32)

    loss, acc = train_step(m, opt, images, labels, smoothing=0.1)
    assert float(loss) > 0.0
    assert 0.0 <= float(acc) <= 1.0

    soft_labels = nnx.one_hot(labels, 5)
    soft_loss, soft_acc = train_step(m, opt, images, soft_labels)
    assert float(soft_loss) > 0.0
    assert 0.0 <= float(soft_acc) <= 1.0

    m.eval()
    v_loss, v_acc = eval_step(m, images, labels)
    assert float(v_loss) > 0.0
    assert 0.0 <= float(v_acc) <= 1.0

    # AMP path and cached wrappers use the same train/eval semantics.
    m.train()
    amp_loss, amp_acc = train_step(m, opt, images, labels, amp=True)
    assert float(amp_loss) > 0.0
    assert 0.0 <= float(amp_acc) <= 1.0

    cached_train = make_cached_train_step(m, opt, amp=True)
    cached_loss, cached_acc = cached_train(images, labels, 0.1)
    assert float(cached_loss) > 0.0
    assert 0.0 <= float(cached_acc) <= 1.0

    mixup = MixupCutmix(mixup_alpha=0.8, cutmix_alpha=1.0, num_classes=5)
    mixed_train = make_cached_train_step(m, opt, mixup=mixup)
    mixed_loss, mixed_acc = mixed_train(images, labels, 0.1, rng=jax.random.PRNGKey(0))
    assert float(mixed_loss) > 0.0
    assert 0.0 <= float(mixed_acc) <= 1.0

    plain_cached_train = make_cached_train_step(m, opt)
    plain_loss, plain_acc = plain_cached_train(images, labels, 0.0)
    assert float(plain_loss) > 0.0
    assert 0.0 <= float(plain_acc) <= 1.0

    m.eval()
    cached_eval = make_cached_eval_step(m, amp=True)
    cached_v_loss, cached_v_acc = cached_eval(images, labels)
    assert float(cached_v_loss) > 0.0
    assert 0.0 <= float(cached_v_acc) <= 1.0

    plain_cached_eval = make_cached_eval_step(m)
    plain_v_loss, plain_v_acc = plain_cached_eval(images, labels)
    assert float(plain_v_loss) > 0.0
    assert 0.0 <= float(plain_v_acc) <= 1.0


def test_uint8_loader_with_device_normalization_matches_host_normalization(temp_dataset):
    options = dict(
        batch_size=3,
        img_size=24,
        is_training=False,
        num_workers=0,
        mean=(0.5, 0.4, 0.3),
        std=(0.2, 0.3, 0.4),
    )
    host = create_loader(f"{temp_dataset}/val", **options)
    device = create_loader(f"{temp_dataset}/val", normalize=False, **options)
    preprocess = ImagePreprocess(mean=options["mean"], std=options["std"], re_prob=1.0)
    try:
        host_batches, device_batches = list(host), list(device)
        assert len(host_batches) == len(device_batches) == 3
        for expected, actual in zip(host_batches, device_batches):
            assert actual["image"].dtype == np.uint8
            normalized = jax.jit(normalize_images, static_argnums=1)(actual["image"], preprocess)
            np.testing.assert_allclose(normalized, expected["image"], rtol=1e-6, atol=1e-6)
    finally:
        host.close()
        device.close()
    with pytest.raises(ValueError, match="uint8"):
        normalize_images(jnp.zeros((1, 2, 2, 3)), preprocess)
    with pytest.raises(ValueError, match="normalize"):
        create_loader(f"{temp_dataset}/val", batch_size=1, normalize=1)


@pytest.mark.parametrize("mode", ["const", "rand", "pixel"])
def test_device_random_erasing_matches_timm_box_semantics(mode):
    images = jnp.ones((64, 32, 32, 3))
    preprocess = ImagePreprocess(re_prob=1.0, re_mode=mode)
    erased = np.asarray(
        jax.jit(random_erasing, static_argnums=2)(images, jax.random.key(0), preprocess)
    )
    for sample in erased:
        changed = np.any(sample != 1.0, axis=-1)
        rows, cols = np.flatnonzero(changed.any(1)), np.flatnonzero(changed.any(0))
        box = sample[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        # One rectangle covering 2%-33% of the image, as timm's RandomErasing draws.
        assert changed.sum() == box.shape[0] * box.shape[1]
        assert 0.015 <= changed.mean() <= 0.35
        if mode == "const":
            assert not box.any()  # zero is the dataset mean after normalization
        elif mode == "rand":
            assert np.ptp(box.reshape(-1, 3), axis=0).max() == 0
        else:
            assert np.ptp(box) > 0

    half = ImagePreprocess(re_prob=0.5, re_count=3)
    erased = np.asarray(random_erasing(jnp.ones((256, 16, 16, 3)), jax.random.key(1), half))
    fractions = (erased[..., 0] == 0).mean(axis=(1, 2))
    assert 0.35 <= np.mean(fractions > 0) <= 0.65
    assert fractions.max() <= 0.36  # boxes share the area budget
    unchanged = random_erasing(images, jax.random.key(0), ImagePreprocess(re_prob=0.0))
    np.testing.assert_array_equal(unchanged, images)


def test_cached_step_normalizes_and_erases_uint8_batches():
    class Model(nnx.Module):
        def __init__(self):
            rngs = nnx.Rngs(0)
            self.conv = nnx.Conv(3, 4, (3, 3), rngs=rngs)
            self.fc = nnx.Linear(4, 2, rngs=rngs)

        def __call__(self, x):
            assert x.dtype != jnp.uint8
            return self.fc(nnx.relu(self.conv(x)).mean(axis=(1, 2)))

    model = Model()
    reference = nnx.clone(model)
    optimizer = make_optimizer(model, 0.01, 0.01, 1, 10)
    reference_optimizer = make_optimizer(reference, 0.01, 0.01, 1, 10)
    preprocess = ImagePreprocess(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25), re_prob=0.5)
    mixup = MixupCutmix(mixup_alpha=0.4, cutmix_alpha=1.0, num_classes=2)
    images = jnp.asarray(np.random.default_rng(0).integers(0, 256, (4, 8, 8, 3), dtype=np.uint8))
    labels = jnp.array([0, 1, 1, 0])
    cached = make_cached_train_step(model, optimizer, mixup=mixup, preprocess=preprocess)
    for step in range(2):
        rng = jax.random.key(step)
        actual = cached(images, labels, 0.1, rng=rng)
        expected = train_step(
            reference,
            reference_optimizer,
            images,
            labels,
            smoothing=0.1,
            mixup=mixup,
            rng=rng,
            preprocess=preprocess,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="rng"):
        train_step(model, optimizer, images, labels, preprocess=preprocess)
    with pytest.raises(ValueError, match="uint8"):
        cached(images.astype(jnp.float32), labels, 0.1, rng=rng)

    # Evaluation only normalizes, matching a float batch normalized beforehand.
    model.eval()
    normalized = (images.astype(jnp.float32) / 255.0 - 0.5) / 0.25
    np.testing.assert_allclose(
        make_cached_eval_step(model, preprocess=preprocess)(images, labels),
        eval_step(model, normalized, labels),
        rtol=1e-5,
        atol=1e-6,
    )


def test_eval_step_ignores_padded_examples():
    class LogitModel(nnx.Module):
        def __call__(self, images):
            return images[:, 0, 0, :]

    logits = jnp.array(
        [
            [4.0, 1.0, 0.0],
            [0.0, 4.0, 1.0],
            [10.0, 0.0, 0.0],
        ]
    )
    images = logits[:, None, None, :]
    labels = jnp.array([0, 1, 2], dtype=jnp.int32)
    valid = jnp.array([True, True, False])

    loss, accuracy = eval_step(LogitModel(), images, labels, valid=valid)
    expected_loss = cross_entropy(logits[:2], labels[:2])
    assert float(loss) == pytest.approx(float(expected_loss))
    assert float(accuracy) == pytest.approx(1.0)


def test_jax_mixup_cutmix_modes():
    images = jnp.ones((4, 8, 8, 3), dtype=jnp.float32)
    labels = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    for mode in ("batch", "pair", "elem"):
        for cutmix in (False, True):
            config = MixupCutmix(
                mixup_alpha=0.8 if not cutmix else 0.0,
                cutmix_alpha=1.0 if cutmix else 0.0,
                prob=1.0,
                mode=mode,
                num_classes=4,
            )
            mixed_images, mixed_labels = mixup_cutmix(images, labels, jax.random.PRNGKey(0), config)
            assert mixed_images.shape == images.shape
            assert mixed_labels.shape == (4, 4)
            np.testing.assert_allclose(np.asarray(mixed_labels).sum(axis=1), 1.0)


def test_jax_mixup_identity_applies_label_smoothing():
    images = jnp.ones((4, 8, 8, 3), dtype=jnp.float32)
    labels = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    config = MixupCutmix(
        mixup_alpha=0.8,
        cutmix_alpha=0.0,
        prob=0.5,
        mode="batch",
        label_smoothing=0.1,
        num_classes=4,
    )
    # PRNGKey(0) draws uniform ~0.948 >= prob, so this batch takes the
    # identity (skip-mixing) branch.
    mixed_images, mixed_labels = mixup_cutmix(images, labels, jax.random.PRNGKey(0), config)
    # Batches that skip mixing must still receive smoothed soft targets.
    expected = np.eye(4) * 0.9 + 0.1 / 4
    np.testing.assert_allclose(np.asarray(mixed_labels), expected)
    np.testing.assert_allclose(np.asarray(mixed_images), images)


def test_fsdp_shard_model():
    mesh = jax.sharding.Mesh(jax.devices(), ("data",))
    m = create_model("resnet18", num_classes=5, rngs=nnx.Rngs(0))
    opt = make_optimizer(m, lr=1e-3, weight_decay=0.01, epochs=1, steps_per_epoch=10)

    fsdp_shard_model(m, mesh)
    fsdp_shard_model(opt, mesh)

    # Check model variables have NamedSharding
    for _, node in nnx.graph.iter_graph(m):
        if isinstance(node, nnx.Variable):
            val = node.get_value()
            if isinstance(val, jax.Array):
                assert hasattr(val, "sharding")


def test_init_distributed(monkeypatch):
    calls = []
    monkeypatch.setattr(
        jax.distributed,
        "initialize",
        lambda **kwargs: calls.append(kwargs),
    )
    init_distributed("127.0.0.1:12345", num_processes=2, process_id=1)
    assert calls == [
        {
            "coordinator_address": "127.0.0.1:12345",
            "num_processes": 2,
            "process_id": 1,
        }
    ]

    def fail_initialize():
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(jax.distributed, "initialize", fail_initialize)
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    monkeypatch.setenv("JAX_COORDINATOR_ADDRESS", "127.0.0.1:12345")
    init_distributed()


def test_main_training_cli(temp_dataset, monkeypatch):
    out_dir = tempfile.mkdtemp()
    try:
        # Keep a validation tail so the CLI exercises padding and metric masking.
        os.remove(f"{temp_dataset}/val/cat/img_3.png")
        profile_calls = []
        monkeypatch.setattr(
            jax.profiler, "start_trace", lambda path: profile_calls.append(("start", path))
        )
        monkeypatch.setattr(
            jax.profiler, "stop_trace", lambda: profile_calls.append(("stop", None))
        )
        # Run 1 quick epoch CLI on synthetic dataset
        main(
            [
                "--model",
                "resnet18",
                "--data-dir",
                temp_dataset,
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--img-size",
                "32",
                "--num-classes",
                "2",
                "--workers",
                "0",
                "--steps-per-epoch",
                "1",
                "--profile-step",
                "0",
                "--profile-dir",
                f"{out_dir}/profiles",
                "--output",
                out_dir,
            ]
        )
        assert profile_calls == [
            ("start", f"{out_dir}/profiles"),
            ("stop", None),
        ]
        # Check checkpoint exists (step-numbered manager layout)
        assert os.path.exists(f"{out_dir}/resnet18/0")

        # Run with --fsdp
        main(
            [
                "--model",
                "resnet18",
                "--data-dir",
                temp_dataset,
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--img-size",
                "32",
                "--num-classes",
                "2",
                "--workers",
                "0",
                "--fsdp",
                "--output",
                out_dir,
            ]
        )

        # Test batch size divisibility error by mocking local_devices
        monkeypatch.setattr(jax, "local_devices", lambda: [None, None])
        with pytest.raises(ValueError, match="divisible by local device count"):
            main(
                [
                    "--model",
                    "resnet18",
                    "--data-dir",
                    temp_dataset,
                    "--batch-size",
                    "3",  # 3 is not divisible by 2
                    "--output",
                    out_dir,
                ]
            )
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


@pytest.mark.parametrize(
    "options",
    [
        ["--prefetch", "0"],
        ["--log-interval", "0"],
        ["--steps-per-epoch", "0"],
        ["--max-to-keep", "0"],
        ["--workers", "-1"],
        ["--profile-step", "0"],
        ["--profile-dir", "profiles"],
        ["--profile-step", "-1", "--profile-dir", "profiles"],
        ["--lr", "nan"],
        ["--mixup-alpha", "-1"],
        ["--smoothing", "1.1"],
        ["--drop-path", "1"],
        ["--dist-num-processes", "2"],
        [
            "--dist-coordinator-address",
            "localhost:1",
            "--dist-num-processes",
            "2",
            "--dist-process-id",
            "2",
        ],
    ],
)
def test_main_rejects_invalid_cli(options):
    with pytest.raises(SystemExit, match="2"):
        main(["--data-dir", "unused", *options])


def test_main_training_cli_resume(temp_dataset, capsys):
    out_dir = tempfile.mkdtemp()
    try:
        common = [
            "--model",
            "resnet18",
            "--data-dir",
            temp_dataset,
            "--batch-size",
            "4",
            "--img-size",
            "32",
            "--num-classes",
            "2",
            "--workers",
            "0",
            "--log-interval",
            "1",
            "--output",
            out_dir,
        ]
        main([*common, "--epochs", "2", "--max-to-keep", "1"])
        assert os.path.exists(f"{out_dir}/resnet18/1")
        output = capsys.readouterr().out
        assert "epoch   0 [   2/2]" in output
        assert "epoch   1 [   1/2]" in output
        assert "epoch   1 [   2/2]" in output

        # Resume continues from the latest checkpoint instead of restarting.
        main([*common, "--epochs", "3", "--resume"])
        assert "[Resume] Restored checkpoint at epoch 1" in capsys.readouterr().out
        assert os.path.exists(f"{out_dir}/resnet18/2")
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def _restored_run_state(manager_directory: str, step: int) -> tuple[dict, dict]:
    """Read the raw model/optimizer dictionaries stored at ``step``."""
    manager = ocp.CheckpointManager(manager_directory)
    try:
        item = manager.restore(step, args=ocp.args.StandardRestore())
    finally:
        manager.close()
    return item["model"], item["optimizer"]


def _assert_state_identical(actual: dict, expected: dict, label: str) -> None:
    actual_leaves = jax.tree.leaves(actual)
    expected_leaves = jax.tree.leaves(expected)
    assert len(actual_leaves) == len(expected_leaves), label
    for index, (a, b) in enumerate(zip(actual_leaves, expected_leaves)):
        a, b = jnp.asarray(a), jnp.asarray(b)
        if jnp.issubdtype(a.dtype, jax.dtypes.prng_key):
            a = jax.random.key_data(a)
        if jnp.issubdtype(b.dtype, jax.dtypes.prng_key):
            b = jax.random.key_data(b)
        assert np.array_equal(np.asarray(a), np.asarray(b)), f"{label} (leaf {index})"


def test_resume_reproduces_uninterrupted_training(temp_dataset, capsys, monkeypatch):
    """A crash must only pause training, not change the trajectory it was on.

    The interrupted branch uses the same ``--epochs`` as the uninterrupted one so the
    cosine schedule matches, and stops right after the epoch-1 checkpoint commits. For
    epoch 2 to match bitwise, the restore has to bring back AdamW moments, the model's
    RNG streams (drop path), and the data-stream offset, which ``set_start_step``
    replays. Mixup and random erasing also run through the per-step RNG.
    """
    root = tempfile.mkdtemp()
    try:
        common = [
            "--model",
            "resnet18",
            "--data-dir",
            temp_dataset,
            "--batch-size",
            "4",
            "--img-size",
            "32",
            "--num-classes",
            "2",
            "--workers",
            "0",
            "--log-interval",
            "1",
            "--seed",
            "0",
            "--drop-path",
            "0.2",
            "--mixup",
            "0.2",
            "--reprob",
            "0.3",
        ]
        uninterrupted = f"{root}/uninterrupted"
        interrupted = f"{root}/interrupted"

        main([*common, "--epochs", "3", "--output", uninterrupted])
        capsys.readouterr()

        # Two epochs of the three-epoch schedule, then "crash" once epoch 1 is safe.
        original_save = CheckpointManager.save

        def save_then_stop(self, step, *args, **kwargs):
            saved = original_save(self, step, *args, **kwargs)
            if int(step) == 1:
                self.wait_until_finished()
                raise SystemExit(0)
            return saved

        monkeypatch.setattr(CheckpointManager, "save", save_then_stop)
        with pytest.raises(SystemExit):
            main([*common, "--epochs", "3", "--output", interrupted])
        monkeypatch.undo()

        # Restart from the crash and finish the run.
        main([*common, "--epochs", "3", "--output", interrupted, "--resume"])
        assert "[Resume] Restored checkpoint at epoch 1" in capsys.readouterr().out

        for step in (1, 2):
            expected_model, expected_optimizer = _restored_run_state(
                f"{uninterrupted}/resnet18", step
            )
            actual_model, actual_optimizer = _restored_run_state(f"{interrupted}/resnet18", step)
            _assert_state_identical(actual_model, expected_model, f"model at step {step}")
            _assert_state_identical(
                actual_optimizer, expected_optimizer, f"optimizer at step {step}"
            )
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_prefetch_to_device():
    mesh = jax.sharding.Mesh(jax.devices(), ("data",))
    P = jax.sharding.PartitionSpec
    data_sharding = jax.sharding.NamedSharding(mesh, P("data", None, None, None))
    label_sharding = jax.sharding.NamedSharding(
        mesh,
        P(
            "data",
        ),
    )

    dummy_batches = [
        {
            "image": np.ones((2, 16, 16, 3), dtype=np.float32),
            "label": np.array([0, 1], dtype=np.int32),
        },
        {
            "image": np.ones((2, 16, 16, 3), dtype=np.float32) * 2,
            "label": np.array([1, 0], dtype=np.int32),
        },
    ]

    stream = prefetch_to_device(iter(dummy_batches), data_sharding, label_sharding, prefetch_size=2)
    items = list(stream)
    assert len(items) == 2
    for images, labels in items:
        assert isinstance(images, jax.Array)
        assert isinstance(labels, jax.Array)
        assert images.shape == (2, 16, 16, 3)
        assert labels.shape == (2,)

    masked_batches = [dict(dummy_batches[0], valid=np.array([True, False]))]
    masked_items = list(
        prefetch_to_device(
            iter(masked_batches),
            data_sharding,
            label_sharding,
            prefetch_size=1,
            mask_sharding=label_sharding,
        )
    )
    assert len(masked_items) == 1
    _, _, valid = masked_items[0]
    assert valid.shape == (2,)
    assert valid.dtype == jnp.bool_

    with pytest.raises(ValueError, match="prefetch_size"):
        list(
            prefetch_to_device(iter(dummy_batches), data_sharding, label_sharding, prefetch_size=0)
        )


def test_train_step_with_metrics():
    m = create_model("resnet18", num_classes=5, rngs=nnx.Rngs(0))
    m.train()
    opt = make_optimizer(m, lr=1e-3, weight_decay=0.01, epochs=1, steps_per_epoch=10)

    images = jnp.ones((2, 224, 224, 3), dtype=jnp.float32)
    labels = jnp.array([0, 1], dtype=jnp.int32)

    metrics = train_step_with_metrics(m, opt, images, labels, smoothing=0.1)
    assert isinstance(metrics, StepMetrics)
    assert float(metrics.loss) > 0.0
    assert 0.0 <= float(metrics.accuracy) <= 1.0
    assert float(metrics.grad_norm) >= 0.0


def test_mean_metrics_accepts_device_counts():
    losses = [jnp.array(1.0), jnp.array(3.0)]
    accs = [jnp.array(0.2), jnp.array(0.6)]
    counts = [jnp.array(3, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)]
    assert _mean_metrics(losses, accs, counts) == pytest.approx((1.5, 0.3))
    with pytest.raises(ValueError, match="one positive"):
        _mean_metrics([jnp.array(1.0)], [jnp.array(0.5)], [jnp.array(0, dtype=jnp.int32)])


def test_batchnorm_amp_eval_preserves_fp32_variance_precision():
    from jimm.layers import BatchNorm
    from jimm.train import _forward_with_precision

    class Net(nnx.Module):
        def __init__(self):
            self.bn = BatchNorm(4, epsilon=1e-5, rngs=nnx.Rngs(0))

        def __call__(self, x):
            return self.bn(x)

    net = Net()
    # Small variances where quantizing var to bfloat16 before rsqrt(var + eps) loses precision.
    net.bn.mean.set_value(jnp.array([0.5, -0.5, 1.0, -1.0], jnp.float32))
    net.bn.var.set_value(jnp.array([1.23e-5, 2.34e-5, 3.45e-5, 4.56e-5], jnp.float32))
    net.eval()

    x = jax.random.normal(jax.random.key(0), (2, 4, 4, 4), jnp.float32)
    actual = _forward_with_precision(net, x, amp=True)
    inv = jax.lax.rsqrt(net.bn.var[...] + 1e-5) * net.bn.scale[...]
    expected = (
        (x.astype(jnp.bfloat16) - net.bn.mean[...].astype(jnp.bfloat16)) * inv.astype(jnp.bfloat16)
        + net.bn.bias[...].astype(jnp.bfloat16)
    ).astype(jnp.float32)
    np.testing.assert_array_equal(actual, expected)
    assert net.bn.dtype is None


@pytest.mark.parametrize("amp_dtype", [jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize(
    "name,sz,kwargs",
    [
        ("resnetv2_50x1_bit", 64, {}),
        ("vit_base_patch16_xp_224", 224, {"depth": 1}),
        ("gemma4_vit_167m", 96, {"depth": 1}),
        ("gcvit_xxtiny", 224, {"depths": (1, 1, 1, 1)}),
        ("mvitv2_tiny", 224, {"depths": (1, 1, 1, 1)}),
        ("levit_128s", 224, {}),
        ("shvit_s1", 224, {}),
        ("efficientvit_m0", 224, {}),
        (
            "iformer_t",
            64,
            {"dims": (8, 16, 24, 32), "depths": (1, 1, 3, 3), "attn_groups": (0, 0, 1, 1)},
        ),
        (
            "efficientvim_m1",
            64,
            {"embed_dim": (16, 24, 32), "depths": (1, 1, 1), "state_dim": (4, 3, 2)},
        ),
        ("halonet26t", 256, {}),
        ("edgenext_xx_small", 256, {}),
        ("efficientnet_cc_b0_4e", 224, {}),
        ("swiftformer_xs", 224, {}),
        ("xcit_nano_12_p16_224", 224, {}),
        ("lambda_resnet26rpt_256", 256, {}),
    ],
)
def test_amp_has_no_fp32_conv_or_dot_leaks(name, sz, kwargs, amp_dtype):
    import warnings

    from jimm.train import _forward_with_precision

    model = nnx.eval_shape(lambda: create_model(name, num_classes=5, rngs=nnx.Rngs(0), **kwargs))
    model.eval()
    graphdef, state = nnx.split(model)
    x = jax.ShapeDtypeStruct((2, sz, sz, 3), jnp.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        jaxpr = jax.make_jaxpr(
            lambda st, img: _forward_with_precision(nnx.merge(graphdef, st), img, amp=amp_dtype)
        )(state, x)
    assert not caught, f"{name} emitted FutureWarning under AMP: {[str(w.message) for w in caught]}"
    for eqn in jaxpr.jaxpr.eqns:
        if eqn.primitive.name in ("conv_general_dilated", "dot_general"):
            assert eqn.invars[0].aval.dtype == amp_dtype, (
                f"{name}: {eqn.primitive.name} leaked {eqn.invars[0].aval.dtype} under {amp_dtype}"
            )
            assert eqn.invars[1].aval.dtype == amp_dtype, (
                f"{name}: {eqn.primitive.name} rhs leaked {eqn.invars[1].aval.dtype} under {amp_dtype}"
            )


def test_resolve_amp_dtype_auto_adapts_to_gpu_generation(monkeypatch):
    import jimm.train as train_mod
    from jimm.train import resolve_amp_dtype

    assert resolve_amp_dtype(False, "auto") is None
    assert resolve_amp_dtype(True, "float16") == jnp.float16
    assert resolve_amp_dtype(True, "bfloat16") == jnp.bfloat16
    assert resolve_amp_dtype(jnp.float16) == jnp.float16
    assert resolve_amp_dtype("fp16") == jnp.float16
    assert resolve_amp_dtype("bf16") == jnp.bfloat16

    monkeypatch.setattr(train_mod, "gpu_compute_capability", lambda: (7, 5))
    assert resolve_amp_dtype(True, "auto") == jnp.float16
    assert resolve_amp_dtype("auto") == jnp.float16

    monkeypatch.setattr(train_mod, "gpu_compute_capability", lambda: (8, 0))
    assert resolve_amp_dtype(True, "auto") == jnp.bfloat16

    monkeypatch.setattr(train_mod, "gpu_compute_capability", lambda: None)
    assert resolve_amp_dtype(True, "auto") == jnp.bfloat16

    with pytest.raises(ValueError, match="unsupported AMP dtype"):
        resolve_amp_dtype(True, "int8")


def test_fp16_dynamic_loss_scale_grows_and_skips_overflows():
    from jimm.train import DynamicLossScale

    class BNNet(nnx.Module):
        def __init__(self):
            rngs = nnx.Rngs(0)
            self.conv = nnx.Conv(3, 4, (3, 3), rngs=rngs)
            self.bn = nnx.BatchNorm(4, rngs=rngs)
            self.fc = nnx.Linear(4, 3, rngs=rngs)

        def __call__(self, x):
            return self.fc(nnx.relu(self.bn(self.conv(x))).mean(axis=(1, 2)))

    model = BNNet()
    model.train()
    opt = make_optimizer(model, 1e-2, 0.01, 1, 10)
    loss_scale = DynamicLossScale(init_scale=64.0, growth_interval=2)
    step = make_cached_train_step(model, opt, amp=jnp.float16, loss_scale=loss_scale)

    images = jax.random.normal(jax.random.key(0), (2, 8, 8, 3), jnp.float32)
    labels = jnp.array([0, 2], jnp.int32)

    l1, _ = step(images, labels, 0.0)
    assert bool(jnp.isfinite(l1))
    assert float(loss_scale.scale[...]) == 64.0 and int(loss_scale.counter[...]) == 1
    assert int(opt.step[...]) == 1

    l2, _ = step(images, labels, 0.0)
    assert bool(jnp.isfinite(l2))
    assert float(loss_scale.scale[...]) == 128.0 and int(loss_scale.counter[...]) == 0
    assert int(opt.step[...]) == 2

    # Force FP16 gradient overflow via a large scale and verify full state rollback.
    loss_scale.scale[...] = jnp.float32(2.0**20)
    params_before = jax.tree.map(np.array, nnx.state(model, nnx.Param))
    bn_before = jax.tree.map(np.array, nnx.state(model, nnx.BatchStat))
    opt_before = jax.tree.map(np.array, nnx.state(opt))

    step(images, labels, 0.0)
    assert float(loss_scale.scale[...]) == 2.0**19 and int(loss_scale.counter[...]) == 0
    assert int(opt.step[...]) == 2
    for after, before in zip(
        jax.tree.leaves(nnx.state(model, nnx.Param)), jax.tree.leaves(params_before)
    ):
        np.testing.assert_array_equal(after, before)
    for after, before in zip(
        jax.tree.leaves(nnx.state(model, nnx.BatchStat)), jax.tree.leaves(bn_before)
    ):
        np.testing.assert_array_equal(after, before)
    for after, before in zip(jax.tree.leaves(nnx.state(opt)), jax.tree.leaves(opt_before)):
        np.testing.assert_array_equal(after, before)


def test_grad_accum_matches_full_batch_and_supports_fp16_stateful_models():
    from jimm.layers import DropPath
    from jimm.train import DynamicLossScale

    class SimpleConvNet(nnx.Module):
        def __init__(self):
            rngs = nnx.Rngs(0)
            self.conv = nnx.Conv(3, 8, (3, 3), rngs=rngs)
            self.fc = nnx.Linear(8, 4, rngs=rngs)

        def __call__(self, x):
            return self.fc(nnx.relu(self.conv(x)).mean(axis=(1, 2)))

    full_model = SimpleConvNet()
    accum_model = nnx.clone(full_model)
    full_opt = make_optimizer(full_model, 1e-2, 0.01, 1, 10)
    accum_opt = make_optimizer(accum_model, 1e-2, 0.01, 1, 10)
    images = jax.random.normal(jax.random.key(0), (8, 8, 8, 3), jnp.float32)
    labels = jnp.array([0, 1, 2, 3, 1, 2, 3, 0], jnp.int32)

    full_loss, full_acc = train_step(full_model, full_opt, images, labels, smoothing=0.1)
    cached_accum = make_cached_train_step(accum_model, accum_opt)
    accum_loss, accum_acc = cached_accum(images.reshape(2, 4, 8, 8, 3), labels.reshape(2, 4), 0.1)
    np.testing.assert_allclose(float(accum_loss), float(full_loss), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(float(accum_acc), float(full_acc), rtol=1e-5, atol=1e-6)
    for actual, expected in zip(
        jax.tree.leaves(nnx.state(accum_model, nnx.Param)),
        jax.tree.leaves(nnx.state(full_model, nnx.Param)),
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    # Stateful model with BatchNorm, DropPath, uint8 device preprocessing, Mixup, and FP16 loss scale.
    class StatefulNet(nnx.Module):
        def __init__(self):
            rngs = nnx.Rngs(0)
            self.conv = nnx.Conv(3, 4, (3, 3), rngs=rngs)
            self.bn = nnx.BatchNorm(4, rngs=rngs)
            self.dp = DropPath(0.2, rngs=rngs)
            self.fc = nnx.Linear(4, 3, rngs=rngs)

        def __call__(self, x):
            h = nnx.relu(self.bn(self.conv(x)))
            h = h + self.dp(h)
            return self.fc(h.mean(axis=(1, 2)))

    model = StatefulNet()
    model.train()
    opt = make_optimizer(model, 1e-2, 0.01, 1, 10)
    loss_scale = DynamicLossScale(init_scale=64.0, growth_interval=2)
    preprocess = ImagePreprocess(re_prob=0.5)
    mixup = MixupCutmix(mixup_alpha=0.4, cutmix_alpha=0.4, num_classes=3)
    step = make_cached_train_step(
        model, opt, amp=jnp.float16, mixup=mixup, preprocess=preprocess, loss_scale=loss_scale
    )
    uint8_micros = jnp.asarray(
        np.random.default_rng(0).integers(0, 256, (2, 4, 8, 8, 3), dtype=np.uint8)
    )
    micro_labels = jnp.array([[0, 1, 2, 0], [1, 2, 0, 1]], jnp.int32)
    loss, _ = step(uint8_micros, micro_labels, 0.1, rng=jax.random.key(0))
    assert bool(jnp.isfinite(loss)) and int(opt.step[...]) == 1

    loss_scale.scale[...] = jnp.float32(2.0**20)
    params_before = jax.tree.map(np.array, nnx.state(model, nnx.Param))
    bn_before = jax.tree.map(np.array, nnx.state(model, nnx.BatchStat))
    step(uint8_micros, micro_labels, 0.1, rng=jax.random.key(1))
    assert float(loss_scale.scale[...]) == 2.0**19 and int(opt.step[...]) == 1
    for after, before in zip(
        jax.tree.leaves(nnx.state(model, nnx.Param)), jax.tree.leaves(params_before)
    ):
        np.testing.assert_array_equal(after, before)
    for after, before in zip(
        jax.tree.leaves(nnx.state(model, nnx.BatchStat)), jax.tree.leaves(bn_before)
    ):
        np.testing.assert_array_equal(after, before)
