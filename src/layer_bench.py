"""B02: compare three ways to deliver the same set of TSVQ codebooks."""

import hashlib

import numpy as np

from . import codec
from .spark import Spark
from .vq import greedy, train_prefixes, train_tree


SIZES = (64, 256, 1024)


def check_tree(model, reference):
    """Check all levels before converting the model to the on-disk precision."""
    levels, history = model
    expected, trace = reference
    max_center = 0.0
    for actual, target in zip(levels, expected, strict=True):
        np.testing.assert_array_equal(actual, target)
        max_center = max(max_center, float(abs(actual - target).max()))

    max_sse_delta = 0.0
    for layer, ref in zip(history, trace, strict=True):
        if layer["degenerate"] != ref["degenerate"]:
            raise AssertionError("degenerate parents changed")
        for a, b in zip(layer["iterations"], ref["iterations"], strict=True):
            if a["count"] != b["count"] or a["empty"] != b["empty"]:
                raise AssertionError("assignment counts changed")
            np.testing.assert_allclose(a["sse"], b["sse"], atol=1e-6, rtol=1e-12)
            max_sse_delta = max(max_sse_delta, abs(a["sse"] - b["sse"]))

    return max_center, max_sse_delta


def stream_metrics(stream, rgb, x, leaves):
    decoded, ids = codec.decode(stream)
    mse, psnr = codec.quality(rgb, decoded)
    return dict(
        blocks=len(ids),
        mse=mse,
        psnr=psnr,
        sse=float(np.sum((x.astype(float) - leaves[ids]) ** 2)),
        stream=len(stream),
        ratio=rgb.nbytes / len(stream),
        sha256=hashlib.sha256(stream).hexdigest(),
    )


def benchmark_layers(base, timing, out, n, rounds, rgb, batch_size):
    def independent():
        models = {}
        workers = set()
        for k in SIZES:
            with Spark(base) as engine:
                models[k] = train_tree(engine, k, n, rounds)
                workers.update(engine.workers)
        return models, len(workers)

    def shared(fuse):
        with Spark(base, fuse_moments=fuse) as engine:
            models = train_prefixes(engine, SIZES, n, rounds)
            return models, len(engine.workers)

    methods = [
        ("spark-independent", independent),
        ("spark-prefix", lambda: shared(False)),
        ("spark-fused", lambda: shared(True)),
    ]
    x = codec.cut(rgb)
    blocks = [x[i : i + batch_size] for i in range(0, len(x), batch_size)]
    reference = None
    streams = {}
    quality = {}
    checks = []
    for trial in range(4):
        for name, train in methods:
            print("running", name, trial, flush=True)
            models = timing.trial(name, n, train, trial, base.context)
            if reference is None:
                reference = models
            errors = []
            for k in SIZES:
                errors.append(check_tree(models[k], reference[k]))
                frozen = [c.astype("f4") for c in models[k][0]]
                ids = np.concatenate([greedy(part, frozen) for part in blocks])
                stream = codec.encode(ids, frozen[-1], rgb.shape)
                if k not in streams:
                    streams[k] = stream
                    quality[k] = stream_metrics(stream, rgb, x, frozen[-1])
                if stream != streams[k]:
                    raise AssertionError(f"{name} changed the K={k} stream")
                if trial == 3 and name == "spark-fused":
                    np.savez(out / f"tree-{k}.npz", *frozen)
                    (out / f"greedy-{k}.bin").write_bytes(stream)
            checks.append(
                dict(
                    method=name,
                    trial=trial,
                    max_center=max(center for center, _ in errors),
                    max_sse_delta=max(delta for _, delta in errors),
                    streams_verified=len(errors),
                )
            )
            if trial:
                print("seconds", timing.rows[name][-1]["seconds"], flush=True)
        methods = methods[1:] + methods[:1]
    return dict(
        sizes=SIZES,
        train_blocks=n,
        test_images=len(rgb),
        rounds=rounds,
        partitions=base.getNumPartitions(),
        batch_size=batch_size,
        quality=quality,
        checks=checks,
    )
