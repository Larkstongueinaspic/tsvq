"""Reproducible experiments. Run from a clean Git revision using scripts/run."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pyspark

from . import codec
from .layer_bench import benchmark_layers
from .measure import Timings
from .spark import Spark, context, materialize
from .vq import Local, Stats, bisect, greedy, lloyd, nearest, train_tree

TRAIN = Path("data/cifar-10-batches-bin/data_batch_1.bin")
TEST = TRAIN.with_name("test_batch.bin")
SEED = 42
BATCH = 4096
ROUNDS = 5
N_TRAIN = 2048
N_TEST = 1024
SCALE = 8192
STL_TRAIN = Path("data/stl10_binary/unlabeled_X.bin")
STL_TEST = STL_TRAIN.with_name("test_X.bin")
STL_N_TEST = 256


def initial(n, k, file=TRAIN, reader=codec.read_images, per=64):
    # Draw block IDs globally but read only their source images on the driver.
    ids = np.random.default_rng(SEED).choice(n * per, k, replace=False)
    return np.array(
        [codec.cut(reader(file, i // per, i // per + 1))[i % per] for i in ids],
        dtype=float,
    )


def difference(a, b, centers):
    np.testing.assert_array_equal(a.counts, b.counts)
    np.testing.assert_allclose(a.sums, b.sums, atol=1e-10, rtol=0)
    np.testing.assert_allclose(a.sse, b.sse, atol=1e-6, rtol=1e-12)
    return dict(
        count=int(a.counts.sum()),
        sse=float(a.sse.sum()),
        max_center=float(abs(a.means(centers) - b.means(centers)).max()),
        sse_delta=float(abs(a.sse.sum() - b.sse.sum())),
    )


def scaling(sc, timing):
    n, k = SCALE, 256
    centers = initial(n, k)

    def step(engine):
        stats = engine.aggregate(centers, "flat")
        stats.means(centers)
        return stats, len(stats.workers)

    local = Local(codec.batches(codec.read_images(TRAIN, 0, n)))
    reference = step(local)[0]
    if sc.master == "local[1]":
        reference = timing.time("local", n * 64, lambda: step(local))
    base = materialize(codec.image_rdd(sc, TRAIN, n, 16, BATCH))
    with Spark(base) as engine:
        result = timing.time("spark-scale", n * 64, lambda: step(engine), sc)
    base.unpersist(blocking=True)
    return difference(reference, result, centers)


def micro(sc, timing):
    n, k = 256, 64
    init = initial(n, k)
    results = []
    for size in (1, BATCH):
        base = materialize(codec.image_rdd(sc, TRAIN, n, 4, size))
        with Spark(base) as engine:

            def flat():
                stats = engine.aggregate(init, "flat")
                return stats, len(stats.workers)

            results.append(timing.time(f"spark-batch-{size}", n * 64, flat, sc))
        base.unpersist(blocking=True)

    base = materialize(codec.image_rdd(sc, TRAIN, n, 4, BATCH))
    with Spark(base) as engine:
        levels, _ = train_tree(engine, 8, n * 64, ROUNDS)
        engine.advance(levels[-1])
        centers, _ = bisect(engine.aggregate(levels[-1], "moments"), levels[-1])

        def update(serial):
            if serial:
                stats = Stats.zeros(16, 48, False)
                stats.workers.clear()
                for parent in range(8):
                    stats.add(engine.aggregate(centers, "split", parent))
            else:
                stats = engine.aggregate(centers, "split")
            stats.means(centers)
            return stats, len(stats.workers)

        slow = timing.time("spark-by-node", n * 64, lambda: update(True), sc)
        fast = timing.time("spark-layer", n * 64, lambda: update(False), sc)
    base.unpersist(blocking=True)
    return dict(
        batch=difference(*results, init),
        layer=difference(slow, fast, centers),
        children=fast.counts.tolist(),
    )


def panel(path, original, decoded):
    chosen = [0, 1, 3, 5]
    canvas = Image.new("RGB", (6 * 136 + 8, 4 * 158 + 8), "#151e2f")
    draw = ImageDraw.Draw(canvas)
    for row, i in enumerate(chosen):
        values = [
            original[i],
            decoded["flat"][i],
            decoded["full"][i],
            decoded["greedy"][i],
        ]
        for img in values[2:4]:
            values.append(
                np.clip(3 * abs(original[i].astype(int) - img), 0, 255).astype("u1")
            )
        labels = [
            f"Test {i}",
            "Flat VQ",
            "Leaves / full",
            "Tree / greedy",
            "Full error x3",
            "Greedy error x3",
        ]
        for col, (label, img) in enumerate(zip(labels, values)):
            x, y = 8 + 136 * col, 8 + 158 * row
            draw.text((x, y), label, fill="#ebf2fa", font_size=14)
            canvas.paste(
                Image.fromarray(img).resize((128, 128), Image.Resampling.NEAREST),
                (x, y + 20),
            )
    canvas.save(path)


def evaluate(out, timing, k, flat, levels, rgb):
    data = list(codec.batches(rgb))
    x = codec.cut(rgb)
    leaves = levels[-1]
    decoded = {}
    results = {}
    for mode, c in [("flat", flat), ("full", leaves), ("greedy", leaves)]:

        def search():
            ids = [
                greedy(b.x, levels) if mode == "greedy" else nearest(b.x, c)
                for b in data
            ]
            return np.concatenate(ids), 1

        ids = timing.time(f"{mode}-{k}", len(x), search)
        blob = codec.encode(ids, c, rgb.shape)
        (out / f"{mode}-{k}.bin").write_bytes(blob)
        restored, stored = codec.decode(blob)
        np.testing.assert_array_equal(stored, ids)
        decoded[mode] = restored
        mse, psnr = codec.quality(rgb, restored)
        delta = x.astype(float) - c[ids]
        results[mode] = dict(
            sse=float(np.sum(delta**2)),
            mse=mse,
            psnr=psnr,
            distances=2 * len(levels) if mode == "greedy" else k,
            index=stored.nbytes,
            book=c.nbytes,
            header=codec.HEADER.size,
            stream=len(blob),
            ratio=rgb.nbytes / len(blob),
            internal=sum(level.nbytes for level in levels[:-1])
            if mode == "greedy"
            else 0,
        )
    if results["full"]["sse"] > results["greedy"]["sse"] + 1e-6:
        raise ArithmeticError("full search SSE exceeds greedy")
    panel(out / f"images-{k}.png", rgb, decoded)
    return results


def models(sc, timing, out, suite):
    if suite == "stl":
        file, reader, per = STL_TRAIN, codec.read_stl, 576
        rgb = reader(STL_TEST, 0, STL_N_TEST)
        sizes, parts = (256,), 16
    else:
        file, reader, per = TRAIN, codec.read_images, 64
        rgb = reader(TEST, 0, N_TEST)
        sizes = (1024,) if suite == "large-k" else (64, 256)
        parts = 8
    base = materialize(codec.image_rdd(sc, file, N_TRAIN, parts, BATCH, reader))
    results = {}
    n = N_TRAIN * per
    for k in sizes:
        init = initial(N_TRAIN, k, file, reader, per)

        def train(tree):
            with Spark(base) as engine:
                model, history = (
                    train_tree(engine, k, n, ROUNDS)
                    if tree
                    else lloyd(engine, init, n, ROUNDS)
                )
                return (model, history), len(engine.workers)

        flat, log_flat = timing.time(f"spark-flat-{k}", n, lambda: train(False), sc)
        levels, log_tree = timing.time(f"spark-tree-{k}", n, lambda: train(True), sc)
        flat = flat.astype("f4")
        levels = [c.astype("f4") for c in levels]
        np.savez(out / f"models-{k}.npz", *levels, flat=flat)
        results[k] = dict(
            flat=log_flat,
            tree=log_tree,
            quality=evaluate(out, timing, k, flat, levels, rgb),
        )
    base.unpersist(blocking=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "suite", choices=["micro", "models", "scale", "stl", "large-k", "layers"]
    )
    parser.add_argument("--cores", type=int, choices=[1, 2, 4, 8, 16], default=4)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    expected = 16 if args.suite == "stl" else 4
    if args.suite != "scale" and args.cores != expected:
        parser.error(f"{args.suite} uses local[{expected}]")
    if subprocess.check_output(["git", "status", "--porcelain"]):
        parser.error("commit or isolate edits before measurement")
    out = args.root / f"{args.suite}-{args.cores}"
    out.mkdir(parents=True, exist_ok=False)
    timing = Timings()
    meta = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=platform.python_version(),
        spark=pyspark.__version__,
        numpy=np.__version__,
        java=subprocess.check_output(["java", "--version"], text=True).splitlines()[0],
        cpu=platform.machine(),
        cores=args.cores,
        seed=SEED,
    )
    with context(args.cores, out / "events") as sc:
        if args.suite == "micro":
            result = micro(sc, timing)
        elif args.suite == "scale":
            result = scaling(sc, timing)
        elif args.suite == "layers":
            base = materialize(codec.image_rdd(sc, TRAIN, N_TRAIN, 8, BATCH))
            try:
                rgb = codec.read_images(TEST, 0, N_TEST)
                result = benchmark_layers(
                    base, timing, out, N_TRAIN * 64, ROUNDS, rgb, BATCH
                )
            finally:
                base.unpersist(blocking=True)
        else:
            result = models(sc, timing, out, args.suite)
    timing.add_events(out / "events")
    report = dict(meta=meta, result=result, timing=dict(timing.summarize()))
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name, row in report["timing"].items():
        print(name, row["seconds"], row["trials"][-1])


if __name__ == "__main__":
    main()
