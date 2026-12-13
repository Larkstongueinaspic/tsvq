"""CPU search ablations and optional single-device exhaustive distance benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from . import codec
from .measure import compare
from .search import TreeEncoder
from .vq import greedy, nearest


def instrument(batches, levels, expected):
    # Split the reference operations for diagnosis only. Timings for actual
    # comparisons come from the uninstrumented kernels.
    trials = []
    for i in range(4):
        times = np.zeros(4)
        outputs = []
        for x in batches:
            node = np.zeros(len(x), dtype=np.int32)
            for c in levels:
                left = 2 * node

                def cost(ids):
                    start = perf_counter()
                    selected = c[ids]
                    got = perf_counter()
                    cast = selected.astype(np.float64, copy=False)
                    converted = perf_counter()
                    del selected
                    diff = x - cast
                    subtracted = perf_counter()
                    del cast
                    value = np.einsum("ij,ij->i", diff, diff)
                    done = perf_counter()
                    times[0] += got - start
                    times[1] += converted - got
                    times[2] += subtracted - converted
                    times[3] += done - subtracted
                    return value

                node = left + (cost(left + 1) < cost(left))
            outputs.append(node)
        np.testing.assert_array_equal(np.concatenate(outputs), expected)
        if i:
            trials.append(times.tolist())
    return dict(
        order=["index", "cast", "subtract", "sum_squares"],
        trials=trials,
        seconds=np.median(trials, axis=0).tolist(),
    )


def cpu_sweep(x, levels, expected, reference):
    prepared = [c.astype(np.float64) for c in levels]
    load = []
    for i in range(6):
        start = perf_counter()
        encoder = TreeEncoder(levels)
        if i:
            load.append(perf_counter() - start)
    result = dict(
        prepare=load,
        plane_bytes=sum(a.nbytes + b.nbytes + c.nbytes for a, b, c in encoder.planes),
    )
    for size in (256, 1024, 4096):
        batches = [x[i : i + size] for i in range(0, len(x), size)]

        def run(fn):
            return np.concatenate([fn(part) for part in batches])

        methods = {
            "full": lambda: run(lambda a: nearest(a, levels[-1])),
            "greedy": lambda: run(lambda a: greedy(a, levels)),
            "centers64": lambda: run(lambda a: greedy(a, prepared)),
            "both64": lambda: run(lambda a: greedy(a.astype(float), prepared)),
            "bisector": lambda: run(encoder.encode),
        }
        check = {key: reference if key == "full" else expected for key in methods}
        result[size] = compare(methods, check)
        if size == 4096:
            result["profile"] = instrument(batches, levels, expected)
    return result


def models(directory, k, shape):
    path = directory / f"models-{k}.npz"
    with np.load(path) as book:
        levels = [book[f"arr_{i}"] for i in range(k.bit_length() - 1)]
    ids = []
    for mode in ("greedy", "full"):
        stream = (directory / f"{mode}-{k}.bin").read_bytes()
        _, stored = codec.decode(stream)
        if stream != codec.encode(stored, levels[-1], shape):
            raise ValueError("model and stream differ")
        ids.append(stored)
    provenance = dict(
        commit=json.loads((directory / "report.json").read_text())["meta"]["commit"],
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    return levels, *ids, provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cpu", "gpu"])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain"]):
        parser.error("benchmark requires clean Git revision")
    if args.out.exists():
        parser.error("use a new output file")
    report = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        numpy=np.__version__,
        device=args.device,
    )
    rgb = codec.read_images("data/cifar-10-batches-bin/test_batch.bin", 0, 1024)
    cases = [(str(k), k, args.base / "models-4", rgb) for k in (64, 256)]
    cases.append(("1024", 1024, args.extra / "large-k-4", rgb))
    if args.device == "cpu" and (args.extra / "stl-16/report.json").exists():
        cases.append(
            (
                "stl-256",
                256,
                args.extra / "stl-16",
                codec.read_stl("data/stl10_binary/test_X.bin", 0, 256),
            )
        )
    if args.device == "gpu":
        from .device import single_device, gpu_sweep

        torch, report["hardware"] = single_device()
    for name, k, directory, images in cases:
        x = codec.cut(images)
        levels, expected, reference, source = models(directory, k, images.shape)
        if args.device == "cpu":
            row = cpu_sweep(x, levels, expected, reference)
        else:
            row = gpu_sweep(torch, x, levels[-1], reference)
        report[name] = dict(source=source, blocks=len(x), results=row)
        print(
            name,
            {name: round(res["seconds"] * 1000, 3) for name, res in row[4096].items()},
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
