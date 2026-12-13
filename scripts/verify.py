"""Cross-check benchmark artifacts without importing the training or codec modules."""

import json
from pathlib import Path
from statistics import median
import struct
import sys

import numpy as np


def check_stream(directory, k, mode, metrics, rgb, blocks, levels):
    stream = (directory / f"{mode}-{k}.bin").read_bytes()
    assert struct.unpack_from("<4sIHHI", stream) == (b"VQ01", 1024, 32, 32, k)
    assert len(stream) == metrics["stream"] == 16 + k * 192 + 65536
    assert metrics["ratio"] == rgb.nbytes / len(stream)
    centers = np.frombuffer(stream, "<f4", 48 * k, 16).reshape(k, 48).astype(float)
    ids = np.frombuffer(stream, "u1", offset=16 + 192 * k)
    if mode != "flat":
        np.testing.assert_array_equal(centers, levels[-1])
    else:
        np.testing.assert_array_equal(centers, levels[0])
    # Direct subtraction, bounded memory, including every test block.
    for offset in range(0, len(ids), 256):
        x = blocks[offset : offset + 256]
        if mode == "greedy":
            labels = np.zeros(len(x), dtype=int)
            for children in levels[1:]:
                pairs = children.reshape(-1, 2, 48)[labels]
                labels = 2 * labels + np.sum((x[:, None] - pairs) ** 2, axis=2).argmin(
                    axis=1
                )
        else:
            labels = np.sum((x[:, None] - centers) ** 2, axis=2).argmin(axis=1)
        np.testing.assert_array_equal(labels, ids[offset : offset + len(x)])
    recon = centers[ids]
    np.testing.assert_allclose(
        np.sum((blocks - recon) ** 2), metrics["sse"], rtol=1e-12
    )
    mse = np.mean((blocks - np.round(recon.clip(0, 255))) ** 2)
    assert mse == metrics["mse"]
    np.testing.assert_allclose(10 * np.log10(255**2 / mse), metrics["psnr"], rtol=1e-13)
    print(k, mode, "verified", len(ids), "blocks and search paths")


def main(root):
    reports = {
        p.parent.name: json.loads(p.read_text()) for p in root.glob("*/report.json")
    }
    assert set(reports) == {
        "micro-4",
        "models-4",
        "scale-1",
        "scale-2",
        "scale-4",
        "scale-8",
    }
    assert len({r["meta"]["commit"] for r in reports.values()}) == 1
    for report in reports.values():
        for key, row in report["timing"].items():
            trials = row["trials"]
            assert len(trials) == 3 and row["seconds"] == median(
                t["seconds"] for t in trials
            )
            assert all(t["seconds"] > 0 for t in trials)
            if key.startswith("spark"):
                assert all(
                    t["workers"] > 0 and t["jobs"] > 0 and t["tasks"] >= t["jobs"]
                    for t in trials
                )
    for name in ("batch", "layer"):
        stats = reports["micro-4"]["result"][name]
        assert (
            stats["count"] == 16384
            and stats["max_center"] <= 1e-10
            and stats["sse_delta"] <= 1e-6
        )
    base = reports["scale-1"]["timing"]["spark-scale"]["seconds"]
    for p in (1, 2, 4, 8):
        report = reports[f"scale-{p}"]
        stats = report["result"]
        assert (
            stats["count"] == 524288
            and stats["max_center"] <= 1e-10
            and stats["sse_delta"] <= 1e-6
        )
        elapsed = report["timing"]["spark-scale"]["seconds"]
        print(
            "cores",
            p,
            "seconds",
            elapsed,
            "speedup",
            base / elapsed,
            "efficiency",
            base / elapsed / p,
        )
    records = np.fromfile(
        "data/cifar-10-batches-bin/test_batch.bin", "u1", count=1024 * 3073
    )
    rgb = records.reshape(1024, 3073)[:, 1:].reshape(1024, 3, 32, 32)
    blocks = (
        np.stack(
            [
                rgb[:, :, i : i + 4, j : j + 4].transpose(0, 2, 3, 1)
                for i in range(0, 32, 4)
                for j in range(0, 32, 4)
            ],
            axis=1,
        )
        .reshape(-1, 48)
        .astype(float)
    )
    directory = root / "models-4"
    for k in (64, 256):
        model = reports["models-4"]["result"][str(k)]
        assert len(model["tree"]) == k.bit_length() - 1
        for trace in [model["flat"]] + [layer["iterations"] for layer in model["tree"]]:
            assert len(trace) == 5 and all(r["count"] == 131072 for r in trace)
            assert all(a["sse"] + 1e-6 >= b["sse"] for a, b in zip(trace, trace[1:]))
        quality = model["quality"]
        assert quality["full"]["sse"] <= quality["greedy"]["sse"] + 1e-6
        with np.load(directory / f"models-{k}.npz") as code:
            levels = [code["flat"]] + [
                code[f"arr_{i}"] for i in range(k.bit_length() - 1)
            ]
        for mode in ("flat", "full", "greedy"):
            check_stream(directory, k, mode, quality[mode], rgb, blocks, levels)
    print("All artifact checks passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    main(Path(sys.argv[1]))
