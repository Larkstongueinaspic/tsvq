"""Draw the B02 comparisons from the archived Spark trials."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parents[1] / "evidence" / "B02"
METHODS = ("spark-independent", "spark-prefix", "spark-fused")


def figure(report):
    cfg = report["result"]
    rows = [report["timing"][method] for method in METHODS]
    depths = [k.bit_length() - 1 for k in cfg["sizes"]]
    layers = [sum(depths), max(depths), max(depths)]
    # Each level runs one moments reduction plus one reduction per Lloyd round.
    reduce_jobs = [n * (cfg["rounds"] + 1) for n in layers]
    jobs = [row["trials"][0]["jobs"] for row in rows]
    counts = [total - reduce for total, reduce in zip(jobs, reduce_jobs)]
    speedup = rows[0]["seconds"] / rows[-1]["seconds"]
    blue, orange = mpl.rcParams["axes.prop_cycle"].by_key()["color"][:2]
    ink, muted = "#152E43", "#42596A"

    fig, (left, right) = plt.subplots(1, 2, figsize=(13.8, 6.1))
    fig.subplots_adjust(left=0.153, right=0.966, top=0.66, bottom=0.15, wspace=0.17)
    fig.text(0.037, 0.88, f"同时生成三档码本，TSVQ 建树加速 {speedup:.2f} 倍",
             color=ink, fontsize=23, weight="bold")
    sizes = "、".join(map(str, cfg["sizes"]))
    fig.text(0.037, 0.80,
             f"CIFAR-10     K = {sizes}     {cfg['train_blocks']:,} 个训练块     "
             f"Spark local[{report['meta']['cores']}]     {cfg['partitions']} 分区"
             f"     每层 {cfg['rounds']} 轮",
             color=muted, fontsize=13)

    y = [2, 1, 0]
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DBE2E8", linewidth=0.8)
        ax.tick_params(length=0, colors=muted, pad=8, labelsize=11)
        ax.set_ylim(-0.54, 2.48)
    left.set_title("Spark 作业数", loc="left", fontsize=16, color=ink, pad=14)
    left.set_yticks(y, ["分别建三棵树", "共享层前缀", "共享前缀并\n合并换层统计"],
                    fontsize=13, color=ink)
    left.set(xlim=(0, 190), xticks=[0, 40, 80, 120, 160])
    left.barh(y, reduce_jobs, height=0.32, color=blue, label="统计归约")
    left.barh(y, counts, left=reduce_jobs, height=0.32, color=orange,
              hatch="///", edgecolor="white", linewidth=0, label="单独 count")
    left.legend(loc="lower right", bbox_to_anchor=(1, 1.018), ncols=2,
                fontsize=11, frameon=False, handlelength=1.4, columnspacing=1.0)
    right.set_title("建树耗时（秒）", loc="left", fontsize=16, color=ink, pad=14)
    right.set(xlim=(0, 46), xticks=[0, 10, 20, 30, 40], yticks=[])
    right.text(1, 1.068, "圆点为中位数，下方为三次实测", ha="right",
               transform=right.transAxes, fontsize=11, color=muted)
    for i, pos in enumerate(y):
        left.text(jobs[i] + 4, pos, str(jobs[i]), va="center",
                  color=ink, fontsize=15, weight="bold")
        left.text(0, pos - 0.34, f"{reduce_jobs[i]} 次归约 + {counts[i]} 次 count",
                  va="center", color=muted, fontsize=11)
        seconds = rows[i]["seconds"]
        right.hlines(pos, 0, seconds, color=blue, linewidth=3)
        right.plot(seconds, pos, "o", color=blue, markersize=10)
        right.text(seconds + 1.3, pos, f"{seconds:.2f}", va="center",
                   color=ink, fontsize=15, weight="bold")
        trials = "   /   ".join(f"{t['seconds']:.2f}" for t in rows[i]["trials"])
        right.text(0, pos - 0.34, trials, va="center", color=muted, fontsize=11)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="Chinese TTF, TTC or OTF font file")
    args = parser.parse_args()
    if args.font:
        font_manager.fontManager.addfont(args.font)
        mpl.rcParams["font.family"] = font_manager.FontProperties(fname=args.font).get_name()
    else:
        mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
    chart = figure(json.loads((OUT / "layers.json").read_text(encoding="utf-8")))
    chart.savefig(OUT / "layers.png", dpi=180, facecolor="white")
    plt.close(chart)
