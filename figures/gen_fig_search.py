"""Replot the recorded CPU timings. Requires Matplotlib and Noto Sans CJK SC."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

out = Path("evidence/C03")
data = json.loads((out / "cpu.json").read_text())
font = Path("data/NotoSansCJKsc-Regular.otf")
if font.exists():
    font_manager.fontManager.addfont(font)
ink, teal, coral, gray = "#20384A", "#16786E", "#DB582F", "#7994A5"
mpl.rcParams.update(
    {
        "font.family": "Noto Sans CJK SC",
        "font.size": 10,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#BECDD2",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "legend.frameon": False,
        "savefig.bbox": "tight",
    }
)
fig, (a, b) = plt.subplots(
    1, 2, figsize=(10.2, 3.8), gridspec_kw={"width_ratios": [1.45, 1]}
)
fig.subplots_adjust(left=0.06, right=0.97, bottom=0.18, top=0.71, wspace=0.33)
fig.text(0.015, 0.925, "树搜索的耗时随码本增大而缓慢上升", size=15, weight="bold")
fig.text(
    0.015,
    0.837,
    "CIFAR-10   /   65,536 个测试块   /   单线程 CPU   /   每批 4,096 块",
    color="#526E7E",
)
ks = ["64", "256", "1024"]
for j, (key, label, color) in enumerate(
    [
        ("full", "同叶全搜索", gray),
        ("greedy", "原树搜索", ink),
        ("bisector", "分界面树搜索", coral),
    ]
):
    times = [data[k]["results"]["4096"][key]["seconds"] * 1000 for k in ks]
    bars = a.bar(
        np.arange(3) + 0.27 * (j - 1), times, width=0.24, color=color, label=label
    )
    a.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
a.grid(axis="y", color="#E1E9EB")
a.set_xticks(np.arange(3), [f"K = {k}" for k in ks])
a.set_ylim(0, 390)
a.set_ylabel("编码耗时（毫秒）")
a.legend(loc="upper left", fontsize=9, handlelength=1, handleheight=0.85)
parts = np.array(data["256"]["results"]["profile"]["seconds"])
share = 100 * parts / parts.sum()
labels = ["按编号取中心", "转为双精度", "逐项相减", "平方求和"]
order = np.argsort(share)
bars = b.barh(
    np.arange(4),
    share[order],
    height=0.57,
    color=[teal if i == 2 else gray for i in order],
)
b.set_yticks(np.arange(4), np.array(labels)[order])
b.bar_label(bars, labels=[f"{v:.1f}%" for v in share[order]], padding=4, size=9)
b.set_xlim(0, 50)
b.set_xticks([])
b.spines["bottom"].set_visible(False)
b.set_title("K = 256  原树搜索的四项操作耗时占比", size=10, loc="right")
b.set_xlabel("仅在四项操作之间归一化", size=9, color="#526E7E")
fig.savefig(out / "search.pdf", metadata={"CreationDate": None})
fig.savefig(out / "search.png", dpi=300)
