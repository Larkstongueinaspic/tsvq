"""Generate publication-grade CPU search benchmark and kernel profile figure.

Reads evidence/C03/cpu.json and writes evidence/C03/search.pdf and search.png.
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
import numpy as np

OUT = Path("evidence/C03")
DATA = json.loads((OUT / "cpu.json").read_text(encoding="utf-8"))

INK = "#1B2128"
GRID = "#DFE4EA"

mpl.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.6,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "ytick.minor.size": 2.0,
        "ytick.minor.width": 0.55,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)


def main() -> None:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(9.4, 3.65), gridspec_kw={"width_ratios": [1.06, 1.0]}
    )
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.24, top=0.81, wspace=0.28)

    # ------------------------------------------------------------------
    # (a) Encoding latency scaling vs. codebook size K (CIFAR-10, B=4096)
    # ------------------------------------------------------------------
    ks = ["64", "256", "1024"]
    x_pos = np.arange(len(ks), dtype=float)

    series = [
        ("full", "Full search", "#4B6584", "--", "s", "#FFFFFF", 4),
        ("greedy", "Original tree", "#1E272E", "-.", "^", "#FFFFFF", 5),
        ("bisector", "Bisector tree", "#B83227", "-", "o", "#B83227", 6),
    ]

    legend_handles_a = []
    for key, label, color, ls, marker, mfc, z in series:
        meds, lo_err, hi_err = [], [], []
        for k in ks:
            rec = DATA[k]["results"]["4096"][key]
            med = rec["seconds"] * 1000.0
            trials = np.array(rec["trials"], dtype=float) * 1000.0
            meds.append(med)
            lo_err.append(max(0.0, med - float(trials.min())))
            hi_err.append(max(0.0, float(trials.max()) - med))

        ax_a.errorbar(
            x_pos,
            meds,
            yerr=[lo_err, hi_err],
            color=color,
            linestyle=ls,
            linewidth=1.75,
            marker=marker,
            markersize=5.6,
            markerfacecolor=mfc,
            markeredgecolor=color,
            markeredgewidth=1.35,
            elinewidth=0.85,
            capsize=2.3,
            capthick=0.8,
            zorder=z,
        )
        legend_handles_a.append(
            Line2D(
                [0],
                [0],
                color=color,
                linestyle=ls,
                linewidth=1.75,
                marker=marker,
                markersize=5.4,
                markerfacecolor=mfc,
                markeredgecolor=color,
                markeredgewidth=1.3,
                label=label,
            )
        )

    ax_a.set_yscale("log")
    ax_a.set_xlim(-0.28, 2.28)
    ax_a.set_ylim(16.0, 480.0)
    yticks = [20, 50, 100, 200, 400]
    yminor = [30, 40, 60, 70, 80, 90, 300]
    ax_a.yaxis.set_major_locator(FixedLocator(yticks))
    ax_a.yaxis.set_major_formatter(FixedFormatter([str(v) for v in yticks]))
    ax_a.yaxis.set_minor_locator(FixedLocator(yminor))
    ax_a.yaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xticks(x_pos, [f"${k}$" for k in ks])
    ax_a.set_xlabel("Codebook size $K$", labelpad=5)
    ax_a.set_ylabel("Encoding latency (ms)")
    ax_a.grid(axis="y", which="major", color=GRID, linestyle="--", linewidth=0.65)
    ax_a.legend(
        handles=legend_handles_a,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=3,
        columnspacing=1.1,
        handlelength=1.9,
        handletextpad=0.45,
        borderpad=0.0,
    )
    ax_a.text(
        0.5,
        -0.295,
        "(a) Encoding latency (CIFAR-10, $B = 4096$)",
        transform=ax_a.transAxes,
        ha="center",
        va="top",
        fontsize=9.8,
    )

    # ------------------------------------------------------------------
    # (b) Original tree kernel breakdown (100% normalized stacked bars)
    # ------------------------------------------------------------------
    cfgs = [
        ("64", "CIFAR\n$K=64$"),
        ("256", "CIFAR\n$K=256$"),
        ("1024", "CIFAR\n$K=1024$"),
        ("stl-256", "STL-10\n$K=256$"),
    ]
    # cpu.json profile order: ['index', 'cast', 'subtract', 'sum_squares']
    stack_spec = [
        (2, "Subtract", "#2B5B84"),
        (0, "Gather", "#6C95B5"),
        (1, "Cast (FP64)", "#B8CEE0"),
        (3, "Sum of squares", "#2F7D6D"),
    ]

    shares = np.zeros((len(cfgs), 4), dtype=float)
    for i, (key, _) in enumerate(cfgs):
        secs = np.array(DATA[key]["results"]["profile"]["seconds"], dtype=float)
        shares[i] = 100.0 * secs / secs.sum()

    xb = np.arange(len(cfgs), dtype=float)
    bottom = np.zeros(len(cfgs), dtype=float)
    bar_w = 0.46
    for idx, label, color in stack_spec:
        vals = shares[:, idx]
        ax_b.bar(
            xb,
            vals,
            width=bar_w,
            bottom=bottom,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.85,
            label=label,
            zorder=3,
        )
        bottom += vals

    ax_b.set_xlim(-0.55, len(cfgs) - 0.45)
    ax_b.set_ylim(0.0, 102.0)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xticks(xb, [lbl for _, lbl in cfgs])
    ax_b.set_ylabel("Kernel time share (%)")
    ax_b.grid(axis="y", color=GRID, linestyle="--", linewidth=0.65)
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        columnspacing=1.2,
        handlelength=1.1,
        handletextpad=0.45,
        labelspacing=0.25,
        borderpad=0.0,
    )
    ax_b.text(
        0.5,
        -0.295,
        "(b) Original tree kernel breakdown",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=9.8,
    )

    fig.savefig(OUT / "search.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "search.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
