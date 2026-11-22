"""Figure 4. Long-lead TPI period differences and observed ENSO episodes."""

from calendar import month_abbr
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

CUTOFFS = (1997, 1999, 2001, 2003, 2005)
LEADS = np.arange(7, 13)
VERSIONS = ("A", "B")
DIFF_COLORS = ListedColormap(
    [
        "#4086c5",
        "#6fb7e3",
        "#a4ddf7",
        "#cdedf9",
        "#e5f8fb",
        "#ffffff",
        "#fffdf3",
        "#fdefae",
        "#fdc85b",
        "#fb962b",
        "#f06024",
    ]
)
DIFF_COLORS.set_under(DIFF_COLORS.colors[0])
DIFF_COLORS.set_over(DIFF_COLORS.colors[-1])
DIFF_LEVELS = np.array(
    [-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
)


def historical_episodes(record_path):
    record = pd.read_csv(record_path)
    months = pd.PeriodIndex(record.center_month, freq="M")
    assert months.equals(pd.period_range("1970-01", "2025-12", freq="M"))
    assert record.CPC_phase.isin(["El Niño", "La Niña", "Neutral"]).all()
    groups = record.CPC_phase.ne(record.CPC_phase.shift()).cumsum()
    episodes = []
    for _, group in record.groupby(groups):
        phase = group.CPC_phase.iloc[0]
        if phase != "Neutral":
            start, end = months[group.index[0]], months[group.index[-1]]
            episodes.append((phase, start, end, len(group)))
    return pd.DataFrame(episodes, columns=["phase", "start", "end", "duration_months"])


def enso_timeline(ax, episodes):
    first = pd.Period(f"{min(CUTOFFS)-20}-01", freq="M")
    stop = pd.Period(f"{max(CUTOFFS)+20}-01", freq="M")
    colors = {"El Niño": "#bd512f", "La Niña": "#306c98"}
    for event in episodes.itertuples():
        start, end = max(event.start, first), min(event.end + 1, stop)
        if start >= end:
            continue
        left = start.year + (start.month - 1) / 12
        width = (end.ordinal - start.ordinal) / 12
        height = 0.41 if event.phase == "El Niño" else -0.41
        focus = event.phase == "La Niña" and event.start == pd.Period("1998-07", "M")
        ax.bar(
            left,
            height,
            width=width,
            align="edge",
            color=colors[event.phase],
            edgecolor="#183f5f" if focus else "none",
            linewidth=1 if focus else 0,
            zorder=2,
        )
    ax.axhline(0, color="#424a50", linewidth=0.8, zorder=3)
    for cutoff in CUTOFFS:
        primary = cutoff == 2001
        color = "#333b42" if primary else "#697078"
        ax.vlines(
            cutoff,
            -0.48,
            0.66,
            colors=color,
            linestyles="--" if primary else ":",
            linewidths=1.15 if primary else 0.85,
            zorder=4,
        )
        ax.text(
            cutoff,
            0.74,
            str(cutoff),
            ha="center",
            va="bottom",
            fontsize=8.5,
            weight="bold" if primary else "normal",
            color=color,
        )
    ax.text(
        CUTOFFS[0] - 1.3,
        0.74,
        "Window boundaries",
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#525b63",
    )
    for label, y in (("El Niño", 0.25), ("La Niña", -0.25)):
        ax.text(
            -0.012,
            y,
            label,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=colors[label],
            weight="bold",
            fontsize=10,
        )
    ax.annotate(
        "Jul 1998–Feb 2001  (32 months)",
        xy=(1999.85, -0.42),
        xytext=(2003.0, -0.84),
        fontsize=9,
        ha="left",
        va="center",
        color="#244e70",
        arrowprops=dict(
            arrowstyle="-",
            color="#306c98",
            lw=0.8,
            shrinkA=2,
            shrinkB=1,
            connectionstyle="angle,angleA=180,angleB=90,rad=0",
        ),
    )
    ax.set(
        xlim=(first.year, stop.year),
        ylim=(-1.05, 1.08),
        yticks=[],
        xticks=[first.year, *range(1980, 2021, 5), stop.year - 1],
    )
    ax.ticklabel_format(axis="x", useOffset=False, style="plain")
    ax.tick_params(axis="x", labelsize=8.5, length=2.5, color="#767d83", pad=3)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#adb3b7")
    ax.spines["bottom"].set_linewidth(0.6)


def monthly_contrast_figure(cells, episodes, output, dpi):
    fig, axes = plt.subplots(2, 5, figsize=(13.7, 6.9), sharex=True, sharey=True)
    left, right = 0.085, 0.924
    fig.subplots_adjust(
        left=left, right=right, top=0.695, bottom=0.08, wspace=0.15, hspace=0.15
    )
    enso_timeline(fig.add_axes([left, 0.826, right - left, 0.146]), episodes)
    for col, c in enumerate(CUTOFFS):
        for row, v in enumerate(VERSIONS):
            ax = axes[row, col]
            z = cells[(cells.cutoff == c) & (cells.version == v)].pivot(
                index="verification_month", columns="lead", values="late_minus_early_R"
            )
            np.testing.assert_array_equal(z.columns, LEADS)
            np.testing.assert_array_equal(z.index, np.arange(1, 13))
            im = ax.pcolormesh(
                np.arange(6.5, 13),
                np.arange(0.5, 13.5),
                z,
                cmap=DIFF_COLORS,
                norm=BoundaryNorm(DIFF_LEVELS, DIFF_COLORS.N),
                shading="flat",
            )
            ax.set(
                ylim=(12.5, 0.5),
                xticks=LEADS,
                yticks=np.arange(1, 13),
                yticklabels=list(month_abbr)[1:],
            )
            ax.tick_params(labelsize=7, length=2)
            if row == 0:
                ax.set_title(
                    f"{c}–{c+19} minus\n{c-20}–{c-1}",
                    fontsize=10,
                    fontweight="bold" if c == 2001 else "normal",
                )
            if row == 1:
                ax.set_xlabel("Lead (months)", fontsize=8)
            if col == 0:
                ax.set_ylabel(
                    ("Unfiltered TPI" if row == 0 else "Detrended TPI")
                    + "\nVerification month",
                    fontsize=9,
                )
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.939, 0.097, 0.012, 0.58]),
        ticks=DIFF_LEVELS,
        extend="both",
    )
    bar.ax.tick_params(labelsize=8.5)
    bar.set_label("Later minus earlier correlation", fontsize=9, labelpad=3)

    fig.set_facecolor("white")
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Draw the five TPI cutoff contrasts with the observed ENSO timeline."
    )
    parser.add_argument(
        "contrasts",
        type=Path,
        help="External table of cutoff,version,verification_month,lead,late_minus_early_R for leads 7–12.",
    )
    parser.add_argument(
        "phases",
        type=Path,
        help="External monthly CPC phase table with center_month and CPC_phase for 1970–2025.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figure4.png"),
        help="Output image path (PNG, PDF, or another Matplotlib format).",
    )
    parser.add_argument(
        "--dpi", type=int, default=300, help="Raster output resolution."
    )
    args = parser.parse_args()
    monthly_contrast_figure(
        pd.read_csv(args.contrasts),
        historical_episodes(args.phases),
        args.output,
        args.dpi,
    )
