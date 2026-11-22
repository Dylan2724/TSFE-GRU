"""Figure 5. Observed Niño3.4 and NPI relationships and hindcast diagnostics."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def panel_label(axis, label):
    axis.text(
        0.02,
        0.98,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=22,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.9},
        zorder=20,
    )


def plot(table, output, dpi):
    periods = ("1981-2000", "2001-2020")
    lags = np.arange(-12, 13)
    leads = np.arange(1, 13)
    panel_a, panel_b, panel_c_skill, panel_c_enso, panel_d = {}, {}, {}, {}, {}

    def series(panel, index, period, coordinates):
        rows = (
            table.loc[
                (table["panel"] == panel)
                & (table["index"] == index)
                & (table["period"] == period)
            ]
            .set_index("lead_or_lag")
            .sort_index()
        )
        np.testing.assert_array_equal(rows.index.to_numpy(), coordinates)
        return rows["value"].to_numpy()

    for period in periods:
        for index in ("IPO", "PDO"):
            key = (index, period)
            panel_a[key] = series("a", index, period, lags)
            panel_b[key] = series("b", index, period, leads)
            contrasts = table.loc[
                (table["panel"] == "c")
                & (table["index"] == index)
                & (table["period"] == period)
            ].set_index("diagnostic")["value"]
            panel_c_skill[key] = contrasts.at["MAM-JJA skill contrast, leads 7-12"]
            panel_c_enso[key] = contrasts.at["MAM-JJA ENSO-coupling contrast"]
        panel_d[period] = series("d", "PDO", period, lags)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.linewidth": 1.5,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 11.55))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    early_label, late_label = periods
    colors = {"IPO": "#2f6fb0", "PDO": "#b75a1a"}
    for index_name in ("IPO", "PDO"):
        ax_a.plot(
            lags,
            panel_a[(index_name, early_label)],
            color=colors[index_name],
            lw=3.0,
            label=f"{index_name} {early_label}",
        )
        ax_a.plot(
            lags,
            panel_a[(index_name, late_label)],
            color=colors[index_name],
            lw=3.0,
            ls="--",
            label=f"{index_name} {late_label}",
        )
    ax_a.axhline(0, color="0.55", lw=1.4)
    ax_a.axvline(0, color="0.55", lw=1.4, ls=":")
    ax_a.set_xlim(-12, 12)
    ax_a.set_ylim(-0.35, 1.0)
    ax_a.set_xticks([-12, -6, 0, 6, 12])
    ax_a.set_yticks(np.arange(-0.2, 1.01, 0.2))
    ax_a.set_xlabel("Niño3.4 lead relative to index (months)")
    ax_a.set_ylabel("Correlation")
    ax_a.legend(loc="lower right", frameon=False, fontsize=11.5, handlelength=2.8)
    panel_label(ax_a, "a")

    heatmap_order = [
        ("IPO", early_label),
        ("IPO", late_label),
        ("PDO", early_label),
        ("PDO", late_label),
    ]
    heatmap = np.vstack([panel_b[key] for key in heatmap_order])
    image = ax_b.imshow(
        heatmap,
        cmap="RdBu_r",
        vmin=-0.3,
        vmax=0.3,
        interpolation="nearest",
        aspect="auto",
    )
    ax_b.set_xticks(np.arange(12), labels=leads)
    ax_b.set_yticks(
        np.arange(4),
        labels=[f"{index_name}\n{period}" for index_name, period in heatmap_order],
    )
    ax_b.set_xlabel("Lead month")
    ax_b.tick_params(axis="y", pad=8)
    colorbar = fig.colorbar(image, ax=ax_b, fraction=0.046, pad=0.025)
    colorbar.set_ticks(np.arange(-0.3, 0.31, 0.1))
    colorbar.set_label("r", rotation=0, labelpad=12)
    panel_label(ax_b, "b")

    category_order = heatmap_order
    x = np.arange(len(category_order))
    width = 0.34
    skill_values = np.array([panel_c_skill[key] for key in category_order])
    enso_values = np.array([panel_c_enso[key] for key in category_order])
    ax_c.bar(
        x - width / 2,
        skill_values,
        width,
        color="#6b8e23",
        label="Skill contrast",
    )
    ax_c.bar(
        x + width / 2,
        enso_values,
        width,
        color="#777777",
        label="ENSO-coupling contrast",
    )
    ax_c.axhline(0, color="0.45", lw=1.4)
    ax_c.set_xticks(
        x,
        labels=[f"{index_name}\n{period}" for index_name, period in category_order],
    )
    ax_c.set_ylim(-0.4, 0.55)
    ax_c.set_yticks(np.arange(-0.3, 0.51, 0.1))
    ax_c.set_ylabel("MAM - JJA difference")
    ax_c.legend(loc="upper right", frameon=False, fontsize=11.5)
    panel_label(ax_c, "c")

    period_colors = {early_label: "#4c78a8", late_label: "#e45756"}
    for period_label in periods:
        ax_d.plot(
            lags,
            panel_d[period_label],
            color=period_colors[period_label],
            marker="o",
            ms=5.5,
            lw=2.8,
            label=period_label,
        )
    ax_d.axhline(0, color="0.55", lw=1.4)
    ax_d.axvline(0, color="0.55", lw=1.4, ls=":")
    ax_d.set_xlim(-12, 12)
    ax_d.set_ylim(-0.55, 0.15)
    ax_d.set_xticks([-12, -6, 0, 6, 12])
    ax_d.set_yticks(np.arange(-0.5, 0.11, 0.1))
    ax_d.set_xlabel("NPI lead relative to PDO (months)")
    ax_d.set_ylabel("PDO-NPI correlation")
    ax_d.legend(loc="lower left", frameon=False, fontsize=11.5)
    panel_label(ax_d, "d")

    fig.subplots_adjust(
        left=0.085,
        right=0.95,
        bottom=0.075,
        top=0.98,
        wspace=0.31,
        hspace=0.36,
    )
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Draw the four physical diagnostics from the archived panel values."
    )
    parser.add_argument(
        "diagnostics",
        type=Path,
        help="External figure values, with panel,diagnostic,index,period,lead_or_lag,value columns.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figure5.png"),
        help="Output image path (PNG, PDF, or another Matplotlib format).",
    )
    parser.add_argument(
        "--dpi", type=int, default=600, help="Raster output resolution."
    )
    args = parser.parse_args()
    plot(pd.read_csv(args.diagnostics), args.output, args.dpi)
