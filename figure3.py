"""Figure 3. Manuscript seasonal skill contours from four archived correlation tables.


"""

from calendar import month_abbr
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from matplotlib.colors import BoundaryNorm, ListedColormap


def load_and_interp(file_old, file_new):
    data_old = pd.read_csv(file_old, index_col="Month")
    data_new = pd.read_csv(file_new, index_col="Month")
    for df in (data_old, data_new):
        df.columns = df.columns.str.replace(r"\D+", "", regex=True).astype(int)
        if len(df) != 12 or df.columns.tolist() != list(range(1, 13)):
            raise ValueError("Each table must have twelve months and leads 1 to 12.")
    if data_old.index.tolist() != list(month_abbr)[1:] or not data_old.index.equals(
        data_new.index
    ):
        raise ValueError("Both tables must list January through December in order.")
    leads = data_old.columns.values
    months = pd.to_datetime(data_old.index, format="%b").month.values
    X, Y = np.meshgrid(leads, months)
    xi = np.linspace(leads.min(), leads.max(), 200)
    yi = np.linspace(months.min(), months.max(), 200)
    X2, Y2 = np.meshgrid(xi, yi)
    Z_old = griddata(
        (X.flatten(), Y.flatten()), data_old.values.flatten(), (X2, Y2), method="cubic"
    )
    Z_new = griddata(
        (X.flatten(), Y.flatten()), data_new.values.flatten(), (X2, Y2), method="cubic"
    )
    Z_old = np.clip(Z_old, None, 1.0)
    Z_new = np.clip(Z_new, None, 1.0)
    Z_diff = Z_new - Z_old
    return data_old, data_new, X2, Y2, Z_old, Z_new, Z_diff


def plot(directory, output, dpi):
    plt.rcParams.update({"font.size": 18})

    def fields(index):
        paths = [
            directory / f"{index}_monthly_correlations_{period}.csv"
            for period in ("1981_2000", "2001_2020")
        ]
        return load_and_interp(*paths)

    data3_old, _, X23, Y23, Z3_old, Z3_new, Z3_diff = fields("IPO")
    data4_old, _, X24, Y24, Z4_old, Z4_new, Z4_diff = fields("PDO")
    Z_g = Z4_old - Z3_old  # (d) − (a)
    Z_h = Z4_new - Z3_new  # (e) − (b)
    Z_i = Z4_diff - Z3_diff  # (f) − (c)

    levels_corr = np.arange(0.50, 1.00 + 1e-6, 0.05)
    boundaries = levels_corr
    colors = [
        "#0063ff",
        "#0085d5",
        "#009797",
        "#00b85f",
        "#00C730",
        "#63FF00",
        "#97FF00",
        "#C7FF30",
        "#FFFF00",
        "#FFC700",
    ]
    cmap_corr = ListedColormap(colors)
    cmap_corr.set_under("white")
    cmap_corr.set_over(colors[-1])
    norm_corr = BoundaryNorm(boundaries, ncolors=len(colors), clip=False)

    levels_diff = np.array(
        [-0.5, -0.4, -0.3, -0.2, -0.1, -0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    )
    hex_colors = [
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

    cmap_diff = ListedColormap(hex_colors)
    norm_diff = BoundaryNorm(levels_diff, ncolors=len(hex_colors), clip=False)

    fig, axes = plt.subplots(3, 3, figsize=(18, 21), sharex=False, sharey=True)
    axes_flat = axes.flatten()

    labels = [
        "(a) IPO (1981–2000)",
        "(b) IPO (2001–2020)",
        "(c) Diff (b)-(a)",
        "(d) PDO (1981–2000)",
        "(e) PDO (2001–2020)",
        "(f) Diff (e)-(d)",
        "(g) Diff (d)-(a)",
        "(h) Diff (e)-(b)",
        "(i) Diff (f)-(c)",
    ]
    datasets = [
        (X23, Y23, Z3_old),
        (X23, Y23, Z3_new),
        (X23, Y23, Z3_diff),
        (X24, Y24, Z4_old),
        (X24, Y24, Z4_new),
        (X24, Y24, Z4_diff),
        (X23, Y23, Z_g),
        (X23, Y23, Z_h),
        (X23, Y23, Z_i),
    ]

    cf_corr = None
    cf_diff = None

    for ax, (X, Y, Z), label in zip(axes_flat, datasets, labels):
        if label[1] in "cfghi":
            cf = ax.contourf(X, Y, Z, levels=levels_diff, cmap=cmap_diff, extend="both")
            ct = ax.contour(X, Y, Z, levels=levels_diff, colors="k", linewidths=1)
            ax.clabel(ct, fmt="%.2f", fontsize=10)
            cf_diff = cf
        else:
            cf = ax.contourf(
                X, Y, Z, levels=boundaries, cmap=cmap_corr, norm=norm_corr, extend="min"
            )
            ct = ax.contour(X, Y, Z, levels=boundaries, colors="k", linewidths=1)
            ax.clabel(ct, fmt="%.2f", fontsize=10)
            cs = ax.contour(
                X,
                Y,
                Z,
                levels=[0.3, 0.4, 0.5, 0.6],
                colors="gray",
                linestyles="--",
                linewidths=1,
            )
            ax.clabel(cs, fmt="%.1f", fontsize=10)
            cf_corr = cf

        ax.set_ylim(Y.max(), Y.min())
        ax.set_xticks([2, 4, 6, 8, 10, 12])
        ax.set_yticks(np.arange(1, 13))
        if "IPO" in label:
            ax.set_yticklabels(data3_old.index.tolist())
        else:
            ax.set_yticklabels(data4_old.index.tolist())
        ax.set_xlabel("Lead Time (months)")
        ax.set_ylabel("Initial Month")
        ax.text(0.02, 1.05, label, transform=ax.transAxes, fontweight="bold", va="top")

    fig.subplots_adjust(
        left=0.07, right=0.88, top=0.93, bottom=0.05, hspace=0.38, wspace=0.25
    )

    delta = 0.03
    for ax in axes[0, :]:
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0 + delta, pos.width, pos.height])

    cax1 = fig.add_axes([0.07, 0.65, 0.70, 0.02])
    fig.colorbar(
        cf_corr, cax=cax1, orientation="horizontal", boundaries=boundaries, extend="min"
    )

    cax2 = fig.add_axes([0.91, 0.07, 0.0185, 0.80])
    fig.colorbar(cf_diff, cax=cax2, orientation="vertical", ticks=levels_diff)

    fig.savefig(output, dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Draw the manuscript month-by-lead contour panels."
    )
    parser.add_argument(
        "directory",
        type=Path,
        help="Directory containing the four IPO/PDO monthly correlation tables, named INDEX_monthly_correlations_YYYY_YYYY.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figure3.png"),
        help="Output image path (PNG, PDF, or another Matplotlib format).",
    )
    parser.add_argument(
        "--dpi", type=int, default=600, help="Raster output resolution."
    )
    args = parser.parse_args()
    plot(args.directory, args.output, args.dpi)
