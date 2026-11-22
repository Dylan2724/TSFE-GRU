"""Figure 2. PDO and TPI hindcast correlations, persistence, AR(12), and RMSE."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LEADS = np.arange(1, 13)


def read_comparison_curves(path):
    """Read the published six-lead curves, in tidy CSV or original Python-literal format."""
    if path.suffix.lower() == ".py":
        # Parse only the published list literals. Never execute the source file.
        import ast

        curves = {}
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in tree.body:
            if not isinstance(node, ast.Assign) or not isinstance(
                node.targets[0], ast.Name
            ):
                continue
            name = node.targets[0].id
            if name not in ("data_R", "data_RMSE"):
                continue
            curves[name[5:]] = {
                key.value: ast.literal_eval(value.left)
                for key, value in zip(node.value.keys, node.value.values)
                if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add)
            }
        return curves
    table = pd.read_csv(path).set_index(["metric", "model", "lead"])
    curves = {}
    for (metric, model), group in table.groupby(level=["metric", "model"]):
        values = group.droplevel(["metric", "model"]).sort_index()
        np.testing.assert_array_equal(values.index, np.arange(1, 7))
        curves.setdefault(metric, {})[model] = values["value"].to_numpy()
    return curves


def plot(data, literature, output, dpi):
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 10}
    )
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 8.3), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.974, bottom=0.065, hspace=0.28)
    colors = {"PDO": "#a22f2c", "TPI": "#106c72"}
    styles = {
        "TSFE_GRU": ("TSFE–GRU", "-", "*"),
        "AR12": ("AR(12)", "--", "D"),
        "persistence": ("Persistence", ":", "^"),
    }
    literature_colors = {
        "ARIMA": "#73578c",
        "RNN": "#ca865b",
        "LSTM": "#aa7785",
        "GRU": "#638048",
        "ANN": "#718eac",
        "Multi-ANN": "#62a5aa",
    }

    def method(ax, idx, model, metric):
        label, dash, marker = styles[model]
        subset = data.loc[data["index"] == idx].sort_values("lead")
        np.testing.assert_array_equal(subset.lead, LEADS)
        values = subset[metric + "_" + model]
        ax.plot(
            subset.lead,
            values,
            ls=dash,
            marker=marker,
            color=colors[idx],
            lw=1.7,
            ms=6 if model == "TSFE_GRU" else 3.7,
            label=f"{label} ({idx})",
            zorder=3,
        )

    for a, metric in ((axes[0], "R"), (axes[2], "RMSE")):
        method(a, "PDO", "TSFE_GRU", metric)
        if metric == "RMSE":
            method(a, "PDO", "AR12", metric)
            method(a, "TPI", "TSFE_GRU", metric)
            method(a, "TPI", "AR12", metric)
        for model, color in literature_colors.items():
            a.plot(
                LEADS[:6],
                literature[metric][model],
                color=color,
                marker="o",
                mfc="white",
                ms=3.5,
                lw=1.1,
                label=model,
                zorder=2,
            )
    for idx in ("PDO", "TPI"):
        for model in styles:
            method(axes[1], idx, model, "R")
    for i, ax in enumerate(axes):
        ax.set_xlim(0.8, 12.25)
        ax.set_xticks(LEADS)
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_ylabel("R" if i < 2 else "RMSE")
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(
            0.995,
            0.98,
            f"({chr(97+i)})",
            ha="right",
            va="top",
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=13,
        )
        if i < 2:
            ax.axhline(0.5, color=".63", lw=0.9, ls="--", zorder=1)
            ax.set_ylim(-0.17, 1.045)
            ax.legend(
                loc="lower left",
                ncol=2 if i == 1 else 3,
                frameon=False,
                fontsize=8.2,
                columnspacing=1.25,
                handlelength=2.3,
            )
        else:
            ax.set_ylim(0, 1.45)
            ax.legend(
                loc="lower right",
                ncol=3,
                frameon=False,
                fontsize=8.2,
                columnspacing=1.1,
                handlelength=2.3,
            )
    axes[-1].set_xlabel("Lead month")
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Draw the three-panel skill and RMSE comparison."
    )
    parser.add_argument(
        "skills",
        type=Path,
        help="External score table with index, lead, R_TSFE_GRU, R_AR12, R_persistence, RMSE_TSFE_GRU and RMSE_AR12.",
    )
    parser.add_argument(
        "literature",
        type=Path,
        help="External literature comparisons: original plotting .py or CSV with metric,model,lead,value.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figure2.png"),
        help="Output image path (PNG, PDF, or another Matplotlib format).",
    )
    parser.add_argument(
        "--dpi", type=int, default=350, help="Raster output resolution."
    )
    args = parser.parse_args()
    plot(
        pd.read_csv(args.skills),
        read_comparison_curves(args.literature),
        args.output,
        args.dpi,
    )
