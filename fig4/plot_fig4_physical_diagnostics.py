from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FIG_DIR = Path(__file__).resolve().parent


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
        zorder=10,
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    lead = pd.read_csv(FIG_DIR / "lead_lag_correlations.csv")
    amp = pd.read_csv(FIG_DIR / "error_amplitude_correlations.csv")
    spring = pd.read_csv(FIG_DIR / "spring_summer_summary.csv")
    npi = pd.read_csv(FIG_DIR / "pdo_npi_lead_lag_correlations.csv")

    fig = plt.figure(figsize=(7.2, 6.5))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.08,
        right=0.97,
        bottom=0.08,
        top=0.96,
        wspace=0.32,
        hspace=0.42,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    period_style = {"1985-2004": "-", "2005-2024": "--"}
    index_color = {"IPO": "#2C6EAD", "PDO": "#B35A1F"}

    for index_name in ["IPO", "PDO"]:
        for period in ["1985-2004", "2005-2024"]:
            sub = lead[(lead["index"] == index_name) & (lead["period"] == period)].sort_values("nino_lead_months")
            ax_a.plot(
                sub["nino_lead_months"],
                sub["r"],
                color=index_color[index_name],
                ls=period_style[period],
                lw=1.5,
                label=f"{index_name} {period}",
            )
    ax_a.axhline(0, color="0.55", lw=0.8)
    ax_a.axvline(0, color="0.55", lw=0.8, ls=":")
    ax_a.set_xlim(-12, 12)
    ax_a.set_ylim(-0.35, 1.0)
    ax_a.set_xticks(np.arange(-12, 13, 6))
    ax_a.set_xlabel("Ni\u00f1o3.4 lead relative to index (months)")
    ax_a.set_ylabel("Correlation")
    ax_a.legend(frameon=False, ncol=1, loc="lower right", handlelength=2.4, fontsize=7)
    panel_label(ax_a, "a")

    heat = []
    heat_labels = []
    target_amp = amp[amp["nino_timing"] == "target"].copy()
    for index_name in ["IPO", "PDO"]:
        for period in ["1985-2004", "2005-2024"]:
            sub = target_amp[(target_amp["index"] == index_name) & (target_amp["period"] == period)].sort_values(
                "lead_month"
            )
            heat.append(sub["pearson_abs_error_vs_abs_nino34"].to_numpy())
            heat_labels.append(f"{index_name}\n{period}")
    im = ax_b.imshow(np.vstack(heat), aspect="auto", cmap="RdBu_r", vmin=-0.30, vmax=0.30)
    ax_b.set_xticks(np.arange(12), labels=np.arange(1, 13))
    ax_b.set_yticks(np.arange(len(heat_labels)), labels=heat_labels)
    ax_b.set_xlabel("Lead month")
    cb = fig.colorbar(im, ax=ax_b, shrink=0.86, pad=0.02)
    cb.set_label("r", rotation=0, labelpad=7)
    panel_label(ax_b, "b")

    plot_spring = spring[spring["lead_group"] == "lead7-12"].copy()
    plot_spring["label"] = plot_spring["index"] + "\n" + plot_spring["period"]
    x = np.arange(len(plot_spring))
    width = 0.34
    ax_c.bar(
        x - width / 2,
        plot_spring["skill_loss_MAM_minus_JJA"],
        width=width,
        color="#6B8E23",
        label="Skill contrast",
    )
    ax_c.bar(
        x + width / 2,
        plot_spring["teleconnection_weakening_MAM_minus_JJA"],
        width=width,
        color="#6D6D6D",
        label="ENSO-coupling contrast",
    )
    ax_c.axhline(0, color="0.45", lw=0.8)
    ax_c.set_xticks(x, plot_spring["label"])
    ax_c.set_ylabel("MAM - JJA difference")
    ax_c.legend(frameon=False, fontsize=7, loc="upper right")
    panel_label(ax_c, "c")

    for period in ["1985-2004", "2005-2024"]:
        sub = npi[npi["period"] == period].sort_values("npi_lead_months")
        ax_d.plot(
            sub["npi_lead_months"],
            sub["pdo_npi_r"],
            lw=1.6,
            marker="o",
            ms=3,
            color="#4C78A8" if period == "1985-2004" else "#E45756",
            label=period,
        )
    ax_d.axhline(0, color="0.55", lw=0.8)
    ax_d.axvline(0, color="0.55", lw=0.8, ls=":")
    ax_d.set_xlim(-12, 12)
    ax_d.set_ylim(-0.55, 0.15)
    ax_d.set_xticks(np.arange(-12, 13, 6))
    ax_d.set_xlabel("NPI lead relative to PDO (months)")
    ax_d.set_ylabel("PDO-NPI correlation")
    ax_d.legend(frameon=False, fontsize=7, loc="lower left")
    panel_label(ax_d, "d")

    for ax in [ax_a, ax_b, ax_c, ax_d]:
        ax.tick_params(labelsize=8)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    fig.savefig(FIG_DIR / "GRL_physical_diagnostics_main_figure.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    main()
