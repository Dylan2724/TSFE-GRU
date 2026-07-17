import matplotlib.pyplot as plt
import pandas as pd


lead_steps = [str(i) for i in range(1, 13)]
models = ["TSFE-GRU (PDO)", "ANN", "GRU", "ARIMA", "RNN", "LSTM", "Multi-ANN"]

data_R = {
    "Lead-step": lead_steps,
    "ARIMA": [0.869, 0.742, 0.653, 0.596, 0.554, 0.517] + [None] * 6,
    "RNN": [0.678, 0.745, 0.648, 0.585, 0.536, 0.489] + [None] * 6,
    "LSTM": [0.859, 0.739, 0.649, 0.574, 0.509, 0.454] + [None] * 6,
    "GRU": [0.870, 0.751, 0.657, 0.589, 0.541, 0.506] + [None] * 6,
    "TSFE-GRU (PDO)": [0.9436882, 0.9610921, 0.9514503, 0.83861196, 0.727441, 0.6057678,
                       0.45347142, 0.29914317, 0.16811448, 0.06554092, 0.01787229, -0.03303588],
    "ANN": [0.855, 0.706, 0.620, 0.568, 0.434, 0.434] + [None] * 6,
    "Multi-ANN": [0.855, 0.736, 0.639, 0.573, 0.522, 0.503] + [None] * 6,
}

data_RMSE = {
    "Lead-step": lead_steps,
    "ARIMA": [0.545, 0.742, 0.840, 0.891, 0.925, 0.952] + [None] * 6,
    "RNN": [0.553, 0.769, 0.887, 0.951, 0.994, 1.028] + [None] * 6,
    "LSTM": [0.559, 0.761, 0.874, 0.951, 1.004, 1.047] + [None] * 6,
    "GRU": [0.554, 0.747, 0.858, 0.929, 0.976, 1.008] + [None] * 6,
    "TSFE-GRU (PDO)": [0.3794154, 0.36853528, 0.4386228, 0.6883232, 0.85551983, 0.99186045,
                       1.0985303, 1.1676748, 1.2090485, 1.2302505, 1.2380252, 1.2506266],
    "ANN": [0.574, 0.785, 0.868, 0.915, 1.011, 1.003] + [None] * 6,
    "Multi-ANN": [0.613, 0.770, 0.859, 0.914, 0.948, 0.965] + [None] * 6,
}

ipo_r = [0.95290685, 0.95975035, 0.9650577, 0.9362811, 0.89175373, 0.83164924,
         0.7606962, 0.6823582, 0.60218316, 0.5188302, 0.43336383, 0.35436884]
ipo_rmse = [0.1267092, 0.11653995, 0.12424707, 0.24952044, 0.3725024, 0.48998946,
            0.59348434, 0.6896908, 0.7791191, 0.8626385, 0.9416367, 1.0141088]
pdo_persistence_r = [0.888902, 0.778542, 0.696666, 0.645802, 0.603248, 0.570859,
                     0.552403, 0.529178, 0.507691, 0.488983, 0.465651, 0.452518]
ipo_persistence_r = [0.963382, 0.902566, 0.825294, 0.739562, 0.647192, 0.552132,
                     0.463657, 0.380286, 0.303994, 0.243227, 0.196604, 0.161806]

df_R = pd.DataFrame(data_R)
df_RMSE = pd.DataFrame(data_RMSE)

plt.rcParams.update({"font.size": 15})
marker_styles = {"TSFE-GRU (PDO)": "*-", "other": "o-"}
colors = {
    "TSFE-GRU (PDO)": "red",
    "ANN": "blue",
    "GRU": "green",
    "ARIMA": "purple",
    "RNN": "orange",
    "LSTM": "pink",
    "Multi-ANN": "cyan",
}

fig, axes = plt.subplots(3, 1, figsize=(10, 9.5))

for model in models:
    style = marker_styles["TSFE-GRU (PDO)"] if model == "TSFE-GRU (PDO)" else marker_styles["other"]
    axes[0].plot(
        df_R["Lead-step"],
        df_R[model],
        style,
        color=colors[model],
        label=model,
        fillstyle="none",
        markeredgewidth=1.5,
        linewidth=2 if model == "TSFE-GRU (PDO)" else 1,
    )
axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=1.2, zorder=0)
axes[0].text(10.8, 0.53, "R=0.5", color="gray", fontsize=14, ha="right", va="bottom")
axes[0].set_xlabel("Lead month", fontsize=16)
axes[0].set_ylabel("R", fontsize=16)
axes[0].set_xticks(lead_steps)
axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axes[0].legend(loc="lower left", fontsize=9.5, ncol=2)
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)
axes[0].text(0.85, 0.95, "(a)", transform=axes[0].transAxes, fontsize=20, fontweight="bold", va="top")
axes[0].grid(False)

axes[1].plot(lead_steps, df_R["TSFE-GRU (PDO)"], "*-", color="red", label="TSFE-GRU (PDO)", linewidth=2)
axes[1].plot(lead_steps, ipo_r, "s--", color="darkgreen", label="TSFE-GRU (IPO)", linewidth=2)
axes[1].plot(lead_steps, pdo_persistence_r, "^-.", color="dimgray", label="Persistence (PDO)", linewidth=1.6)
axes[1].plot(lead_steps, ipo_persistence_r, "v:", color="black", label="Persistence (IPO)", linewidth=1.6)
axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1.2, zorder=0)
axes[1].text(10.8, 0.53, "R=0.5", color="gray", fontsize=14, ha="right", va="bottom")
axes[1].set_xlabel("Lead month", fontsize=16)
axes[1].set_ylabel("R", fontsize=16)
axes[1].set_xticks(lead_steps)
axes[1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axes[1].legend(loc="lower left", fontsize=10, ncol=2)
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)
axes[1].text(0.85, 0.95, "(b)", transform=axes[1].transAxes, fontsize=20, fontweight="bold", va="top")
axes[1].grid(False)

for model in models:
    style = marker_styles["TSFE-GRU (PDO)"] if model == "TSFE-GRU (PDO)" else marker_styles["other"]
    axes[2].plot(
        df_RMSE["Lead-step"],
        df_RMSE[model],
        style,
        color=colors[model],
        label=model,
        fillstyle="none",
        markeredgewidth=1.5,
        linewidth=2 if model == "TSFE-GRU (PDO)" else 1,
    )
axes[2].plot(lead_steps, ipo_rmse, "s--", color="darkgreen", label="TSFE-GRU (IPO)", linewidth=2)
axes[2].set_xlabel("Lead month", fontsize=16)
axes[2].set_ylabel("RMSE", fontsize=16)
axes[2].set_xticks(lead_steps)
axes[2].set_yticks([0, 0.3, 0.6, 0.9, 1.2, 1.5])
axes[2].spines["top"].set_visible(False)
axes[2].spines["right"].set_visible(False)
axes[2].text(0.05, 0.95, "(c)", transform=axes[2].transAxes, fontsize=20, fontweight="bold", va="top")
axes[2].grid(False)

plt.tight_layout()
plt.savefig("compare_RMSE_PDO_IPO.jpg", dpi=600)
