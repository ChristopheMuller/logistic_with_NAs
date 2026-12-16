import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "logistic-rank-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_part(df_agg, datasets, metrics, methods, method_colors, method_markers, out_pdf, out_png):
    num_rows = len(datasets)
    num_cols = len(metrics)
    fig_height = 2.4 * num_rows
    fig_width = 3.5 * num_cols + 2.4

    fig = plt.figure(figsize=(fig_width, fig_height))
    gs = gridspec.GridSpec(num_rows, num_cols + 1, width_ratios=[1] * num_cols + [0.42])

    for r_idx, d_name in enumerate(datasets):
        row_label_ax = fig.add_subplot(gs[r_idx, 0])
        row_label_ax.text(
            -0.28, 0.5, d_name, transform=row_label_ax.transAxes,
            fontsize=11.5, fontweight="bold", va="center", ha="right", rotation=0,
        )
        row_label_ax.axis("off")

        for c_idx, m_name in enumerate(metrics):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            sub = df_agg[(df_agg["Dataset_lower"] == d_name) & (df_agg["Metric"] == m_name)].copy()
            if sub.empty:
                ax.axis("off")
                continue

            for m_idx, method in enumerate(methods):
                m_row = sub[sub["Method"] == method]
                if m_row.empty:
                    continue
                mean_val = m_row["mean"].iloc[0]
                se_val = m_row["se"].iloc[0]
                ax.errorbar(
                    x=m_idx, y=mean_val, yerr=se_val,
                    fmt="none", ecolor=method_colors[method], capsize=2.8, alpha=0.75, linewidth=1.1,
                )
                ax.plot(
                    m_idx, mean_val,
                    marker=method_markers[method],
                    color=method_colors[method],
                    markersize=6.2 if method == "PbP.Hybrid" else 5.6,
                    linestyle="None",
                    zorder=4 if method == "PbP.Hybrid" else 3,
                )

            if r_idx == 0:
                ax.set_title(m_name, fontsize=13, pad=10)

            ax.set_xlim(-0.7, len(methods) - 0.3)
            ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
            ax.grid(True, axis="y", linestyle="--", alpha=0.3)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_visible(False)

            ub = (sub["mean"] + sub["se"]).max()
            lb = (sub["mean"] - sub["se"]).min()
            yr = ub - lb
            if yr <= 1e-9:
                yr = 0.1
            ax.set_ylim(lb - yr * 0.2, ub + yr * 0.2)

    legend_ax = fig.add_subplot(gs[:, num_cols])
    legend_ax.axis("off")
    handles = [
        plt.Line2D([0], [0], marker=method_markers[m], color=method_colors[m],
                   linestyle="None", markersize=7.8)
        for m in methods
    ]
    legend_ax.legend(handles, methods, loc="center left", title="Methods",
                     title_fontsize=11.5, frameon=False, fontsize=10.5)

    plt.subplots_adjust(wspace=0.32, hspace=0.32)
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300, facecolor="white")
    fig.savefig(out_png, bbox_inches="tight", dpi=140, facecolor="white")
    plt.close(fig)


def main():
    in_path = Path("real_datasets_results/metrics_all_methods.csv")
    out_dir = Path("tables_and_figures/real_datasets")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)
    df["Dataset_lower"] = df["Dataset"].str.lower()
    long_df = df.melt(
        id_vars=["Dataset_lower", "Method", "Fold"],
        value_vars=["AUC", "Brier", "Misclass", "Calibration"],
        var_name="Metric",
        value_name="Value",
    )
    long_df["Metric"] = long_df["Metric"].replace({"Misclass": "Misclassification"})

    df_agg = long_df.groupby(["Dataset_lower", "Metric", "Method"], as_index=False)["Value"].agg(["mean", "std", "count"])
    df_agg["se"] = df_agg["std"] / np.sqrt(df_agg["count"])

    datasets_all = sorted(df_agg["Dataset_lower"].unique().tolist())
    assert len(datasets_all) == 35
    methods = sorted(df_agg["Method"].unique().tolist())
    assert len(methods) == 15
    metrics = ["AUC", "Brier", "Misclassification", "Calibration"]

    palette = sns.color_palette("husl", len(methods))
    method_colors = dict(zip(methods, palette))
    method_colors["PbP.Hybrid"] = "#08306b"
    markers = ["o", "s", "D", "^", "v", "<", ">", "p", "*", "h", "X", "P", "d", "8", "H"]
    method_markers = dict(zip(methods, markers[:len(methods)]))
    method_markers["PbP.Hybrid"] = "^"

    chunks = [
        datasets_all[0:9],
        datasets_all[9:18],
        datasets_all[18:27],
        datasets_all[27:35],
    ]

    plt.rcdefaults()
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

    for idx, part_ds in enumerate(chunks, start=1):
        out_pdf = out_dir / f"real_data_{idx}.pdf"
        out_png = out_dir / f"real_data_{idx}.png"
        plot_part(df_agg, part_ds, metrics, methods, method_colors, method_markers, out_pdf, out_png)
        print(f"Part {idx} ({len(part_ds)} datasets): {part_ds[0]} to {part_ds[-1]} -> {out_pdf}")


if __name__ == "__main__":
    main()
