import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "logistic-rank-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCENARIOS = [
    ("Total", "Total\n(all 5 scenarios)", None),
    ("SimMCAR", "GPMM-MCAR", "SimMCAR"),
    ("SimMAR", "GPMM-MAR", "SimMAR"),
    ("SimMNAR", "GPMM-MNAR", "SimMNAR"),
    ("SimNL", "NL-MCAR", "SimNL"),
    ("SimNLMNAR", "NL-MNAR", "SimNLMNAR"),
]

NTRAINS = [100, 500, 1000, 5000, 10000, 50000]
NTRAIN_LABELS = {
    100: "$n = 100$",
    500: "$n = 500$",
    1000: "$n = 1{,}000$",
    5000: "$n = 5{,}000$",
    10000: "$n = 10{,}000$",
    50000: "$n = 50{,}000$",
}
NTRAIN_COLORS = {
    100: "#d95f02",
    500: "#e6ab02",
    1000: "#66a61e",
    5000: "#1b9e77",
    10000: "#386cb0",
    50000: "#08306b",
}

PLOT_GRID = [0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0, 50.0, np.inf]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("tables_and_figures/synthetic_hybrid/synthetic_hybrid_k_grid.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("tables_and_figures/synthetic_hybrid"),
    )
    parser.add_argument("--k-highlight", type=float, default=5.0)
    parser.add_argument("--mode", choices=["both", "pooled", "by_n"], default="both")
    return parser.parse_args()


def match_k(series, kv):
    if np.isinf(kv):
        return np.isinf(series)
    return np.isclose(series, kv)


def summarize_pooled(df, plot_grid):
    rep_df = df.groupby(["exp", "rep", "k"], as_index=False).agg(
        auc=("dAUC", "mean"),
        brier=("dBrier", "mean"),
        mae=("dMAE_bayes", "mean"),
        cov=("Coverage", "mean"),
    )
    rows = []
    for kv in plot_grid:
        part = rep_df[match_k(rep_df["k"], kv)]
        n_units = len(part)
        rows.append({
            "k": kv,
            "n_units": n_units,
            "auc_mean": part["auc"].mean(),
            "auc_sd": part["auc"].std(ddof=1),
            "auc_se": part["auc"].std(ddof=1) / np.sqrt(max(1, n_units)),
            "auc_med": part["auc"].median(),
            "auc_q25": part["auc"].quantile(0.25),
            "auc_q75": part["auc"].quantile(0.75),
            "brier_mean": part["brier"].mean(),
            "brier_sd": part["brier"].std(ddof=1),
            "brier_se": part["brier"].std(ddof=1) / np.sqrt(max(1, n_units)),
            "brier_med": part["brier"].median(),
            "brier_q25": part["brier"].quantile(0.25),
            "brier_q75": part["brier"].quantile(0.75),
            "mae_mean": part["mae"].mean(),
            "mae_sd": part["mae"].std(ddof=1),
            "mae_se": part["mae"].std(ddof=1) / np.sqrt(max(1, n_units)),
            "mae_med": part["mae"].median(),
            "mae_q25": part["mae"].quantile(0.25),
            "mae_q75": part["mae"].quantile(0.75),
            "cov_mean": part["cov"].mean() * 100.0,
            "cov_sd": part["cov"].std(ddof=1) * 100.0,
            "cov_q25": part["cov"].quantile(0.25) * 100.0,
            "cov_q75": part["cov"].quantile(0.75) * 100.0,
        })
    return pd.DataFrame(rows)


def summarize_by_n(df, plot_grid):
    rows = []
    for nt in NTRAINS:
        sub_n = df[df["n_train"] == nt]
        for kv in plot_grid:
            part = sub_n[match_k(sub_n["k"], kv)]
            n_units = len(part)
            rows.append({
                "n_train": nt,
                "k": kv,
                "auc_mean": part["dAUC"].mean(),
                "auc_se": part["dAUC"].std(ddof=1) / np.sqrt(max(1, n_units)),
                "brier_mean": part["dBrier"].mean(),
                "brier_se": part["dBrier"].std(ddof=1) / np.sqrt(max(1, n_units)),
                "mae_mean": part["dMAE_bayes"].mean(),
                "mae_se": part["dMAE_bayes"].std(ddof=1) / np.sqrt(max(1, n_units)),
                "cov_mean": part["Coverage"].mean() * 100.0,
            })
    return pd.DataFrame(rows)


def setup_rc():
    plt.rcdefaults()
    plt.rcParams.update({
        "font.size": 8.0,
        "axes.titlesize": 8.4,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_pooled_figure(df, args, out_stem):
    x = np.arange(len(PLOT_GRID))
    x_labels = ["∞" if np.isinf(kv) else f"{kv:g}" for kv in PLOT_GRID]
    hi_idx = next((i for i, kv in enumerate(PLOT_GRID) if np.isclose(kv, args.k_highlight)), None)

    summary_rows = []
    summaries = []
    for key, label, exp_filter in SCENARIOS:
        sub = df if exp_filter is None else df[df["exp"] == exp_filter]
        s_all = summarize_pooled(sub, PLOT_GRID)
        s_small = summarize_pooled(sub[sub["n_train"] <= 1000], PLOT_GRID)
        s_export = s_all.copy()
        s_export.insert(0, "Scenario", key)
        summary_rows.append(s_export)
        summaries.append((key, label, s_all, s_small))

    pd.concat(summary_rows, ignore_index=True).to_csv(args.out_dir / f"{out_stem}.csv", index=False)

    setup_rc()
    fig = plt.figure(figsize=(8.8, 7.6))
    gs = fig.add_gridspec(
        7, 4,
        height_ratios=[1.08, 0.10, 1.0, 1.0, 1.0, 1.0, 1.0],
        width_ratios=[1.0, 1.0, 1.0, 1.0],
        left=0.115, right=0.988, top=0.928, bottom=0.112,
        wspace=0.27, hspace=0.20,
    )
    row_map = [0, 2, 3, 4, 5, 6]

    metric_cols = [
        ("auc", "#08306b", True, r"$\Delta$ ROC-AUC" + "\n(higher better)"),
        ("brier", "#bc4b26", False, r"$\Delta$ Brier score" + "\n(lower better)"),
        ("mae", "#1b7837", False, r"$\Delta$ MAE vs. Bayes" + "\n(lower better)"),
    ]
    c_cov = "#4d4d4d"

    axes = np.empty((6, 4), dtype=object)
    for r_i, g_r in enumerate(row_map):
        for c_i in range(4):
            axes[r_i, c_i] = fig.add_subplot(gs[g_r, c_i])

    for r_i, (key, label, s_all, s_small) in enumerate(summaries):
        for c_i, (m_prefix, color, higher_better, _) in enumerate(metric_cols):
            ax = axes[r_i, c_i]
            m_mean = s_all[f"{m_prefix}_mean"]
            m_sd = s_all[f"{m_prefix}_sd"]
            m_sm = s_small[f"{m_prefix}_mean"]
            b_lo = m_mean - m_sd
            b_hi = m_mean + m_sd

            ax.axhline(0.0, color="0.45", linestyle="--", linewidth=0.8, zorder=1)
            ax.fill_between(x, b_lo, b_hi, color=color, alpha=0.14, linewidth=0, zorder=2)
            ax.plot(x, m_sm, color=color, linestyle=":", linewidth=1.0, alpha=0.72, zorder=3)
            ax.plot(x, m_mean, color=color, marker="o", markersize=2.7, linewidth=1.35, zorder=4)

            best_idx = int(m_mean.idxmax() if higher_better else m_mean.idxmin())
            ax.scatter(
                [x[best_idx]], [m_mean.loc[best_idx]],
                color=color, edgecolor="white", linewidth=0.6, s=46, marker="*", zorder=6,
            )

            y_all = np.concatenate([m_mean.to_numpy(), m_sm.to_numpy(), b_lo.to_numpy(), b_hi.to_numpy(), [0.0]])
            lo, hi = float(np.min(y_all)), float(np.max(y_all))
            pad = max(0.004, 0.12 * (hi - lo))
            ax.set_ylim(lo - pad, hi + pad)

        ax_cov = axes[r_i, 3]
        cov_lo = np.clip(s_all["cov_mean"] - s_all["cov_sd"], 0.0, 100.0)
        cov_hi = np.clip(s_all["cov_mean"] + s_all["cov_sd"], 0.0, 100.0)
        ax_cov.fill_between(x, cov_lo, cov_hi, color=c_cov, alpha=0.14, linewidth=0, zorder=2)
        ax_cov.plot(x, s_small["cov_mean"], color=c_cov, linestyle=":", linewidth=1.0, alpha=0.72, zorder=3)
        ax_cov.plot(x, s_all["cov_mean"], color=c_cov, marker="s", markersize=2.4, linewidth=1.25, zorder=4)
        ax_cov.set_ylim(-5, 112)
        ax_cov.set_yticks([0, 50, 100])

        if hi_idx is not None:
            c_hi = s_all.loc[hi_idx, "cov_mean"]
            c_hi_sm = s_small.loc[hi_idx, "cov_mean"]
            if c_hi <= 88.0:
                ax_cov.annotate(
                    f"{c_hi:.0f}%",
                    xy=(hi_idx, c_hi),
                    xytext=(hi_idx + 0.22, min(100.0, c_hi + 9.5)),
                    fontsize=6.5,
                    color="0.22",
                    ha="left",
                )
            else:
                ax_cov.annotate(
                    f"{c_hi:.0f}%",
                    xy=(hi_idx, c_hi),
                    xytext=(hi_idx - 0.24, max(12.0, c_hi_sm - 24.0)),
                    fontsize=6.5,
                    color="0.22",
                    ha="right",
                )

        for c_i in range(4):
            ax = axes[r_i, c_i]
            if hi_idx is not None:
                ax.axvline(hi_idx, color="0.35", linestyle="-.", linewidth=0.8, zorder=1)
            ax.grid(axis="y", alpha=0.22)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(length=2.3, pad=1.8)
            ax.set_xticks(x)
            if r_i == 5:
                ax.set_xticklabels(x_labels)
            else:
                ax.tick_params(labelbottom=False)

        axes[r_i, 0].set_ylabel(label, fontsize=7.8, fontweight="bold" if key == "Total" else "normal", labelpad=5)

    for c_i, (_, _, _, title) in enumerate(metric_cols):
        axes[0, c_i].set_title(title, pad=6)
    axes[0, 3].set_title("Specialist\ncoverage (%)", pad=6)

    handles = [
        plt.Line2D([0], [0], color="0.2", marker="o", markersize=3.0, linewidth=1.35, label="Mean across all $n$ (shaded $\\pm$1 SD)"),
        plt.Line2D([0], [0], color="0.2", linestyle=":", linewidth=1.05, alpha=0.75, label="Mean on $n \\leq 1{,}000$"),
        plt.Line2D([0], [0], color="0.2", marker="*", linestyle="None", markersize=7.0, label="Optimum $k^\\star$ (all $n$)"),
        plt.Line2D([0], [0], color="0.45", linestyle="--", linewidth=0.85, label="Mean.IMP baseline (0)"),
        plt.Line2D([0], [0], color="0.35", linestyle="-.", linewidth=0.85, label=f"Default $k = {args.k_highlight:g}$"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.55, 0.005),
        fontsize=7.3,
        handlelength=1.8,
        columnspacing=1.2,
    )
    fig.supxlabel("Minimum training observations per coefficient, $k$", x=0.55, y=0.066, fontsize=8.3)

    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"{out_stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {args.out_dir / out_stem}.pdf and .png")


def plot_by_n_figure(df, args, out_stem):
    x = np.arange(len(PLOT_GRID))
    x_labels = ["∞" if np.isinf(kv) else f"{kv:g}" for kv in PLOT_GRID]
    hi_idx = next((i for i, kv in enumerate(PLOT_GRID) if np.isclose(kv, args.k_highlight)), None)

    summary_rows = []
    summaries = []
    for key, label, exp_filter in SCENARIOS:
        sub = df if exp_filter is None else df[df["exp"] == exp_filter]
        s_n = summarize_by_n(sub, PLOT_GRID)
        s_all = summarize_pooled(sub, PLOT_GRID)
        s_export = s_n.copy()
        s_export.insert(0, "Scenario", key)
        summary_rows.append(s_export)
        summaries.append((key, label, s_n, s_all))

    pd.concat(summary_rows, ignore_index=True).to_csv(args.out_dir / f"{out_stem}.csv", index=False)

    setup_rc()
    fig = plt.figure(figsize=(8.8, 7.7))
    gs = fig.add_gridspec(
        7, 4,
        height_ratios=[1.08, 0.10, 1.0, 1.0, 1.0, 1.0, 1.0],
        width_ratios=[1.0, 1.0, 1.0, 1.0],
        left=0.115, right=0.988, top=0.928, bottom=0.118,
        wspace=0.27, hspace=0.20,
    )
    row_map = [0, 2, 3, 4, 5, 6]

    metric_specs = [
        ("auc_mean", r"$\Delta$ ROC-AUC" + "\n(higher better)"),
        ("brier_mean", r"$\Delta$ Brier score" + "\n(lower better)"),
        ("mae_mean", r"$\Delta$ MAE vs. Bayes" + "\n(lower better)"),
    ]

    axes = np.empty((6, 4), dtype=object)
    for r_i, g_r in enumerate(row_map):
        for c_i in range(4):
            axes[r_i, c_i] = fig.add_subplot(gs[g_r, c_i])

    for r_i, (key, label, s_n, s_all) in enumerate(summaries):
        for c_i, (col_name, _) in enumerate(metric_specs):
            ax = axes[r_i, c_i]
            ax.axhline(0.0, color="0.45", linestyle="--", linewidth=0.8, zorder=1)
            for nt in NTRAINS:
                part = s_n[s_n["n_train"] == nt]
                ax.plot(x, part[col_name], color=NTRAIN_COLORS[nt], linewidth=1.05, alpha=0.85, zorder=3)
            ax.plot(x, s_all[col_name], color="black", linestyle="-", marker="o", markersize=2.2, linewidth=1.4, zorder=5)
            ax.margins(y=0.09)

        ax_cov = axes[r_i, 3]
        for nt in NTRAINS:
            part = s_n[s_n["n_train"] == nt]
            ax_cov.plot(x, part["cov_mean"], color=NTRAIN_COLORS[nt], linewidth=1.05, alpha=0.85, zorder=3)
        ax_cov.plot(x, s_all["cov_mean"], color="black", linestyle="-", marker="s", markersize=2.0, linewidth=1.35, zorder=5)
        ax_cov.set_ylim(-5, 108)
        ax_cov.set_yticks([0, 50, 100])

        for c_i in range(4):
            ax = axes[r_i, c_i]
            if hi_idx is not None:
                ax.axvline(hi_idx, color="0.35", linestyle="-.", linewidth=0.8, zorder=1)
            ax.grid(axis="y", alpha=0.22)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(length=2.3, pad=1.8)
            ax.set_xticks(x)
            if r_i == 5:
                ax.set_xticklabels(x_labels)
            else:
                ax.tick_params(labelbottom=False)

        axes[r_i, 0].set_ylabel(label, fontsize=7.8, fontweight="bold" if key == "Total" else "normal", labelpad=5)

    for c_i, (_, title) in enumerate(metric_specs):
        axes[0, c_i].set_title(title, pad=6)
    axes[0, 3].set_title("Specialist\ncoverage (%)", pad=6)

    handles = [
        plt.Line2D([0], [0], color=NTRAIN_COLORS[nt], linewidth=1.25, label=NTRAIN_LABELS[nt])
        for nt in NTRAINS
    ] + [
        plt.Line2D([0], [0], color="black", marker="o", markersize=2.6, linewidth=1.45, label="Mean across all $n$"),
        plt.Line2D([0], [0], color="0.35", linestyle="-.", linewidth=0.85, label=f"Default $k = {args.k_highlight:g}$"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.55, 0.002),
        fontsize=7.0,
        handlelength=1.6,
        columnspacing=1.1,
    )
    fig.supxlabel("Minimum training observations per coefficient, $k$", x=0.55, y=0.068, fontsize=8.3)

    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"{out_stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {args.out_dir / out_stem}.pdf and .png")


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    df["k"] = pd.to_numeric(df["k"])
    if args.mode in ("both", "pooled"):
        plot_pooled_figure(df, args, "hybrid_k_sensitivity_synthetic_by_scenario")
    if args.mode in ("both", "by_n"):
        plot_by_n_figure(df, args, "hybrid_k_sensitivity_synthetic_by_n")


if __name__ == "__main__":
    main()
