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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("real_datasets_results"))
    parser.add_argument("--out-dir", type=Path, default=Path("tables_and_figures/real_datasets"))
    parser.add_argument("--split", choices=["N_per_pat", "N", "2x2"], default="N_per_pat")
    parser.add_argument("--n-cutoff", type=int, default=700)
    parser.add_argument("--pat-cutoff", type=int, default=5)
    parser.add_argument("--k-highlight", type=float, default=5.0)
    parser.add_argument("--out-name", default="")
    return parser.parse_args()


def summarize_group(df, plot_grid):
    rows = []
    for kv in plot_grid:
        if np.isinf(kv):
            part = df[np.isinf(df["k"])]
        else:
            part = df[np.isclose(df["k"], kv)]
        rows.append({
            "k": kv,
            "n": part["Dataset"].nunique(),
            "auc_med": part["dAUC"].median(),
            "auc_q25": part["dAUC"].quantile(0.25),
            "auc_q75": part["dAUC"].quantile(0.75),
            "auc_mean": part["dAUC"].mean(),
            "brier_med": part["dBrier"].median(),
            "brier_q25": part["dBrier"].quantile(0.25),
            "brier_q75": part["dBrier"].quantile(0.75),
            "brier_mean": part["dBrier"].mean(),
            "cov_med": part["Coverage"].median() * 100.0,
            "cov_q25": part["Coverage"].quantile(0.25) * 100.0,
            "cov_q75": part["Coverage"].quantile(0.75) * 100.0,
        })
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    kg = pd.read_csv(args.input / "hybrid_k_grid.csv")
    mf = pd.read_csv(args.input / "dataset_manifest.csv")
    kg["k"] = pd.to_numeric(kg["k"])

    base = kg[np.isinf(kg["k"])][["Dataset", "Fold", "AUC", "Brier"]].rename(
        columns={"AUC": "AUC_base", "Brier": "Brier_base"}
    )
    merged = kg.merge(base, on=["Dataset", "Fold"], how="inner")
    merged["dAUC"] = merged["AUC"] - merged["AUC_base"]
    merged["dBrier"] = merged["Brier"] - merged["Brier_base"]

    ds_k = merged.groupby(["Dataset", "k"], as_index=False).agg(
        dAUC=("dAUC", "mean"),
        dBrier=("dBrier", "mean"),
        Coverage=("Coverage", "mean"),
    )
    ds_k = ds_k.merge(mf[["Dataset", "N", "n_patterns"]], on="Dataset", how="left")
    ds_k["N_per_pat"] = ds_k["N"] / ds_k["n_patterns"]

    all_grid = sorted(ds_k["k"].unique())
    plot_grid = [kv for kv in all_grid if not (np.isclose(kv, 4.0) or np.isclose(kv, 30.0))]
    x = np.arange(len(plot_grid))
    x_labels = ["∞" if np.isinf(kv) else f"{kv:g}" for kv in plot_grid]
    hi_idx = next((i for i, kv in enumerate(plot_grid) if np.isclose(kv, args.k_highlight)), None)

    if args.split == "N_per_pat":
        med_np = float((mf["N"] / mf["n_patterns"]).median())
        subgroups = [
            ("All datasets", "", pd.Series(True, index=ds_k.index)),
            ("Sparse patterns", f"N/M < {med_np:.0f}", ds_k["N_per_pat"] < med_np),
            ("Well-supported patterns", f"N/M \\geq {med_np:.0f}", ds_k["N_per_pat"] >= med_np),
        ]
        default_name = "hybrid_k_sensitivity_real_by_N_per_pat"
    elif args.split == "N":
        nc = args.n_cutoff
        subgroups = [
            ("All datasets", "", pd.Series(True, index=ds_k.index)),
            ("Small sample size", f"N < {nc}", ds_k["N"] < nc),
            ("Large sample size", f"N \\geq {nc}", ds_k["N"] >= nc),
        ]
        default_name = "hybrid_k_sensitivity_real_by_N"
    else:
        nc = args.n_cutoff
        pc = args.pat_cutoff
        subgroups = [
            (f"Small $N < {nc}$\nFew patterns", f"\\leq {pc}", (ds_k["N"] < nc) & (ds_k["n_patterns"] <= pc)),
            (f"Small $N < {nc}$\nMany patterns", f"> {pc}", (ds_k["N"] < nc) & (ds_k["n_patterns"] > pc)),
            (f"Large $N \\geq {nc}$\nFew patterns", f"\\leq {pc}", (ds_k["N"] >= nc) & (ds_k["n_patterns"] <= pc)),
            (f"Large $N \\geq {nc}$\nMany patterns", f"> {pc}", (ds_k["N"] >= nc) & (ds_k["n_patterns"] > pc)),
        ]
        default_name = "hybrid_k_sensitivity_real_subgroups"

    out_stem = args.out_name if args.out_name else default_name
    summaries = []
    for title, cond, mask in subgroups:
        sub = ds_k[mask]
        n_ds = sub["Dataset"].nunique()
        full_title = f"{title}\n(${cond},\\ n={n_ds}$)" if cond else f"{title} ($n={n_ds}$)"
        s = summarize_group(sub, plot_grid)
        s["Subgroup"] = full_title.replace("\n", " ")
        summaries.append((full_title, n_ds, s))

    pd.concat([s for _, _, s in summaries], ignore_index=True).to_csv(
        args.out_dir / f"{out_stem}.csv", index=False
    )

    plt.rcdefaults()
    plt.rcParams.update({
        "font.size": 8.2,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    n_cols = len(summaries)
    if n_cols == 3:
        fig = plt.figure(figsize=(7.2, 3.6))
        gs = fig.add_gridspec(
            3, 4,
            width_ratios=[1.0, 1.0, 0.24, 1.0],
            height_ratios=[1.0, 1.0, 0.65],
            left=0.105, right=0.985, top=0.865, bottom=0.175,
            wspace=0.14, hspace=0.16,
        )
        col_map = [0, 1, 3]
    else:
        fig = plt.figure(figsize=(7.6, 4.75))
        gs = fig.add_gridspec(
            3, 5,
            width_ratios=[1.0, 1.0, 0.28, 1.0, 1.0],
            height_ratios=[1.05, 1.05, 0.72],
            left=0.095, right=0.985, top=0.90, bottom=0.145,
            wspace=0.12, hspace=0.18,
        )
        col_map = [0, 1, 3, 4]

    axes = np.empty((3, n_cols), dtype=object)
    for r in range(3):
        for c_idx, g_col in enumerate(col_map):
            axes[r, c_idx] = fig.add_subplot(gs[r, g_col])

    c_auc = "#08306b"
    c_brier = "#bc4b26"
    c_cov = "#4d4d4d"

    for col, (title, n_ds, s) in enumerate(summaries):
        ax_auc = axes[0, col]
        ax_br = axes[1, col]
        ax_cov = axes[2, col]

        ax_auc.axhline(0.0, color="0.45", linestyle="--", linewidth=0.85, zorder=1)
        ax_auc.fill_between(x, s["auc_q25"], s["auc_q75"], color=c_auc, alpha=0.16, linewidth=0, zorder=2)
        ax_auc.plot(x, s["auc_med"], color=c_auc, marker="o", markersize=3.2, linewidth=1.4, zorder=4)
        ax_auc.plot(x, s["auc_mean"], color=c_auc, linestyle=":", linewidth=1.05, alpha=0.85, zorder=3)
        ax_auc.set_title(title, pad=5)

        ax_br.axhline(0.0, color="0.45", linestyle="--", linewidth=0.85, zorder=1)
        ax_br.fill_between(x, s["brier_q25"], s["brier_q75"], color=c_brier, alpha=0.16, linewidth=0, zorder=2)
        ax_br.plot(x, s["brier_med"], color=c_brier, marker="o", markersize=3.2, linewidth=1.4, zorder=4)
        ax_br.plot(x, s["brier_mean"], color=c_brier, linestyle=":", linewidth=1.05, alpha=0.85, zorder=3)

        ax_cov.fill_between(x, s["cov_q25"], s["cov_q75"], color=c_cov, alpha=0.16, linewidth=0, zorder=2)
        ax_cov.plot(x, s["cov_med"], color=c_cov, marker="s", markersize=2.8, linewidth=1.25, zorder=4)
        ax_cov.set_ylim(-5, 108)
        ax_cov.set_yticks([0, 50, 100])

        for r_idx, ax in enumerate([ax_auc, ax_br, ax_cov]):
            if hi_idx is not None:
                ax.axvline(hi_idx, color="0.35", linestyle="-.", linewidth=0.85, zorder=1)
            ax.grid(axis="y", alpha=0.22)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(length=2.5, pad=2)
            ax.set_xticks(x)
            if r_idx == 2:
                ax.set_xticklabels(x_labels)
            else:
                ax.tick_params(labelbottom=False)

        if hi_idx is not None:
            cov_hi = s.iloc[hi_idx]["cov_med"]
            ax_cov.annotate(
                f"{cov_hi:.0f}%",
                xy=(hi_idx, cov_hi),
                xytext=(hi_idx + 0.3, max(12, cov_hi - 23) if cov_hi > 75 else min(88, cov_hi + 11)),
                fontsize=7.0,
                color="0.2",
            )

    if n_cols == 3:
        for col in (0, 1):
            axes[0, col].set_ylim(-0.075, 0.015)
            axes[1, col].set_ylim(-0.010, 0.068)
        axes[0, 2].set_ylim(-0.012, 0.025)
        axes[1, 2].set_ylim(-0.012, 0.008)
        axes[0, 1].tick_params(labelleft=False)
        axes[1, 1].tick_params(labelleft=False)
        axes[2, 1].tick_params(labelleft=False)
    else:
        for col in (0, 1):
            axes[0, col].set_ylim(-0.085, 0.015)
            axes[1, col].set_ylim(-0.010, 0.085)
        for col in (2, 3):
            axes[0, col].set_ylim(-0.025, 0.032)
            axes[1, col].set_ylim(-0.014, 0.014)
        for col in (1, 3):
            axes[0, col].tick_params(labelleft=False)
            axes[1, col].tick_params(labelleft=False)
            axes[2, col].tick_params(labelleft=False)

    axes[0, 0].set_ylabel(r"$\Delta$ ROC-AUC" + "\n(higher better)", fontsize=7.6)
    axes[1, 0].set_ylabel(r"$\Delta$ Brier score" + "\n(lower better)", fontsize=7.6)
    axes[2, 0].set_ylabel("Specialist\ncoverage (%)", fontsize=7.6)

    handles = [
        plt.Line2D([0], [0], color="0.2", marker="o", markersize=3.2, linewidth=1.4, label="Median (shaded IQR)"),
        plt.Line2D([0], [0], color="0.2", linestyle=":", linewidth=1.15, label="Mean"),
        plt.Line2D([0], [0], color="0.45", linestyle="--", linewidth=0.9, label="Mean.IMP baseline (0)"),
        plt.Line2D([0], [0], color="0.35", linestyle="-.", linewidth=0.9, label=f"Default $k = {args.k_highlight:g}$"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.54, 0.004),
        fontsize=7.4,
        handlelength=1.8,
        columnspacing=1.2,
    )
    fig.supxlabel("Minimum training observations per coefficient, $k$", x=0.54, y=0.072, fontsize=8.3)

    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"{out_stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {args.out_dir / out_stem}.pdf and .png")


if __name__ == "__main__":
    main()
