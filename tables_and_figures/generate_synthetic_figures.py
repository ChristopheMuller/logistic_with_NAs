import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "logistic-synthetic-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec

from setups_design import metrics_config, methods_config
from utils import calculate_ymin_for_R_proportion

NTRAINS = [100, 500, 1000, 5000, 10000, 50000]
SCORES_SEL = ["misclassification", "mae_bayes", "calibration", "mse_error"]
FILTER_BAYES = [True, True, True, False]

COMMON_GROUPS = {
    "Constant Imputation": [
        "Mean.IMP", "Mean.IMP.M", "05.IMP", "05.IMP.M"
    ],
    "MICE 1 Imputation": [
        "MICE.1.IMP", "MICE.1.Y.IMP", "MICE.1.M.IMP", "MICE.1.Y.M.IMP",
        "MICE.1.IMP.M", "MICE.1.Y.IMP.M", "MICE.1.M.IMP.M", "MICE.1.Y.M.IMP.M",
    ],
    "MICE 10 Imputations": [
        "MICE.10.IMP", "MICE.10.Y.IMP", "MICE.10.M.IMP", "MICE.10.Y.M.IMP",
        "MICE.10.IMP.M", "MICE.10.Y.IMP.M", "MICE.10.M.IMP.M", "MICE.10.Y.M.IMP.M",
    ],
    "MICE 100 Imputations": [
        "MICE.100.IMP", "MICE.100.Y.IMP", "MICE.100.M.IMP", "MICE.100.Y.M.IMP",
        "MICE.100.IMP.M", "MICE.100.Y.IMP.M", "MICE.100.M.IMP.M", "MICE.100.Y.M.IMP.M",
    ],
    "MICE.RF 10 Imputations": [
        "MICE.RF.10.IMP", "MICE.RF.10.Y.IMP", "MICE.RF.10.M.IMP", "MICE.RF.10.Y.M.IMP",
        "MICE.RF.10.IMP.M", "MICE.RF.10.Y.IMP.M", "MICE.RF.10.M.IMP.M", "MICE.RF.10.Y.M.IMP.M",
    ],
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hybrid-method", default="PbP.Hybrid.k5")
    parser.add_argument("--out-suffix", default="")
    return parser.parse_args()


def get_method_cfg(method):
    if method in methods_config:
        return methods_config[method]
    if method.startswith("PbP.Hybrid"):
        return methods_config["PbP.Hybrid"]
    return None


def build_selected_lists(hybrid_method):
    selected_mcar = [
        "CC",
        "PbP.Fixed",
        hybrid_method,
        "Mean.IMP.M",
        "SAEM.NoReg",
        "MICE.100.IMP",
        "MICE.100.Y.IMP",
        "MICE.RF.10.IMP",
        "MICE.RF.10.Y.IMP",
    ]
    selected_mnar = [
        "CC",
        "PbP.Fixed",
        hybrid_method,
        "Mean.IMP.M",
        "SAEM.NoReg",
        "MICE.100.Y.IMP.M",
        "MICE.100.Y.M.IMP.M",
        "MICE.RF.10.Y.IMP.M",
        "MICE.RF.10.Y.M.IMP.M",
    ]
    selected_nlmnar = list(selected_mnar)
    per_pat_mcar = [
        "Mean.IMP.M", "PbP.Fixed", hybrid_method, "SAEM.NoReg",
        "MICE.100.IMP", "MICE.100.Y.IMP", "MICE.RF.10.IMP", "MICE.RF.10.Y.IMP",
    ]
    per_pat_mnar = [
        "Mean.IMP.M", "PbP.Fixed", hybrid_method, "SAEM.NoReg",
        "MICE.100.Y.IMP.M", "MICE.100.Y.M.IMP.M", "MICE.RF.10.Y.IMP.M", "MICE.RF.10.Y.M.IMP.M",
    ]
    return selected_mcar, selected_mnar, selected_nlmnar, per_pat_mcar, per_pat_mnar


def load_score_matrix(exp, required_method=None):
    df = pd.read_csv(ROOT / "data" / exp / "score_matrix.csv", low_memory=False)
    df["bayes_adj_norm"] = df["bayes_adj"].astype(str).str.strip().str.lower() == "true"
    df["n_train"] = pd.to_numeric(df["n_train"], errors="coerce").round().astype("Int64")
    if required_method is not None and required_method not in set(df["method"].dropna()):
        raise ValueError(f"Method '{required_method}' not found in data/{exp}/score_matrix.csv")
    return df


def plot_selected_single(exp, methods_sel, ylimsmax, legend_ax_idx, hybrid_method, out_suffix=""):
    score_matrix = load_score_matrix(exp, required_method=hybrid_method)
    score_matrix = score_matrix[score_matrix["filter"] == "all"].copy()
    ylimsmin = calculate_ymin_for_R_proportion(0.03, ylimsmax)
    ylims = [(ylimsmin[i], ylimsmax[i]) for i in range(len(ylimsmax))]

    fig, axes = plt.subplots(1, len(SCORES_SEL), figsize=(4 * len(SCORES_SEL), 4))
    for i, score in enumerate(SCORES_SEL):
        sub = score_matrix[
            (score_matrix["metric"] == score)
            & (score_matrix["method"].isin(methods_sel))
            & (score_matrix["n_train"].isin(NTRAINS))
            & (score_matrix["bayes_adj_norm"] == FILTER_BAYES[i])
        ].copy()
        sub["score"] = sub["score"].replace("[nan nan nan nan nan]", np.nan).astype(float)
        grp = sub.groupby(["method", "n_train"]).agg({"score": ["mean", "std", "count"]}).reset_index()
        grp.columns = ["method", "n_train", "mean", "sd", "count"]
        grp["se"] = grp["sd"] / np.sqrt(grp["count"])

        for method in methods_sel:
            cfg = get_method_cfg(method)
            m_df = grp[grp["method"] == method].sort_values("n_train")
            axes[i].plot(
                m_df["n_train"], m_df["mean"], label=cfg["label"],
                color=cfg["color"], linestyle=cfg["linestyle"],
                marker=cfg["marker"], markersize=5,
            )
            if not m_df.empty:
                axes[i].fill_between(
                    m_df["n_train"], m_df["mean"] - m_df["se"], m_df["mean"] + m_df["se"],
                    alpha=0.2, color=cfg["color"], linestyle=cfg["linestyle"],
                )

        axes[i].set_xscale("log")
        axes[i].set_xlabel("Number of training samples")
        axes[i].set_ylabel(metrics_config[score]["label"])
        axes[i].set_title(metrics_config[score]["label"])
        axes[i].set_ylim(ylims[i])
        axes[i].axhline(0, color="black", linestyle="--", linewidth=0.5)
        if i == legend_ax_idx:
            axes[i].legend(fontsize=8)

    plt.tight_layout()
    out_dir = ROOT / "tables_and_figures" / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{exp}_4_metrics_Selected_Procedures{out_suffix}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Saved {pdf_path}")


def plot_all_grid(exp, selected_methods, ylimsmax, hybrid_method, out_suffix=""):
    score_matrix = load_score_matrix(exp, required_method=hybrid_method)
    score_matrix = score_matrix[score_matrix["filter"] == "all"].copy()
    method_groups = dict(COMMON_GROUPS)
    method_groups["Selected Methods"] = selected_methods
    group_order = list(method_groups.keys())

    ylimsmin = calculate_ymin_for_R_proportion(0.03, ylimsmax)
    ylims = [(ylimsmin[i], ylimsmax[i]) for i in range(len(ylimsmax))]

    num_rows = len(group_order)
    num_cols = len(SCORES_SEL) + 1
    fig = plt.figure(figsize=(5 * len(SCORES_SEL) + 1.5, 4.75 * num_rows))
    gs = gridspec.GridSpec(num_rows, num_cols, figure=fig, width_ratios=[1] * len(SCORES_SEL) + [0.3])

    for r_idx, group_name in enumerate(group_order):
        methods_in_group = method_groups[group_name]
        row_title_ax = fig.add_subplot(gs[r_idx, 0])
        row_title_ax.text(-0.15, 0.5, group_name, transform=row_title_ax.transAxes,
                          fontsize=12, va="center", ha="right", rotation=90)
        row_title_ax.text(-0.25, 0.5, "(" + chr(ord("a") + r_idx) + ")",
                          transform=row_title_ax.transAxes, fontsize=14, va="center", ha="right")
        row_title_ax.set_axis_off()

        for c_idx, score in enumerate(SCORES_SEL):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            sub = score_matrix[
                (score_matrix["metric"] == score)
                & (score_matrix["method"].isin(methods_in_group))
                & (score_matrix["n_train"].isin(NTRAINS))
                & (score_matrix["bayes_adj_norm"] == FILTER_BAYES[c_idx])
            ].copy()
            sub["score"] = sub["score"].replace("[nan nan nan nan nan]", np.nan).astype(float)
            grp = sub.groupby(["method", "n_train"]).agg({"score": ["mean", "std", "count"]}).reset_index()
            grp.columns = ["method", "n_train", "mean", "sd", "count"]
            grp["se"] = grp["sd"] / np.sqrt(grp["count"])

            for method in methods_in_group:
                cfg = get_method_cfg(method)
                if cfg is None:
                    continue
                m_df = grp[grp["method"] == method].sort_values("n_train")
                if m_df.empty:
                    continue
                line_mean = np.clip(m_df["mean"].to_numpy(), 0, 1000)
                line_lb = np.clip(line_mean - m_df["se"].to_numpy(), 0, 1000)
                line_ub = np.clip(line_mean + m_df["se"].to_numpy(), 0, 1000)
                ax.plot(
                    m_df["n_train"], line_mean, label=cfg["label"],
                    color=cfg["color"], linestyle=cfg["linestyle"],
                    marker=cfg["marker"], markersize=5,
                )
                ax.fill_between(m_df["n_train"], line_lb, line_ub, alpha=0.2, color=cfg["color"])

            ax.set_xscale("log")
            ax.set_ylim(ylims[c_idx])
            if r_idx == 0:
                ax.set_title(metrics_config[score]["label"], fontsize=12)
            if r_idx == num_rows - 1:
                ax.set_xlabel("Number of training samples", fontsize=10)
            else:
                ax.set_xticklabels([])
            ax.set_ylabel("", fontsize=10)
            ax.tick_params(axis="y", which="both", labelleft=True, labelsize=7)
            ax.axhline(0, color="black", linestyle="--", linewidth=0.5)

        legend_ax = fig.add_subplot(gs[r_idx, num_cols - 1])
        handles, labels = [], []
        for method in methods_in_group:
            cfg = get_method_cfg(method)
            if cfg is not None:
                handles.append(plt.Line2D([0], [0], color=cfg["color"], linestyle=cfg["linestyle"],
                                          marker=cfg["marker"], markersize=5))
                labels.append(cfg["label"])
        sorted_labels, sorted_handles = zip(*sorted(zip(labels, handles), key=lambda t: t[0]))
        legend_ax.legend(sorted_handles, sorted_labels, loc="center left",
                         bbox_to_anchor=(-0.1, 0.5), frameon=False, fontsize=10)
        legend_ax.set_axis_off()

    plt.subplots_adjust(left=0.08, top=0.9, right=0.85, bottom=0.05, wspace=0.21, hspace=0.1)
    out_dir = ROOT / "tables_and_figures" / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{exp}_4_metrics_grid_with_legends_grid{out_suffix}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Saved {pdf_path}")


def compute_per_pattern_mae_from_preds(exp, methods_sel, patterns):
    set_up_df = pd.read_csv(ROOT / "data" / exp / "set_up.csv")
    rows = []
    for setup in set_up_df["set_up"]:
        with np.load(ROOT / "data" / exp / "test_data" / f"{setup}.npz") as test:
            mask = np.asarray(test["M"], dtype=int)
        with np.load(ROOT / "data" / exp / "bayes_data" / f"{setup}.npz") as bayes:
            bayes_probs = np.asarray(bayes["y_probs_bayes"], dtype=float).ravel()
        pat_indices = {}
        for pat in patterns:
            pat_arr = np.asarray(pat, dtype=int)
            idx = np.where(np.all(mask == pat_arr, axis=1))[0]
            if len(idx) == 0:
                raise ValueError(f"Pattern {pat} not found in {exp}/{setup}")
            pat_indices[str(pat)] = idx
        for method in methods_sel:
            for nt in NTRAINS:
                pred_path = ROOT / "data" / exp / "pred_data" / f"{setup}_{method}_{nt}.npz"
                if not pred_path.exists():
                    continue
                with np.load(pred_path) as pred:
                    pred_probs = np.asarray(pred["y_probs_pred"], dtype=float).ravel()
                if len(pred_probs) != len(bayes_probs):
                    continue
                for pat_str, idx in pat_indices.items():
                    val = float(np.mean(np.abs(bayes_probs[idx] - pred_probs[idx])))
                    if np.isfinite(val):
                        rows.append({"filter": pat_str, "method": method, "n_train": nt, "score": val})
    return pd.DataFrame(rows)


def plot_per_pattern(exp, methods_sel, patterns, titles, ylim, legend_ax_idx, hybrid_method, verify_against_csv=False, out_suffix=""):
    df = compute_per_pattern_mae_from_preds(exp, methods_sel, patterns)
    if hybrid_method not in set(df["method"].dropna()):
        raise ValueError(f"Predictions for '{hybrid_method}' not found in data/{exp}/pred_data/")
    if verify_against_csv:
        sm = load_score_matrix(exp, required_method=hybrid_method)
        sm = sm[
            (sm["metric"] == "mae_bayes")
            & (sm["method"].isin(methods_sel))
            & (sm["filter"].isin([str(p) for p in patterns]))
            & (~sm["bayes_adj_norm"])
        ].copy()
        sm["score"] = sm["score"].astype(float)
        g_csv = sm.groupby(["filter", "method", "n_train"]).score.mean()
        g_pred = df.groupby(["filter", "method", "n_train"]).score.mean()
        common = g_csv.index.intersection(g_pred.index)
        max_diff = float(np.max(np.abs(g_csv.loc[common] - g_pred.loc[common])))
        print(f"  Verification ({exp} per-pattern preds vs score_matrix.csv): max_diff = {max_diff:.3e} over {len(common)} cells")
        assert max_diff < 1e-7

    grp = df.groupby(["filter", "method", "n_train"]).agg({"score": ["mean", "std", "count"]}).reset_index()
    grp.columns = ["filter", "method", "n_train", "mean", "sd", "count"]
    grp["se"] = grp["sd"] / np.sqrt(grp["count"])

    fig, axes = plt.subplots(1, len(patterns), figsize=(4 * len(patterns), 5))
    for i, pat in enumerate(patterns):
        pat_str = str(pat)
        sub = grp[grp["filter"] == pat_str]
        for method in methods_sel:
            cfg = get_method_cfg(method)
            m_df = sub[sub["method"] == method].sort_values("n_train")
            if m_df.empty:
                continue
            axes[i].plot(
                m_df["n_train"], m_df["mean"], label=cfg["label"],
                color=cfg["color"], linestyle=cfg["linestyle"],
                marker=cfg["marker"], markersize=5,
            )
            axes[i].fill_between(
                m_df["n_train"], m_df["mean"] - m_df["se"], m_df["mean"] + m_df["se"],
                alpha=0.2, color=cfg["color"], linestyle=cfg["linestyle"],
            )
        axes[i].set_xscale("log")
        axes[i].set_xlabel("Number of training samples")
        axes[i].set_ylabel(metrics_config["mae_bayes"]["label"])
        axes[i].set_title(titles[i])
        if i == legend_ax_idx:
            axes[i].legend(fontsize=8)
        axes[i].set_ylim(ylim)
        axes[i].axhline(0, color="black", linestyle="--", linewidth=0.5)

    plt.tight_layout()
    out_dir = ROOT / "tables_and_figures" / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{exp}_perPattern_mae_bayes{out_suffix}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Saved {pdf_path}")


def main():
    args = parse_args()
    hybrid_method = args.hybrid_method
    out_suffix = args.out_suffix
    selected_mcar, selected_mnar, selected_nlmnar, methods_per_pat_mcar, methods_per_pat_mnar = build_selected_lists(hybrid_method)

    plot_selected_single("SimMCAR", selected_mcar, [0.07, 0.23, 0.0175, 0.5], 0, hybrid_method, out_suffix)
    plot_selected_single("SimMNAR", selected_mnar, [0.10, 0.20, 0.007, 0.65], 2, hybrid_method, out_suffix)
    plot_selected_single("SimNL", selected_mcar, [0.10, 0.20, 0.022, 0.80], 2, hybrid_method, out_suffix)

    plot_all_grid("SimMCAR", selected_mcar, [0.07, 0.25, 0.0175, 0.5], hybrid_method, out_suffix)
    plot_all_grid("SimMAR", selected_mcar, [0.030, 0.11, 0.008, 0.35], hybrid_method, out_suffix)
    plot_all_grid("SimMNAR", selected_mnar, [0.10, 0.20, 0.009, 0.6], hybrid_method, out_suffix)
    plot_all_grid("SimNL", selected_mcar, [0.10, 0.20, 0.030, 0.85], hybrid_method, out_suffix)
    plot_all_grid("SimNLMNAR", selected_nlmnar, [0.12, 0.22, 0.017, 0.9], hybrid_method, out_suffix)

    mar_pats = [[0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]]
    plot_per_pattern("SimMAR", methods_per_pat_mcar, mar_pats, [f"M = {p}" for p in mar_pats], (-0.01, 0.22), 0, hybrid_method, out_suffix=out_suffix)

    mnar_pats = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]]
    plot_per_pattern("SimMNAR", methods_per_pat_mnar, mnar_pats, [f"M = {p}" for p in mnar_pats], (-0.01, 0.22), 1, hybrid_method, out_suffix=out_suffix)

    nl_titles = [
        "Gaussian missing (X1)", "Gaussian missing (X2)", "Exponential missing (X3)",
        "Cubic missing (X4)", "Non-monotonic missing (X5)",
    ]
    plot_per_pattern("SimNL", methods_per_pat_mcar, mnar_pats, nl_titles, (-0.01, 0.35), 1, hybrid_method, verify_against_csv=True, out_suffix=out_suffix)


if __name__ == "__main__":
    main()
