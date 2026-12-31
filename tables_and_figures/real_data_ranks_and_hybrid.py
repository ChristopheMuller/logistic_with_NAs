import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "logistic-rank-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
import numpy as np
import pandas as pd


NAVY = "#08306b"
ORANGE = "#bc4b26"
TEAL = "#1b7837"
SLATE = "#4b7491"


def beeswarm_offsets(ax, ranks, row, obstacles, half_height, size=10.0):
    points = ax.transData.transform(np.column_stack([ranks, np.full(len(ranks), row)]))
    radius = np.sqrt(size) * ax.figure.dpi / 144.0
    gap = 0.35 * ax.figure.dpi / 72.0
    baseline = ax.transData.transform((1.0, row))[1]
    rank_width = abs(ax.transData.transform((2.0, row))[0] - ax.transData.transform((1.0, row))[0])
    pitch = 2.0 * radius + gap
    columns = max(1, int(0.24 * rank_width / pitch))
    placed = []
    for ox, osize in obstacles:
        mx, my = ax.transData.transform((ox, row))
        placed.append((mx, my, (np.sqrt(osize) + 1.2) * ax.figure.dpi / 144.0))
    for i in np.argsort(ranks, kind="stable"):
        centre_x = points[i, 0]
        choices = []
        for col in range(-columns, columns + 1):
            x = centre_x + col * pitch
            candidates = [baseline]
            neighbours = []
            for px, py, pr in placed:
                dist = radius + pr + gap
                if abs(x - px) < dist:
                    dy = np.sqrt(max(0.0, dist**2 - (x - px)**2))
                    candidates.extend([py - dy, py + dy])
                    neighbours.append((px, py, dist))
            for y in candidates:
                if all((x - px)**2 + (y - py)**2 >= dist**2 - 1e-7 for px, py, dist in neighbours):
                    choices.append((x, y))
        x, y = min(choices, key=lambda p: (abs(p[1] - baseline) + 0.35 * abs(p[0] - centre_x), p))
        points[i] = x, y
        placed.append((x, y, radius))
    offsets = ax.transData.inverted().transform(points)
    max_dev = np.max(np.abs(offsets[:, 1] - row))
    if max_dev > half_height:
        offsets[:, 1] = row + (offsets[:, 1] - row) * (half_height / max_dev)
    return offsets


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("real_datasets_results"))
    parser.add_argument("--out-dir", type=Path, default=Path("tables_and_figures/real_datasets"))
    parser.add_argument("--c-mode", choices=["pbp_vs_mean", "hyb_vs_pbp"], default="pbp_vs_mean")
    parser.add_argument("--d-panel", choices=["brier_nm", "auc_nm"], default="auc_nm")
    parser.add_argument("--out-name", default="real_data_ranks_and_hybrid")
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mt = pd.read_csv(args.input / "metrics_all_methods.csv")
    mf = pd.read_csv(args.input / "dataset_manifest.csv")
    mf["N_per_M"] = mf["N"] / mf["n_patterns"]
    med_nm = float(mf["N_per_M"].median())
    high_set = set(mf.loc[mf["N_per_M"] >= med_nm, "Dataset"])

    scores = mt.groupby(["Dataset", "Method"], as_index=False).agg(
        AUC=("AUC", "mean"),
        Brier=("Brier", "mean"),
        Coverage=("Coverage", "mean"),
    )
    scores["Rank_AUC"] = scores.groupby("Dataset")["AUC"].rank(ascending=False, method="average")
    scores["Rank_Brier"] = scores.groupby("Dataset")["Brier"].rank(ascending=True, method="average")
    scores["WellSupported"] = scores["Dataset"].isin(high_set)

    avg_all = scores.groupby("Method")[["Rank_AUC", "Rank_Brier"]].mean()
    avg_hi = scores[scores["WellSupported"]].groupby("Method")[["Rank_AUC", "Rank_Brier"]].mean()
    order = avg_all.mean(axis=1).sort_values(kind="stable").index.tolist()

    scores.to_csv(args.out_dir / "real_data_dataset_ranks.csv", index=False)
    rank_tbl = avg_all.loc[order].copy()
    rank_tbl.columns = ["All_AUC", "All_Brier"]
    rank_tbl["HighNM_AUC"] = avg_hi.loc[order, "Rank_AUC"]
    rank_tbl["HighNM_Brier"] = avg_hi.loc[order, "Rank_Brier"]
    rank_tbl.to_csv(args.out_dir / "real_data_average_ranks.csv")

    piv_auc = scores.pivot(index="Dataset", columns="Method", values="AUC")
    piv_brier = scores.pivot(index="Dataset", columns="Method", values="Brier")
    comp = mf[["Dataset", "N", "n_patterns", "N_per_M"]].copy()
    comp["WellSupported"] = comp["Dataset"].isin(high_set)
    comp["dAUC_PbP"] = piv_auc.loc[comp["Dataset"], "PbP"].to_numpy() - piv_auc.loc[comp["Dataset"], "Mean.IMP"].to_numpy()
    comp["dAUC_Hyb"] = piv_auc.loc[comp["Dataset"], "PbP.Hybrid"].to_numpy() - piv_auc.loc[comp["Dataset"], "Mean.IMP"].to_numpy()
    comp["dAUC_Hyb_vs_PbP"] = piv_auc.loc[comp["Dataset"], "PbP.Hybrid"].to_numpy() - piv_auc.loc[comp["Dataset"], "PbP"].to_numpy()
    comp["dBrier_PbP"] = piv_brier.loc[comp["Dataset"], "PbP"].to_numpy() - piv_brier.loc[comp["Dataset"], "Mean.IMP"].to_numpy()
    comp["dBrier_Hyb"] = piv_brier.loc[comp["Dataset"], "PbP.Hybrid"].to_numpy() - piv_brier.loc[comp["Dataset"], "Mean.IMP"].to_numpy()
    comp.to_csv(args.out_dir / "real_data_hybrid_comparison.csv", index=False)

    plt.rcdefaults()
    plt.rcParams.update({
        "font.size": 10.0,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(13.2, 6.45))
    outer = fig.add_gridspec(1, 2, width_ratios=[2.22, 1.05], wspace=0.20)
    left = outer[0].subgridspec(1, 2, wspace=0.12)
    right = outer[1].subgridspec(2, 1, hspace=0.40)

    rank_axes = [fig.add_subplot(left[0]), fig.add_subplot(left[1])]
    ax_c = fig.add_subplot(right[0])
    ax_d = fig.add_subplot(right[1])

    def method_color(m):
        if m in ("PbP.Hybrid", "PbP", "Mean.IMP"):
            return ORANGE
        return SLATE

    swarms = []
    for ax, col_rk, title_txt in zip(rank_axes, ["Rank_AUC", "Rank_Brier"], ["(a) ROC-AUC", "(b) Brier score"]):
        best_hi = avg_hi[col_rk].min()
        for row, method in enumerate(order):
            part = scores[scores["Method"] == method]
            color = method_color(method)
            if row % 2 == 0:
                ax.axhspan(row - 0.5, row + 0.5, color="#f3f5f6", zorder=0)
            mean_all = avg_all.loc[method, col_rk]
            mean_hi = avg_hi.loc[method, col_rk]

            hi_mask = part["WellSupported"].to_numpy()
            ranks_arr = part[col_rk].to_numpy()
            dots_all = ax.scatter(
                ranks_arr,
                np.full(len(part), row),
                s=11.0,
                facecolors=[color if h else "white" for h in hi_mask],
                edgecolors=[color for _ in hi_mask],
                linewidths=[0.45 if h else 0.75 for h in hi_mask],
                alpha=0.72,
                zorder=2,
            )
            swarms.append((ax, dots_all, ranks_arr, row, [(mean_all, 64.0), (mean_hi, 42.0)]))
            ax.scatter(mean_all, row, s=62, facecolors="white", edgecolors=color, linewidths=1.35, zorder=5)
            ax.scatter(mean_all, row, s=36, marker="+", color=color, linewidths=1.45, zorder=6)
            ax.scatter(mean_hi, row, s=40, marker="D", color=color, edgecolors="white", linewidths=0.75, zorder=4)

            is_best_hi = np.isclose(mean_hi, best_hi)
            ax.text(17.95, row, f"{mean_all:.2f}", va="center", ha="right", color=color, fontsize=8.3,
                    fontweight="bold" if method == "PbP.Hybrid" else "normal")
            ax.text(21.45, row, f"{mean_hi:.2f}", va="center", ha="right", color=color, fontsize=8.3,
                    fontweight="bold" if is_best_hi else "normal")

        ax.set_title(title_txt, pad=6)
        ax.text(17.95, -0.88, "All", fontsize=8.2, color="0.35", ha="right")
        ax.text(21.45, -0.88, f"N/M≥{med_nm:.0f}", fontsize=7.9, color="0.35", ha="right")
        ax.set_xlim(0.4, 21.85)
        ax.set_ylim(len(order) - 0.5, -1.2)
        ax.set_xticks([1, 4, 7, 10, 13, 15])
        ax.set_xlabel("Within-dataset rank (1 = best)", labelpad=6)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order if ax is rank_axes[0] else [])
        ax.tick_params(axis="both", length=0, labelsize=9.2)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce1e5", linewidth=0.6)
        for sp in ax.spines.values():
            sp.set_visible(False)

    for lbl in rank_axes[0].get_yticklabels():
        txt = lbl.get_text()
        if txt in ("PbP.Hybrid", "PbP", "Mean.IMP"):
            lbl.set_color(method_color(txt))
            if txt == "PbP.Hybrid":
                lbl.set_fontweight("bold")

    if args.c_mode == "hyb_vs_pbp":
        xmin = min(-0.025, comp["dAUC_Hyb_vs_PbP"].min() - 0.015)
        xmax = max(0.225, comp["dAUC_Hyb_vs_PbP"].max() + 0.015)
        ymin = min(-0.080, comp["dAUC_Hyb"].min() - 0.012)
        ymax = max(0.092, comp["dAUC_Hyb"].max() + 0.014)

        ax_c.axvspan(0.0, xmax, ymin=(0.0 - ymin) / (ymax - ymin), ymax=1.0, color="#e8f1fa", alpha=0.70, zorder=0)
        ax_c.axvspan(xmin, 0.0, ymin=0.0, ymax=1.0, color="0.93", alpha=0.55, zorder=0)
        ax_c.axhline(0.0, color="0.45", linestyle="--", linewidth=0.85, zorder=1)
        ax_c.axvline(0.0, color="0.45", linestyle="--", linewidth=0.85, zorder=1)

        for is_hi, col, lbl in [(False, ORANGE, f"$N/M < {med_nm:.0f}$"),
                                (True, NAVY, f"$N/M \\geq {med_nm:.0f}$")]:
            sub = comp[comp["WellSupported"] == is_hi]
            ax_c.scatter(
                sub["dAUC_Hyb_vs_PbP"],
                sub["dAUC_Hyb"],
                s=32,
                facecolors=col if is_hi else "white",
                edgecolors=col,
                linewidths=1.0,
                alpha=0.88,
                zorder=4 if is_hi else 3,
                label=lbl,
            )

        annotate_c = {
            "pedestrian": (6, -3),
            "soybean": (6, 2),
            "tbc": (6, -3),
            "cjs": (6, 2),
            "labor": (-18, 7),
            "colic": (-12, -13),
            "hepatitis": (5, 2),
        }
        for ds_name, (dx, dy) in annotate_c.items():
            r = comp[comp["Dataset"] == ds_name]
            if not r.empty:
                ax_c.annotate(
                    ds_name,
                    xy=(r["dAUC_Hyb_vs_PbP"].iloc[0], r["dAUC_Hyb"].iloc[0]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.6,
                    color="0.25",
                )

        n_beats_both = int(((comp["dAUC_Hyb"] > 0) & (comp["dAUC_Hyb_vs_PbP"] > 1e-4)).sum())
        ax_c.text(0.97, 0.94, f"Beats both ({n_beats_both})", transform=ax_c.transAxes,
                  fontsize=8.0, color=NAVY, fontweight="bold", ha="right", va="top")
        c_handles = [
            Line2D([], [], marker="o", color=NAVY, linestyle="none", markersize=5.2,
                   label=f"$N/M \\geq {med_nm:.0f}$"),
            Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=ORANGE,
                   markeredgewidth=1.0, linestyle="none", markersize=5.2,
                   label=f"$N/M < {med_nm:.0f}$"),
        ]
        ax_c.legend(handles=c_handles, loc="lower right", frameon=False, fontsize=7.7,
                    handletextpad=0.3, borderpad=0.25, labelspacing=0.3)
        ax_c.set_xlim(xmin, xmax)
        ax_c.set_ylim(ymin, ymax)
        ax_c.set_xlabel(r"$\Delta\mathrm{AUC}$: Hybrid $-$ PbP", labelpad=4)
        ax_c.set_ylabel(r"$\Delta\mathrm{AUC}$: Hybrid $-$ Mean.IMP", labelpad=4)
        ax_c.set_title("(c) Direct 3-way AUC shift", loc="left", pad=5)
        ax_c.grid(alpha=0.2)
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)
    else:
        xmin = min(-0.21, comp["dAUC_PbP"].min() - 0.015)
        xmax = max(0.095, comp["dAUC_PbP"].max() + 0.015)
        ymin = min(-0.075, comp["dAUC_Hyb"].min() - 0.012)
        ymax = max(0.095, comp["dAUC_Hyb"].max() + 0.015)

        diag_lo = max(xmin, ymin)
        diag_hi = min(xmax, ymax)
        x_wedge = np.array([xmin, 0.0, diag_hi])
        ax_c.fill_between(x_wedge, np.maximum(0.0, x_wedge), ymax, color="#e8f1fa", alpha=0.68, zorder=0)
        ax_c.axhline(0.0, color="0.45", linestyle="--", linewidth=0.8, zorder=1)
        ax_c.axvline(0.0, color="0.45", linestyle="--", linewidth=0.8, zorder=1)
        ax_c.fill_between([diag_lo, diag_hi], [ymin, ymin], [diag_lo, diag_hi], color="0.93", alpha=0.55, zorder=0)
        ax_c.plot([diag_lo, diag_hi], [diag_lo, diag_hi], color="0.35", linestyle="--", linewidth=0.95, zorder=1)

        for is_hi, col, mk, lbl in [(False, ORANGE, "o", f"Sparse ($N/M < {med_nm:.0f}$)"),
                                    (True, NAVY, "o", f"Well-supported ($N/M \\geq {med_nm:.0f}$)")]:
            sub = comp[comp["WellSupported"] == is_hi]
            ax_c.scatter(
                sub["dAUC_PbP"],
                sub["dAUC_Hyb"],
                s=32,
                facecolors=col if is_hi else "white",
                edgecolors=col,
                linewidths=1.0,
                alpha=0.88,
                zorder=4 if is_hi else 3,
                label=lbl,
            )

        annotate_c = {
            "pedestrian": (-38, -12),
            "soybean": (-16, 10),
            "tbc": (6, -3),
            "cjs": (-22, 4),
            "labor": (6, 8),
            "colic": (2, -13),
        }
        for ds_name, (dx, dy) in annotate_c.items():
            r = comp[comp["Dataset"] == ds_name]
            if not r.empty:
                ax_c.annotate(
                    ds_name,
                    xy=(r["dAUC_PbP"].iloc[0], r["dAUC_Hyb"].iloc[0]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.6,
                    color="0.25",
                )

        n_beats_both = int(((comp["dAUC_Hyb"] > 0) & (comp["dAUC_Hyb"] > comp["dAUC_PbP"] + 1e-4)).sum())
        ax_c.text(0.03, 0.94, f"Beats both ({n_beats_both})", transform=ax_c.transAxes,
                  fontsize=8.0, color=NAVY, fontweight="bold", ha="left", va="top")
        ax_c.text(-0.038, -0.044, "Hybrid = PbP", fontsize=7.5, color="0.35",
                  rotation=45, rotation_mode="anchor", transform_rotates_text=True,
                  ha="center", va="top")
        ax_c.text(0.96, 0.06, "Hybrid < PbP", transform=ax_c.transAxes,
                  fontsize=7.4, color="0.45", ha="right", va="bottom")
        c_handles = [
            Line2D([], [], marker="o", color=NAVY, linestyle="none", markersize=5.2,
                   label=f"$N/M \\geq {med_nm:.0f}$"),
            Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=ORANGE,
                   markeredgewidth=1.0, linestyle="none", markersize=5.2,
                   label=f"$N/M < {med_nm:.0f}$"),
        ]
        ax_c.legend(handles=c_handles, loc="lower left", frameon=False, fontsize=7.7,
                    handletextpad=0.3, borderpad=0.25, labelspacing=0.3)
        ax_c.set_xlim(xmin, xmax)
        ax_c.set_ylim(ymin, ymax)
        ax_c.set_xlabel(r"$\Delta\mathrm{AUC}$: PbP $-$ Mean.IMP", labelpad=4)
        ax_c.set_ylabel(r"$\Delta\mathrm{AUC}$: Hybrid $-$ Mean.IMP", labelpad=4)
        ax_c.set_title("(c) Direct 3-way AUC shift", loc="left", pad=5)
        ax_c.grid(alpha=0.2)
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)

    ax_d.axhline(0.0, color="0.45", linestyle="--", linewidth=0.8, zorder=1)
    ax_d.axvline(med_nm, color="0.35", linestyle="-.", linewidth=0.9, zorder=1)

    if args.d_panel == "brier_nm":
        y_pbp = comp["dBrier_PbP"].to_numpy()
        y_hyb = comp["dBrier_Hyb"].to_numpy()
        ax_d.set_ylabel(r"$\Delta\mathrm{Brier}$ vs. Mean.IMP" + "\n(lower better)", labelpad=4)
        ax_d.set_title("(d) PbP → Hybrid Brier shift by $N/M$", loc="left", pad=5)
        y_lo = min(-0.048, min(y_pbp.min(), y_hyb.min()) - 0.008)
        y_hi = max(0.135, max(y_pbp.max(), y_hyb.max()) + 0.012)
        ax_d.set_ylim(y_lo, y_hi)
    else:
        y_pbp = comp["dAUC_PbP"].to_numpy()
        y_hyb = comp["dAUC_Hyb"].to_numpy()
        ax_d.set_ylabel(r"$\Delta\mathrm{AUC}$ vs. Mean.IMP" + "\n(higher better)", labelpad=4)
        ax_d.set_title("(d) PbP → Hybrid AUC shift by $N/M$", loc="left", pad=5)
        y_lo = min(-0.21, min(y_pbp.min(), y_hyb.min()) - 0.012)
        y_hi = max(0.095, max(y_pbp.max(), y_hyb.max()) + 0.012)
        ax_d.set_ylim(y_lo, y_hi)

    xs = comp["N_per_M"].to_numpy()
    for xi, yp, yh in zip(xs, y_pbp, y_hyb):
        if abs(yh - yp) > 0.002:
            ax_d.annotate(
                "",
                xy=(xi, yh),
                xytext=(xi, yp),
                arrowprops=dict(arrowstyle="->", color="0.55", lw=0.85, shrinkA=2.5, shrinkB=2.5),
                zorder=2,
            )
    ax_d.scatter(xs, y_pbp, s=26, facecolors="white", edgecolors=ORANGE, linewidths=1.0, zorder=3, label="PbP")
    ax_d.scatter(xs, y_hyb, s=28, color=NAVY, edgecolors="white", linewidths=0.45, zorder=4, label="PbP.Hybrid")

    ax_d.set_xscale("log")
    ax_d.set_xlabel(r"Observations per pattern, $N / M$", labelpad=4)
    if args.d_panel == "brier_nm":
        ax_d.text(med_nm * 1.15, ax_d.get_ylim()[1] * 0.90, f"Median\n$N/M={med_nm:.0f}$",
                  fontsize=7.6, color="0.3", ha="left", va="top")
        ax_d.legend(loc="upper right", frameon=False, fontsize=7.8, handletextpad=0.3, borderpad=0.2)
    else:
        ax_d.text(med_nm * 1.15, ax_d.get_ylim()[1] * 0.92, f"Median\n$N/M={med_nm:.0f}$",
                  fontsize=7.6, color="0.3", ha="left", va="top")
        ax_d.legend(loc="lower right", frameon=False, fontsize=7.9, handletextpad=0.3, borderpad=0.3)
    ax_d.grid(alpha=0.2)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    mean_all_handle = (
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=SLATE,
               markeredgewidth=1.35, linestyle="none", markersize=7.8),
        Line2D([], [], marker="+", color=SLATE, markeredgewidth=1.45,
               linestyle="none", markersize=6.0),
    )
    handles = [
        Line2D([], [], marker="o", color=SLATE, linestyle="none", markersize=4.5, label=f"Dataset ($N/M \\geq {med_nm:.0f}$)"),
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=SLATE, markeredgewidth=0.9,
               linestyle="none", markersize=4.5, label=f"Dataset ($N/M < {med_nm:.0f}$)"),
        mean_all_handle,
        Line2D([], [], marker="D", color=SLATE, markeredgecolor="white", linestyle="none",
               markersize=6.4, label=f"Mean rank ($N/M \\geq {med_nm:.0f}$)"),
    ]
    labels = [
        f"Dataset ($N/M \\geq {med_nm:.0f}$)",
        f"Dataset ($N/M < {med_nm:.0f}$)",
        "Mean rank (All 35)",
        f"Mean rank ($N/M \\geq {med_nm:.0f}$)",
    ]
    fig.legend(
        handles=handles,
        labels=labels,
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="lower center",
        bbox_to_anchor=(0.39, 0.005),
        ncol=4,
        frameon=False,
        fontsize=8.6,
        handletextpad=0.35,
        columnspacing=1.1,
    )

    fig.subplots_adjust(left=0.145, right=0.985, top=0.935, bottom=0.125)
    fig.canvas.draw()
    for ax, dots, vals, row, obstacles in swarms:
        dots.set_offsets(beeswarm_offsets(ax, vals, row, obstacles, half_height=0.45, size=11.0))

    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"{args.out_name}.{ext}", dpi=240,
                    bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"Saved {args.out_dir / args.out_name}.pdf and .png")


if __name__ == "__main__":
    main()
