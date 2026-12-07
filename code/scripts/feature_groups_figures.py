"""Figures for the feature-groups analysis (feature_groups*.py)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from feature_groups import ROOT, features
from feature_groups_report import MODELS, fmean

OUT = ROOT / "results" / "xai_analysis" / "feature_groups"
DIV = LinearSegmentedColormap.from_list("div", ["#104281", "#3987e5", "#f0efec", "#ec835a", "#b3261e"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#6da7ec", "#2a78d6", "#104281"])
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2 = "#1a1a19", "#5f5e5a"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.spines.top": False, "axes.spines.right": False})


def strip(fig, rect, fam, order, fams):
    ax = fig.add_axes(rect)
    ax.imshow(np.array([[fams.index(f) for f in fam[order]]]), aspect="auto", cmap=ListedColormap(CAT[:len(fams)]),
              vmin=-.5, vmax=len(fams) - .5, interpolation="nearest")
    ax.axis("off")
    for i, f in enumerate(fams):
        fig.text(rect[0] + i * 0.115, rect[1] + 0.03, "■ " + f, color=CAT[i], fontsize=8)


def split_heat(upper, lower, order, fam, names, title, fname, cmap, vmin, label, ticks=True):
    fams = sorted(set(fam))
    a, b = upper[np.ix_(order, order)], lower[np.ix_(order, order)]
    c = np.triu(a, 1) + np.tril(b, -1)
    np.fill_diagonal(c, np.nan)
    fig = plt.figure(figsize=(9.2, 8.8))
    ax = fig.add_axes([0.09, 0.05, 0.77, 0.80])
    im = ax.imshow(c, cmap=cmap, vmin=vmin, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks(range(len(order)) if ticks else [], names[order] if ticks else [], fontsize=3.1)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.09, 0.965, title, fontsize=11, color=INK)
    fig.text(0.09, 0.94, "triangolo superiore: attribuzioni IG · triangolo inferiore: input (x − media del giorno)",
             fontsize=8, color=INK2)
    strip(fig, [0.09, 0.855, 0.77, 0.012], fam, order, fams)
    cb = fig.colorbar(im, cax=fig.add_axes([0.88, 0.25, 0.014, 0.45]))
    cb.set_label(label, color=INK2)
    cb.outline.set_visible(False)
    fig.savefig(OUT / fname, dpi=220)
    plt.close(fig)


def alpha158():
    r = np.load(OUT / "runs_alpha158.npz", allow_pickle=True)
    meta = pd.read_csv(OUT / "runs_alpha158.csv")
    names = np.array(r["features"])
    fam = features("alpha158").set_index("feature").loc[names, "family"].values
    data = fmean(np.load(OUT / "data_alpha158.npz", allow_pickle=True)["feat"])
    absattr = np.mean([np.nanmean(np.abs(r["feat"][(meta.model == m).values]), 0) for m in MODELS["alpha158"]], 0)
    signed = fmean(np.stack([fmean(r["feat"][(meta.model == m).values]) for m in MODELS["alpha158"]]))
    d = 1 - np.abs(data)
    np.fill_diagonal(d, 0)
    order = leaves_list(linkage(squareform((d + d.T) / 2, checks=False), "average"))
    split_heat(absattr, np.abs(data), order, fam, names, "Alpha158: |ρ| tra feature, run per run vs input",
               "heat_alpha158_abs.png", SEQ, 0, "|ρ| di Spearman (attribuzioni: media dei |ρ| per run)")
    split_heat(signed, data, order, fam, names, "Alpha158: ρ con segno, media tra run vs input",
               "heat_alpha158_signed.png", DIV, -1, "ρ di Spearman (attribuzioni: media di Fisher tra run)")


def alpha360():
    r = np.load(OUT / "runs_alpha360.npz", allow_pickle=True)
    meta = pd.read_csv(OUT / "runs_alpha360.csv")
    names = np.array(r["features"])
    cat = features("alpha360").set_index("feature").loc[names]
    data = fmean(np.load(OUT / "data_alpha360.npz", allow_pickle=True)["feat"])
    signed = fmean(np.stack([fmean(r["feat"][(meta.model == m).values]) for m in MODELS["alpha360"]]))
    series = np.array([n.rstrip("0123456789") for n in names])
    order = np.lexsort((cat["lag"].values, series == "VOLUME"))  # prices by lag, then volume by lag
    split_heat(signed, data, order, cat["family"].values, names,
               "Alpha360: ρ tra input, ordinati per serie (prezzi, poi volume) e lag",
               "heat_alpha360_signed.png", DIV, -1, "ρ di Spearman (attribuzioni: media di Fisher tra run)", ticks=False)


def family_scatter():
    p = pd.read_csv(OUT / "family_pairs_alpha158.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axhline(0, color="#c3c2b7", lw=0.8)
    ax.scatter(p.data_abs_rho, p.ig_local, s=36, color=CAT[0], edgecolor="#fcfcfb", lw=1.5, label="IG, contributo netto", zorder=3)
    ax.scatter(p.data_abs_rho, p.shapley_local, s=36, color=CAT[1], edgecolor="#fcfcfb", lw=1.5, label="Shapley", zorder=3)
    for (_, row), dy in zip(p.head(4).iterrows(), (-3, -12, 6, -3)):
        ax.annotate(row.pair.replace("~", " – "), (row.data_abs_rho, row.ig_local), xytext=(6, dy),
                    textcoords="offset points", fontsize=7, color=INK2)
    ax.annotate("volatility – volume", (0.11, p.set_index("pair").loc["volatility~volume", "ig_local"]), xytext=(6, -3),
                textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xlabel("ridondanza negli input: |ρ| medio tra le feature delle due famiglie")
    ax.set_ylabel("ρ dei contributi locali (titolo × giorno)")
    ax.set_title("Alpha158: più due famiglie sono ridondanti, più i loro contributi si compensano", loc="left",
                 fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.grid(axis="y", color="#e8e7e2", lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "family_pairs_alpha158.png", dpi=220)
    plt.close(fig)


def fam_mats(group):
    models = MODELS[group] + ["all"]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.7))
    for ax, mo in zip(axs, models):
        t = pd.read_csv(OUT / f"family_local_{group}_{mo}.csv", index_col=0)
        v = t.values.copy()
        np.fill_diagonal(v, np.nan)
        ax.imshow(v, cmap=DIV, vmin=-1, vmax=1)
        for i in range(len(t)):
            for j in range(len(t)):
                if i != j:
                    ax.text(j, i, f"{t.values[i, j]:+.2f}", ha="center", va="center", fontsize=6.3, color=INK)
        ax.set_xticks(range(len(t)), t.columns, rotation=60, ha="right")
        ax.set_yticks(range(len(t)), t.index)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(mo if mo != "all" else "media dei modelli", fontsize=8.5, loc="left", color=INK)
    fig.suptitle(f"{group}: correlazione dei contributi locali delle famiglie (sopra la diagonale IG netto, sotto Shapley)",
                 x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / f"family_local_{group}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    alpha158()
    alpha360()
    family_scatter()
    fam_mats("alpha158")
    fam_mats("alpha360")
