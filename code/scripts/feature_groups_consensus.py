"""Consensus feature groups and redundant-pair behaviour (follows feature_groups.py / feature_groups_report.py).

The attribution correlations are structured inside each run but their signs change between runs, so
the Fisher mean over runs washes them out. Here:
  1. each run is clustered on 1 - |rho| (average linkage, cut at |rho| = THR); the co-assignment
     frequency of two features (share of runs where they share a group) is averaged per model and
     over models, and the consensus groups are the clusters of 1 - frequency cut at FREQ;
  2. for the input pairs that are redundant in the data (|rho_data| >= 0.7), whether the attributions
     agree (rho_attr > +0.2: the two features push the same stock the same way) or offset
     (rho_attr < -0.2: what one adds the other takes away), and whether the sign survives a seed change;
  3. family level: data redundancy between two families vs the correlation of their local
     contributions.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score as ari

from feature_groups import ROOT, features
from feature_groups_report import MODELS, block, clusters, fmean

FREQ = 0.5


def consensus_labels(p: np.ndarray, freq: float = FREQ):
    return clusters(p, freq)


def main(args):
    out = args.out
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.precision", 2)
    for group in ("alpha158", "alpha360"):
        print(f"\n{'=' * 30} {group} {'=' * 30}")
        r = np.load(out / f"runs_{group}.npz", allow_pickle=True)
        meta = pd.read_csv(out / f"runs_{group}.csv")
        cat = features(group).set_index("feature")
        names = list(r["features"])
        fam = cat.loc[names, "family"].values
        data = fmean(np.load(out / f"data_{group}.npz", allow_pickle=True)["feat"])
        F = r["feat"]
        n = len(names)
        iu = np.triu_indices(n, 1)

        # per-run structure
        au = np.abs(F[:, iu[0], iu[1]])
        print("per-run mean |rho| attributions by model:", meta.assign(v=np.nanmean(au, 1)).groupby("model").v.mean().round(3).to_dict(),
              "| data:", round(np.nanmean(np.abs(data[iu])), 3))

        for thr in args.thr:
            co = {}
            for m in MODELS[group]:
                idx = np.where(meta.model == m)[0]
                acc = np.zeros((n, n))
                for i in idx:
                    lab = clusters(F[i], thr)[0]
                    acc += lab[:, None] == lab[None, :]
                co[m] = acc / len(idx)
            co_all = np.mean(list(co.values()), 0)
            lab_data = clusters(data, thr)[0]
            rows = []
            for k, p in {**co, "all": co_all}.items():
                lab = consensus_labels(p)[0]
                sizes = np.bincount(lab)[1:]
                rows.append(dict(matrix=k, groups_ge2=(sizes >= 2).sum(), singletons=(sizes == 1).sum(),
                                 largest=sizes.max(), ARI_family=ari(fam, lab), ARI_data=ari(lab_data, lab),
                                 mean_cofreq=p[iu].mean(), cofreq_if_data_grouped=p[iu][(lab_data[:, None] == lab_data[None, :])[iu]].mean(),
                                 cofreq_same_family=p[iu][(fam[:, None] == fam[None, :])[iu]].mean()))
            sizes = np.bincount(lab_data)[1:]
            rows.append(dict(matrix="data", groups_ge2=(sizes >= 2).sum(), singletons=(sizes == 1).sum(),
                             largest=sizes.max(), ARI_family=ari(fam, lab_data), ARI_data=1.0))
            summ = pd.DataFrame(rows).set_index("matrix")
            print(f"\n[thr |rho| = {thr}] consensus groups (co-assigned in >= {FREQ:.0%} of runs):\n", summ)
            summ.to_csv(out / f"consensus_summary_{group}_thr{thr}.csv")
            print("ARI between models:", {f"{a}-{b}": round(ari(consensus_labels(co[a])[0], consensus_labels(co[b])[0]), 2)
                                          for i, a in enumerate(MODELS[group]) for b in MODELS[group][i + 1:]})

            lab, order = consensus_labels(co_all)
            tab = []
            for g in np.unique(lab):
                ii = np.where(lab == g)[0]
                if len(ii) < 2:
                    continue
                sub = lambda c: c[np.ix_(ii, ii)][~np.eye(len(ii), dtype=bool)].mean()
                tab.append(dict(size=len(ii), families=", ".join(f"{k} {v}" for k, v in pd.Series(fam[ii]).value_counts().items()),
                                cofreq=sub(co_all), **{f"cofreq_{m}": sub(co[m]) for m in MODELS[group]},
                                rho_data=sub(np.abs(data)), members=" ".join(names[i] for i in ii)))
            tab = pd.DataFrame(tab).sort_values("size", ascending=False) if tab else pd.DataFrame()
            tab.to_csv(out / f"consensus_groups_{group}_thr{thr}.csv", index=False)
            if len(tab):
                with pd.option_context("display.max_colwidth", 300, "display.max_rows", 80):
                    print(tab.head(40).to_string(index=False))
            np.savez(out / f"consensus_{group}_thr{thr}.npz", names=names, family=fam, labels=lab, order=order,
                     co_all=co_all, data=data, **{f"co_{m}": co[m] for m in MODELS[group]})

        # 2. redundant input pairs: agree or offset?
        dvec = data[iu]
        red = np.abs(dvec) >= 0.7
        print(f"\nRedundant input pairs (|rho_data| >= 0.7): {red.sum()} of {len(dvec)}")
        A = F[:, iu[0], iu[1]][:, red]
        rows = []
        for m in MODELS[group]:
            a = A[(meta.model == m).values]
            rows.append(dict(model=m, median_rho=np.nanmedian(a), agree=np.nanmean(a > 0.2), offset=np.nanmean(a < -0.2),
                             weak=np.nanmean(np.abs(a) <= 0.2)))
        base = F[:, iu[0], iu[1]][:, ~red]
        rows.append(dict(model="(non-redundant pairs, all models)", median_rho=np.nanmedian(base),
                         agree=np.nanmean(base > 0.2), offset=np.nanmean(base < -0.2), weak=np.nanmean(np.abs(base) <= 0.2)))
        t = pd.DataFrame(rows)
        print(t)
        t.to_csv(out / f"redundant_pairs_{group}.csv", index=False)
        # sign stability across seeds (same model, universe, horizon, year)
        rows = []
        for m in MODELS[group]:
            same, n_cells = [], 0
            for _, g in meta[meta.model == m].groupby(["universe", "horizon", "year"]):
                if len(g) < 2:
                    continue
                s = np.sign(A[g.index.values])
                strong = np.abs(A[g.index.values]) > 0.2
                ok = strong.all(0)
                same.append((s[:, ok] == s[0, ok]).all(0).mean() if ok.any() else np.nan)
                n_cells += 1
            rows.append(dict(model=m, cells=n_cells, same_sign_all_seeds=np.nanmean(same)))
        print("Of the redundant pairs strong (|rho| > 0.2) in every seed, share with the same sign in all seeds:\n",
              pd.DataFrame(rows))
        # pairs most often agreeing / offsetting
        pair_names = np.array([f"{names[i]}~{names[j]}" for i, j in zip(*iu)])[red]
        med = pd.DataFrame({m: np.nanmedian(A[(meta.model == m).values], 0) for m in MODELS[group]}, index=pair_names)
        med["data"] = dvec[red]
        med["mean"] = med[MODELS[group]].mean(1)
        print("Redundant pairs, median rho_attr by model, most agreeing:\n", med.sort_values("mean").tail(8))
        print("most offsetting:\n", med.sort_values("mean").head(8))
        med.to_csv(out / f"redundant_pairs_detail_{group}.csv")

        # 3. family level: data redundancy vs local contribution correlation
        if group == "alpha158":
            fams = list(r["families"])
            fd = block(np.abs(data), fam).loc[fams, fams]
            fi = pd.DataFrame(fmean(np.stack([fmean(r["fam_ig"][(meta.model == m).values]) for m in MODELS[group]])),
                              index=fams, columns=fams)
            fs = pd.DataFrame(fmean(np.stack([fmean(r["fam_sh"][(meta.model == m).values]) for m in MODELS[group]])),
                              index=fams, columns=fams)
            ju = np.triu_indices(len(fams), 1)
            pairs = pd.DataFrame({"pair": [f"{fams[i]}~{fams[j]}" for i, j in zip(*ju)], "data_abs_rho": fd.values[ju],
                                  "ig_local": fi.values[ju], "shapley_local": fs.values[ju]}).sort_values("data_abs_rho", ascending=False)
            print("\nFamily pairs: data redundancy vs correlation of local contributions:\n", pairs.to_string(index=False))
            print("Spearman(data |rho|, IG local) = %.2f, (data |rho|, Shapley local) = %.2f"
                  % (spearmanr(pairs.data_abs_rho, pairs.ig_local)[0], spearmanr(pairs.data_abs_rho, pairs.shapley_local)[0]))
            pairs.to_csv(out / f"family_pairs_{group}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--thr", type=float, nargs="+", default=[0.5, 0.3])
    p.add_argument("--out", type=Path, default=ROOT / "results" / "xai_analysis" / "feature_groups")
    main(p.parse_args())
