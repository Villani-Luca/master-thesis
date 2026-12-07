"""Analysis of the outputs of feature_groups.py: data-driven feature groups and their correlations.

Feature groups = average-linkage hierarchical clusters on 1 - |rho| of the attribution correlations
(Fisher mean over runs, then over models), cut at |rho| = THR. Compared with the predefined families
(ARI), with the clusters of the input correlations, and across models. Then the groups are correlated
with each other: block means of the feature correlations, local family correlations (IG net and
Shapley), and correlation of the global family shares across runs (CLR, centred within model).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score as ari

from feature_groups import ROOT, XAI, features

THR = 0.5
MODELS = {"alpha158": ["MASTER", "MATCC", "FactorVAE"], "alpha360": ["HIST", "FinFormer", "DiscoverPLF"]}


def fmean(stack: np.ndarray) -> np.ndarray:
    z = np.arctanh(np.clip(stack.astype(np.float64), -0.999, 0.999))
    with np.errstate(invalid="ignore"):
        m = np.tanh(np.nanmean(z, 0))
    np.fill_diagonal(m, 1.0)
    return m


def clusters(c: np.ndarray, thr: float = THR):
    d = 1 - np.abs(np.nan_to_num(c, nan=0.0))
    np.fill_diagonal(d, 0)
    link = linkage(squareform((d + d.T) / 2, checks=False), "average")
    return fcluster(link, 1 - thr, "distance"), leaves_list(link)


def upper(c):
    return np.abs(c[np.triu_indices_from(c, 1)])


def mantel(a, b):
    x, y = upper(a), upper(b)
    ok = ~(np.isnan(x) | np.isnan(y))
    return spearmanr(x[ok], y[ok])[0]


def block(c, labels, signed=True):
    u = sorted(set(labels))
    lab = np.asarray(labels)
    out = pd.DataFrame(index=u, columns=u, dtype=float)
    for i in u:
        for j in u:
            s = c[np.ix_(lab == i, lab == j)]
            if i == j:
                s = s[~np.eye(len(s), dtype=bool)] if len(s) > 1 else np.array([np.nan])
            out.loc[i, j] = np.nanmean(s if signed else np.abs(s))
    return out


def clr_shares(method: str, group: str, universes) -> pd.DataFrame:
    rows = []
    for m in MODELS[group]:
        for u in universes:
            for p in XAI.glob(f"{method}/{m}/{u}/*/seed*/y*/global_pred.parquet"):
                g = pd.read_parquet(p)
                g = g[(g.level == "family") & (g.name != "market")]
                col = "net" if method == "shapley" else "importance"
                s = g.set_index("name")[col]
                parts = p.parent.as_posix().split("/")
                rows.append(dict(model=m, universe=u, cell=parts[-3], seed=parts[-2], year=parts[-1],
                                 **(s / s.sum()).to_dict()))
    df = pd.DataFrame(rows)
    fams = sorted(c for c in df.columns if c not in ("model", "universe", "cell", "seed", "year"))
    lg = np.log(df[fams].clip(lower=1e-6))
    clr = lg.sub(lg.mean(1), axis=0)
    return df, fams, clr


def main(args):
    out = args.out
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.precision", 2)
    report = {}
    for group in ("alpha158", "alpha360"):
        print(f"\n{'=' * 30} {group} {'=' * 30}")
        r = np.load(out / f"runs_{group}.npz", allow_pickle=True)
        meta = pd.read_csv(out / f"runs_{group}.csv")
        cat = features(group).set_index("feature")
        names = list(r["features"])
        fam = cat.loc[names, "family"].values
        attr = {m: fmean(r["feat"][(meta.model == m).values]) for m in MODELS[group]}
        attr_all = fmean(np.stack(list(attr.values())))
        data = fmean(np.load(out / f"data_{group}.npz", allow_pickle=True)["feat"])
        mats = {"data": data, **attr, "attr_all": attr_all}
        cl = {k: clusters(v)[0] for k, v in mats.items()}

        # 1. how many groups, and do they match families / data / each other
        rows = []
        for k, lab in cl.items():
            sizes = np.bincount(lab)[1:]
            rows.append(dict(matrix=k, n_groups=len(sizes), groups_ge2=(sizes >= 2).sum(),
                             singletons=(sizes == 1).sum(), largest=sizes.max(),
                             ARI_family=ari(fam, lab), ARI_source=ari(cat.loc[names, "source"], lab),
                             ARI_horizon=ari(cat.loc[names, "horizon"], lab), ARI_data=ari(cl["data"], lab),
                             mantel_data=mantel(mats[k], data), mean_abs_rho=np.nanmean(upper(mats[k]))))
        summ = pd.DataFrame(rows).set_index("matrix")
        print("\nGroups (|rho| >= %.1f) and agreement:\n" % THR, summ)
        pair = pd.DataFrame({a: {b: ari(cl[a], cl[b]) for b in MODELS[group]} for a in MODELS[group]})
        man = pd.DataFrame({a: {b: mantel(attr[a], attr[b]) for b in MODELS[group]} for a in MODELS[group]})
        print("\nARI between model clusterings:\n", pair, "\nMantel (Spearman of |rho|) between models:\n", man)
        summ.to_csv(out / f"summary_{group}.csv")

        # stability: per-run matrix vs its model mean, by factor
        if group == "alpha158":
            iu = np.triu_indices(len(names), 1)
            vec = np.abs(np.nan_to_num(r["feat"][:, iu[0], iu[1]]))
            st = []
            for fac in ("seed", "year", "universe", "horizon"):
                others = [f for f in ("model", "seed", "year", "universe", "horizon") if f != fac]
                vals = []
                for _, g in meta.groupby(others):
                    idx = g.index.values
                    for i in range(len(idx)):
                        for j in range(i + 1, len(idx)):
                            vals.append(spearmanr(vec[idx[i]], vec[idx[j]])[0])
                st.append(dict(factor=fac, pairs=len(vals), median_mantel=np.median(vals)))
            others = ["seed", "year", "universe", "horizon"]
            vals = []
            for _, g in meta.groupby(others):
                idx = g.index.values
                for i in range(len(idx)):
                    for j in range(i + 1, len(idx)):
                        vals.append(spearmanr(vec[idx[i]], vec[idx[j]])[0])
            st.append(dict(factor="model", pairs=len(vals), median_mantel=np.median(vals)))
            st = pd.DataFrame(st)
            print("\nStability of the |rho| structure between runs differing in one factor:\n", st)
            st.to_csv(out / f"stability_{group}.csv", index=False)

        # 2. the groups of the consensus attribution matrix
        lab, order = clusters(attr_all)
        tab = []
        for g in np.unique(lab):
            mem = [names[i] for i in np.where(lab == g)[0]]
            ii = np.where(lab == g)[0]
            sub = lambda c: np.nanmean(np.abs(c[np.ix_(ii, ii)][~np.eye(len(ii), dtype=bool)])) if len(ii) > 1 else np.nan
            fams = pd.Series(fam[ii]).value_counts()
            tab.append(dict(group=g, size=len(ii), families=", ".join(f"{k} {v}" for k, v in fams.items()),
                            rho_attr=sub(attr_all), rho_data=sub(data), **{f"rho_{m}": sub(attr[m]) for m in MODELS[group]},
                            members=" ".join(mem)))
        tab = pd.DataFrame(tab).sort_values("size", ascending=False)
        tab.to_csv(out / f"groups_{group}.csv", index=False)
        print("\nGroups of the consensus attribution correlation:")
        with pd.option_context("display.max_colwidth", 400):
            print(tab[tab["size"] >= 2].to_string(index=False))
        print("singletons:", " ".join(tab[tab["size"] == 1].members))
        np.savez(out / f"matrices_{group}.npz", names=names, family=fam, labels=lab, order=order,
                 **{k: v for k, v in mats.items()})

        # 3. correlations between groups (signed block mean of the consensus matrix)
        big = tab[tab["size"] >= 2].group.values
        lab_big = np.where(np.isin(lab, big), lab, 0)
        bm = block(attr_all, lab_big).drop(index=0, columns=0, errors="ignore")
        bd = block(data, lab_big).drop(index=0, columns=0, errors="ignore")
        print("\nSigned mean rho between groups, attributions (upper) / data (lower):")
        comb = bm.copy()
        il = np.tril_indices(len(comb), -1)
        comb.values[il] = bd.values[il]
        print(comb)
        comb.to_csv(out / f"group_corr_{group}.csv")

        # 4. family x family
        fams = list(r["families"])
        fb_attr, fb_data = block(attr_all, fam), block(data, fam)
        fig = fb_attr.copy()
        il = np.tril_indices(len(fig), -1)
        fig.values[il] = fb_data.values[il]
        print("\nFamily blocks, signed mean feature rho: attributions (upper, diag = within) / data (lower):\n", fig)
        print("\nFamily blocks, mean |rho|: attributions (upper) / data (lower):")
        fa, fd = block(attr_all, fam, False), block(data, fam, False)
        fa.values[il] = fd.values[il]
        print(fa)
        loc = {}
        for kind in ("fam_ig", "fam_sh"):
            for m in MODELS[group]:
                loc[(kind, m)] = pd.DataFrame(fmean(r[kind][(meta.model == m).values]), index=fams, columns=fams)
            loc[(kind, "all")] = pd.DataFrame(fmean(np.stack([loc[(kind, m)].values for m in MODELS[group]])),
                                              index=fams, columns=fams)
        for m in MODELS[group] + ["all"]:
            t = loc[("fam_ig", m)].copy()
            t.values[il] = loc[("fam_sh", m)].values[il]
            print(f"\nLocal family correlation {m}: IG net (upper) / Shapley (lower):\n", t)
            t.to_csv(out / f"family_local_{group}_{m}.csv")

        # 5. global family shares across runs
        if group == "alpha158":
            for method in ("ig_joint", "shapley"):
                df, fs, clr = clr_shares(method, group, args.universes)
                cen = clr.groupby(df.model.values).transform(lambda x: x - x.mean())
                cen2 = clr.groupby([df.model.values, df.universe.values, df.cell.values]).transform(lambda x: x - x.mean())
                a, b = cen.corr(), cen2.corr()
                a.values[il] = b.values[il]
                print(f"\nGlobal shares ({method}, CLR) across {len(df)} runs: centred by model (upper) /"
                      " by model x universe x horizon (lower):\n", a)
                a.to_csv(out / f"family_global_{method}_{group}.csv")
                sh = df.groupby("model")[fs].mean()
                print("mean shares by model:\n", sh)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--universes", nargs="+", default=["dji", "nasdaq100", "sx5e"])
    p.add_argument("--out", type=Path, default=ROOT / "results" / "xai_analysis" / "feature_groups")
    main(p.parse_args())
