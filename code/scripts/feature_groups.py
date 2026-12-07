"""Feature groups from the XAI attributions, and how the groups correlate with each other.

Stage `runs`: for every IG run (target `pred` by default) sums the attribution over the look-back
(N, T, F) -> (N, F), drops market and constant features, and computes on the stock-days of the run:
  - the feature x feature Spearman correlation of the signed attributions;
  - the family x family Spearman correlation of the IG family net attributions (sum over the family);
  - the same for the exact family Shapley values.
Stage `data`: the same feature x feature correlation on the inputs (feature minus its cross-sectional
mean of the day, i.e. the x - baseline factor of IG), on the stock-days that were explained.
Results go to <out>/runs_<group>.npz and <out>/data_<group>.npz; the analysis is in
feature_groups_report.py.
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv
from scipy.stats import rankdata

from xaifin.data.features import catalog

ROOT = Path(__file__).resolve().parents[1]
XAI = ROOT / "results" / "xai"
GROUP = {"MASTER": "alpha158", "MATCC": "alpha158", "FactorVAE": "alpha158",
         "HIST": "alpha360", "FinFormer": "alpha360", "DiscoverPLF": "alpha360"}
RUN = re.compile(r"ig_joint/(\w+)/(\w+)/sl(\d+)_pl(\d+)/seed(\d+)/y(\d+)$")


def features(group: str) -> pd.DataFrame:
    c = catalog("dji")
    return c[(c.group == group) & ~c.constant].reset_index(drop=True)


def spearman(a: np.ndarray) -> np.ndarray:
    r = rankdata(a, axis=0).astype(np.float64)
    r -= r.mean(0)
    sd = np.sqrt((r ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (r.T @ r) / np.outer(sd, sd)
    c[:, sd < 1e-9] = np.nan
    c[sd < 1e-9, :] = np.nan
    return c.astype(np.float32)


def one_run(path: str, target: str):
    m = RUN.search(Path(path).as_posix())
    model, universe, sl, pl, seed, year = m.groups()
    group = GROUP[model]
    cat = features(group)
    z = np.load(Path(path) / f"attributions_{target}.npz", allow_pickle=True)
    names = list(z["feature_names"])
    idx = [names.index(f) for f in cat.feature]
    a = z["attr"][:, :, idx].astype(np.float32).sum(1)  # (N, F)
    feat = spearman(a)
    fams = sorted(cat.family.unique())
    fam_ig = np.stack([a[:, (cat.family == f).values].sum(1) for f in fams], 1)
    sh = np.load(str(path).replace("ig_joint", "shapley") + f"/attributions_{target}.npz", allow_pickle=True)
    sh_f = list(sh["families"])
    fam_sh = sh["attr"][:, [sh_f.index(f) for f in fams]].astype(np.float32)
    keys = pd.DataFrame({"date": z["date"], "ticker": z["ticker"]}).drop_duplicates()
    return dict(model=model, universe=universe, horizon=int(pl), seed=int(seed), year=int(year), group=group,
                feat=feat, fam_ig=spearman(fam_ig), fam_sh=spearman(fam_sh), n=len(a), keys=keys)


def stage_runs(args):
    paths = sorted(str(p) for u in args.universes for p in XAI.glob(f"ig_joint/*/{u}/*/seed*/y*")
                   if (p / f"attributions_{args.target}.npz").exists())
    print(f"{len(paths)} runs")
    out = {g: [] for g in ("alpha158", "alpha360")}
    keys = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(one_run, paths, [args.target] * len(paths), chunksize=2)):
            k = r.pop("keys")
            keys.setdefault((r["group"], r["universe"]), []).append(k)
            out[r["group"]].append(r)
            if i % 50 == 0:
                print(i, r["model"], r["universe"], r["horizon"], r["seed"], r["year"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for g, rs in out.items():
        meta = pd.DataFrame([{k: v for k, v in r.items() if k not in ("feat", "fam_ig", "fam_sh")} for r in rs])
        np.savez_compressed(args.out / f"runs_{g}.npz", feat=np.stack([r["feat"] for r in rs]),
                            fam_ig=np.stack([r["fam_ig"] for r in rs]), fam_sh=np.stack([r["fam_sh"] for r in rs]),
                            features=features(g).feature.values, families=np.array(sorted(features(g).family.unique())))
        meta.to_csv(args.out / f"runs_{g}.csv", index=False)
    for (g, u), ks in keys.items():
        pd.concat(ks).drop_duplicates().to_parquet(args.out / f"keys_{g}_{u}.parquet")


def stage_data(args):
    rows = []
    for g in ("alpha158", "alpha360"):
        cat = features(g)
        for u in args.universes:
            keys = pd.read_parquet(args.out / f"keys_{g}_{u}.parquet")
            keys["date"] = pd.to_datetime(keys["date"])
            dates = set(keys.date.dt.strftime("%Y-%m-%d"))
            path = ROOT / "data" / u / f"{u}_{g}.csv"
            reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=1 << 26),
                                    convert_options=pacsv.ConvertOptions(
                                        include_columns=["instrument", "date", *cat.feature],
                                        column_types={"date": "string", "instrument": "string"}))
            parts = []
            for batch in reader:
                df = batch.to_pandas()
                df = df[df.date.str[:10].isin(dates)]
                if len(df):
                    parts.append(df)
            df = pd.concat(parts)
            df["date"] = pd.to_datetime(df.date.str[:10])
            df = df.merge(keys.rename(columns={"ticker": "instrument"}), on=["date", "instrument"])
            x = df[cat.feature].astype(np.float64)
            x = x - x.groupby(df.date.values).transform("mean")  # x - baseline of IG
            for year, part in x.groupby(df.date.dt.year.values):
                ok = part.notna().all(1)
                rows.append(dict(group=g, universe=u, year=year, n=int(ok.sum()), feat=spearman(part[ok].values)))
                print(g, u, year, int(ok.sum()), flush=True)
    for g in ("alpha158", "alpha360"):
        rs = [r for r in rows if r["group"] == g]
        np.savez_compressed(args.out / f"data_{g}.npz", feat=np.stack([r["feat"] for r in rs]),
                            features=features(g).feature.values)
        pd.DataFrame([{k: v for k, v in r.items() if k != "feat"} for r in rs]).to_csv(args.out / f"data_{g}.csv",
                                                                                       index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["runs", "data", "all"])
    p.add_argument("--universes", nargs="+", default=["dji", "nasdaq100", "sx5e"])
    p.add_argument("--target", default="pred")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "xai_analysis" / "feature_groups")
    a = p.parse_args()
    if a.stage in ("runs", "all"):
        stage_runs(a)
    if a.stage in ("data", "all"):
        stage_data(a)
