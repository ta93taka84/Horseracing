"""地方競馬（ダート）の重賞を、過去5走の情報だけで予想するモデル。

JRAのダート戦（1600m以上）で「過去5走から作った特徴」→「着順」を学習し、
地方競馬情報サイトの出馬表から作った同じ特徴に当てはめる。
レースの格は JRA と地方・海外で同じ尺度（GI=5 … 未勝利=0）にそろえる（近似）。

    python src/nar_model.py --entries entries/tokyodaishoten2026 --date 2026-12-29 --distance 2000 --prefix tokyodaishoten2026_
"""
import argparse
import warnings
import itertools
import json
import re
import unicodedata
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"
N = lambda s: unicodedata.normalize("NFKC", str(s or ""))


def level_jra(grade, cls):
    g = N(grade)
    if g in ("GI", "GⅠ"): return 5.0
    if g in ("GII", "GⅡ"): return 4.0
    if g in ("GIII", "GⅢ"): return 3.0
    if "リステッド" in g: return 2.5
    return {"オープン": 2.0, "3勝クラス": 1.5, "2勝クラス": 1.0, "1勝クラス": 0.5}.get(N(cls), 0.0)


JRA_TRACKS = ("札幌", "函館", "福島", "新潟", "東京", "中山", "中京", "京都", "阪神", "小倉")


def level_nar(name, track=""):
    n = N(name).replace("Ⅰ", "I")
    m = re.search(r"(Jpn|G)(III|II|I)(?!I)", n)
    if m: return {"I": 5.0, "II": 4.0, "III": 3.0}[m.group(2)]
    if N(track).lstrip("J") in JRA_TRACKS:      # JRAのレース（出馬表では競馬場名の頭に J が付く）
        for k, v in (("3勝", 1.5), ("2勝", 1.0), ("1勝", 0.5), ("オープン", 2.0), ("未勝利", 0.0), ("新馬", 0.0)):
            if k in n: return v
        return 2.0
    if "重賞" in n or n.endswith("重"): return 2.0      # 地方の重賞（交流でないもの。名前が途中で切れている場合も）
    if "オープン" in n or "OP" in n: return 1.5
    if "A1" in n: return 1.2
    if "A2" in n: return 1.0
    if re.search(r"B\d", n): return 0.6
    if re.search(r"C\d", n): return 0.3
    return 0.8


def tsec(x):
    m = re.fullmatch(r"(\d+):(\d\d\.\d)", str(x))
    return int(m.group(1)) * 60 + float(m.group(2)) if m else np.nan


def jra_runs():
    d = pd.read_csv(ROOT / "data" / "results.csv.gz", dtype={"horse_id": str, "race_id": str},
                    usecols=["race_id", "date", "distance", "surface", "grade", "race_class", "horse_id", "sex_age",
                             "kinryo", "time", "popularity", "finish", "field_size"])
    d = d[d["surface"].isin(["芝", "ダート"])].copy()
    d["date"] = pd.to_datetime(d["date"])
    d["level"] = [level_jra(g, c) for g, c in zip(d["grade"], d["race_class"])]
    d["t"] = d["time"].map(tsec)
    win = d[d["finish"] == 1].groupby("race_id")["t"].min()
    sec = d[d["finish"] == 2].groupby("race_id")["t"].min()
    d["margin"] = d["t"] - d["race_id"].map(win)
    d.loc[d["finish"] == 1, "margin"] = -(d["race_id"].map(sec) - d["race_id"].map(win))
    d["field"] = d["field_size"]
    return d


FEAT_LAG = ["finish", "field", "level", "margin", "popularity", "distance", "dirt", "date"]


def features(lags, tgt):
    """lags: dict 列名 -> (行, 5) 配列（k=1 が前走）。tgt: 出走時の情報（距離・日付・性齢・斤量など）"""
    fr = lags["finish"] / lags["field"]
    ok = ~np.isnan(fr)
    lv = lags["level"]
    mg = np.clip(lags["margin"], -1.0, 4.0)
    perf = lv - 3 * fr
    top3 = np.where(lags["finish"] <= 3, lv, 0.0)
    win = np.where(lags["finish"] == 1, lv, 0.0)
    pr = lags["popularity"] / lags["field"]
    dd = np.abs(lags["distance"] - tgt["distance"].values[:, None]) / 1000
    with np.errstate(all="ignore"):
        f = pd.DataFrame({
            "n_runs": ok.sum(1),
            "fr_mean": np.nanmean(fr, 1), "fr_last": fr[:, 0], "fr_min": np.nanmin(fr, 1),
            "lvl_mean": np.nanmean(np.where(ok, lv, np.nan), 1), "lvl_max": np.nanmax(np.where(ok, lv, np.nan), 1), "lvl_last": lv[:, 0],
            "perf_mean": np.nanmean(perf, 1), "perf_max": np.nanmax(perf, 1), "perf_last": perf[:, 0],
            "top3_lvl_max": np.nanmax(np.where(ok, top3, np.nan), 1), "win_lvl_max": np.nanmax(np.where(ok, win, np.nan), 1),
            "mg_mean": np.nanmean(mg, 1), "mg_last": mg[:, 0], "mg_min": np.nanmin(mg, 1),
            "pr_mean": np.nanmean(pr, 1), "dist_diff": np.nanmean(dd, 1),
            "dirt_share": np.nanmean(np.where(ok, lags["dirt"], np.nan), 1),
            "days_last": np.log1p((tgt["date"].values - lags["date"][:, 0]).astype("timedelta64[D]").astype(float)),
            "age": tgt["age"].values, "female": tgt["female"].values, "kinryo": tgt["kinryo"].values,
        }, index=tgt.index)
    return f


REL = ["perf_mean", "perf_max", "lvl_max", "top3_lvl_max", "mg_mean", "fr_mean", "pr_mean", "lvl_mean", "mg_min"]


def add_rel(f, race):
    for c in REL:
        g = f.groupby(race)[c]
        f[c + "_z"] = (f[c] - g.transform("mean")) / g.transform("std").replace(0, 1)
        f[c + "_rk"] = g.rank(ascending=c in ("mg_mean", "fr_mean", "pr_mean", "mg_min")) / g.transform("size")
    return f


def build_train():
    d = jra_runs().sort_values(["horse_id", "date"]).reset_index(drop=True)
    d["dirt"] = (d["surface"] == "ダート").astype(float)
    d["date64"] = d["date"].values.astype("datetime64[D]")
    g = d.groupby("horse_id")
    lags = {}
    for c in FEAT_LAG:
        src = "date64" if c == "date" else c
        cols = [g[src].shift(k) for k in range(1, 6)]
        lags[c] = np.stack([x.values for x in cols], 1)
    lags["date"] = lags["date"].astype("datetime64[D]")
    for c in FEAT_LAG:
        if c != "date":
            lags[c] = lags[c].astype(float)
    sa = d["sex_age"].astype(str)
    tgt = pd.DataFrame({"distance": d["distance"].astype(float), "date": d["date64"], "age": sa.str.extract(r"(\d+)")[0].astype(float),
                        "female": sa.str.startswith("牝").astype(float), "kinryo": pd.to_numeric(d["kinryo"], errors="coerce")})
    f = features(lags, tgt)
    f["race_id"], f["date"], f["finish"], f["popularity"], f["field"] = d["race_id"], d["date"], d["finish"], d["popularity"], d["field"]
    m = (d["surface"] == "ダート") & (d["distance"] >= 1600) & (d["date"] >= "2023-01-01") & (d["field"] >= 8) & d["finish"].notna()
    f = f[m.values].copy()
    f = f[f.groupby("race_id")["n_runs"].transform("min") >= 1]
    return f


def build_target(prefix_path, date, distance, field):
    H = pd.read_csv(prefix_path + ".csv")
    R = pd.read_csv(prefix_path + "_runs.csv")
    R["level"] = [level_nar(n, t) for n, t in zip(R["race_name"], R["track"])]
    R["dirt"] = (R["surface"] == "ダート").astype(float)
    R["date"] = pd.to_datetime(R["date"]).values.astype("datetime64[D]")
    R.loc[R["finish"] == 1, "margin"] = -R.loc[R["finish"] == 1, "margin"]
    lags = {}
    for c in FEAT_LAG:
        p = R.pivot(index="umaban", columns="k", values=c).reindex(index=H["umaban"], columns=range(1, 6))
        lags[c] = p.values.astype("datetime64[D]") if c == "date" else p.values.astype(float)
    sa = H["sex_age"].astype(str)
    tgt = pd.DataFrame({"distance": float(distance), "date": np.datetime64(date, "D"), "age": sa.str.extract(r"(\d+)")[0].astype(float),
                        "female": sa.str.startswith("牝").astype(float), "kinryo": H["kinryo"].astype(float)}, index=H.index)
    f = features(lags, tgt)
    f["race_id"], f["popularity"], f["field"] = "TARGET", H["popularity"], len(H)
    return H, R, f


LABEL = {1: 3, 2: 2, 3: 2, 4: 1, 5: 1}
PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[3], label_gain=[0, 1, 3, 15], learning_rate=0.03,
              num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, lambda_l2=1.0, lambdarank_truncation_level=5, verbose=-1)


def fit(tr, va, cols, seed):
    def ds(x):
        x = x.sort_values(["race_id"]).reset_index(drop=True)
        y = x["finish"].map(LABEL).fillna(0).astype(int)
        return x, lgb.Dataset(x[cols], y, group=x.groupby("race_id", sort=False).size().values)
    tr, dtr = ds(tr)
    va, dva = ds(va)
    p = dict(PARAMS, seed=seed)
    return lgb.train(p, dtr, 800)  # 回数は main で検証期間の当てはまりから選ぶ


def pl_nll(scale, sc, fin, race):
    tot = 0.0
    for _, idx in race.groupby(race).groups.items():
        s, f = scale * sc[idx], fin[idx]
        order = np.argsort(np.where(np.isnan(f), 99, f))
        rem = list(range(len(s)))
        for pos in order[:3]:
            lse = np.log(np.exp(s[rem] - s[rem].max()).sum()) + s[rem].max()
            tot -= s[pos] - lse
            rem.remove(pos)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--distance", type=int, required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    tr = build_train()
    H, R, tf = build_target(str(ROOT / a.entries), a.date, a.distance, None)
    allf = pd.concat([tr.drop(columns=["date"]), tf], ignore_index=True)
    allf["pop_ratio"] = allf["popularity"] / allf["field"]
    allf = add_rel(allf, allf["race_id"])
    allf["pop_rk"] = allf.groupby("race_id")["popularity"].rank() / allf.groupby("race_id")["popularity"].transform("size")
    trf = allf[allf["race_id"] != "TARGET"].copy()
    trf["date"] = tr["date"].values
    tgt = allf[allf["race_id"] == "TARGET"].copy()
    base = [c for c in allf.columns if c not in ("race_id", "finish", "popularity", "field", "date", "pop_ratio", "pop_rk")]
    va_from = trf["date"].max() - pd.Timedelta(days=180)
    trn, val = trf[trf["date"] < va_from], trf[trf["date"] >= va_from]
    out = {}
    for v, cols in (("nopop", base), ("pop", base + ["pop_ratio", "pop_rk"])):
        # 学習回数と確率に直す倍率を、検証期間の着順（上位3頭）の当てはまりで一緒に決める
        models = [fit(trn, val, cols, s) for s in range(a.seeds)]
        vr = val["race_id"].reset_index(drop=True)
        best = None
        for it in (50, 100, 200, 400, 800):
            vs_k = np.mean([m.predict(val[cols], num_iteration=it) for m in models], 0)
            r = minimize_scalar(lambda x: pl_nll(x, vs_k, val["finish"].values, vr), bounds=(0.05, 20), method="bounded")
            print(f"  {v} iters={it} scale={r.x:.3f} nll={r.fun:.1f}", flush=True)
            if best is None or r.fun < best[0]:
                best = (r.fun, it, r.x, vs_k)
        _, it, sc, vs = best
        vv = val.assign(s=vs)
        top1 = (vv.loc[vv.groupby("race_id")["s"].idxmax(), "finish"] == 1).mean()
        fav = (vv.loc[vv.groupby("race_id")["popularity"].idxmin(), "finish"] == 1).mean()
        # 最終モデル：全期間で、決めた回数だけ学習
        full = []
        for s in range(a.seeds):
            x = trf.sort_values("race_id").reset_index(drop=True)
            dtr = lgb.Dataset(x[cols], x["finish"].map(LABEL).fillna(0).astype(int), group=x.groupby("race_id", sort=False).size().values)
            full.append(lgb.train(dict(PARAMS, seed=s), dtr, it))
        u = sc * np.mean([m.predict(tgt[cols]) for m in full], 0)
        nums = H["umaban"].values
        e = np.exp(u - u.max())
        rows = []
        for i, j, k in itertools.permutations(range(len(u)), 3):
            p = e[i] / e.sum() * e[j] / (e.sum() - e[i]) * e[k] / (e.sum() - e[i] - e[j])
            rows.append((f"{nums[i]}-{nums[j]}-{nums[k]}", p))
        tri = pd.DataFrame(rows, columns=["combo", "prob"]).sort_values("prob", ascending=False).reset_index(drop=True)
        tri.insert(0, "rank", np.arange(1, len(tri) + 1))
        tri.to_csv(REP / f"{a.prefix}trifecta_target_{v}.csv", index=False)
        hz = pd.DataFrame({"馬番": nums, "馬名": H["horse_name"], "所属": H["belong"], "単勝確率": (e / e.sum()).round(4),
                           "単勝オッズ": H["win_odds"], "人気": H["popularity"]}).sort_values("単勝確率", ascending=False)
        hz.to_csv(REP / f"{a.prefix}horses_{v}.csv", index=False)
        out[v] = dict(val_races=int(vv["race_id"].nunique()), val_top1=round(float(top1), 4), fav_top1=round(float(fav), 4),
                      scale=round(float(sc), 3), iters=it)
        print(f"=== {v}: 検証 {out[v]}", flush=True)
        print(hz.to_string(index=False), flush=True)
        imp = pd.Series(full[0].feature_importance("gain"), index=cols).sort_values(ascending=False)
        print(imp.head(8).round(0).to_string(), flush=True)
    json.dump(out, open(REP / f"{a.prefix}nar_model_summary.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
