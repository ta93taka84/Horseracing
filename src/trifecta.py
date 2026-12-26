"""3連単予想：複数モデル×複数シードのアンサンブル＋着順別 Plackett-Luce（組み合わせの確率）。

流れ（walk-forward、テスト年のデータはモデル選択に使わない）:
  S1: 2024年で学習 → 2025年を予測（out-of-sample）
  S2: 2024〜2025年で学習 → 2026年を予測
  組み合わせ器（各モデル出力の重み・着順ごと）を 2025年の予測で学習 → 2026年で3連単の的中率・回収率を検証
  最終: 2024〜2026年で学習 → 対象レース（entries）を予測。組み合わせ器は 2025+2026年で学習し直す

使い方:
    python src/trifecta.py --entries entries/arima2026.csv --date 2026-12-27 --course 中山 --distance 2500 \
        --grade "GⅠ" --weight-rule 定量 [--seeds 3] [--variant nopop|pop|both]
"""
import argparse
import itertools
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

import train as T
from features import build, feature_cols

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"
TARGET = "TARGET"
MAXN = 18

BASE = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7, lambda_l2=1.0,
            bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
# name: (objective params, label function)
MODELS = {
    "rank_win": (dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1], label_gain=[0, 1, 3, 15],
                      lambdarank_truncation_level=5), lambda f: f.map({1: 3, 2: 2, 3: 2, 4: 1, 5: 1}).fillna(0)),
    "rank_top3": (dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[3], label_gain=[0, 1, 3, 7],
                       lambdarank_truncation_level=5), lambda f: f.map({1: 3, 2: 2, 3: 1}).fillna(0)),
    "bin_win": (dict(objective="binary", metric="binary_logloss"), lambda f: (f == 1).astype(int)),
    "bin_top3": (dict(objective="binary", metric="binary_logloss"), lambda f: (f <= 3).astype(int)),
    "reg_ratio": (dict(objective="regression", metric="l2"), None),  # 着順/頭数（小さいほど良い）
}


# ---------------------------------------------------------------- data
def load(a):
    raw = pd.read_csv(ROOT / "data" / "results.csv.gz",
                      dtype={"horse_id": str, "trainer_id": str, "race_id": str, "jockey_id": str})
    key = (ROOT / "data" / "results.csv.gz").stat().st_mtime, a.entries and Path(a.entries).stat().st_mtime, a.date
    cache = ROOT / "data" / "features_trifecta.pkl"
    if cache.exists():
        k, df = pickle.load(open(cache, "rb"))
        if k == key:
            return df
    parts = [raw]
    if a.entries:
        ent = pd.read_csv(a.entries, dtype={"horse_id": str, "trainer_id": str, "jockey_id": str})
        ent = ent.assign(race_id=TARGET, date=a.date, course=a.course, distance=a.distance, surface=a.surface,
                         race_class=a.race_class, grade=a.grade, weight_rule=a.weight_rule, track_cond=a.cond,
                         weather=a.weather, field_size=len(ent), finish=np.nan, blinker=False)
        for c in ("body_weight", "body_weight_diff", "popularity", "rating"):
            if c not in ent:
                ent[c] = np.nan
        parts.append(ent)
    df = build(pd.concat(parts, ignore_index=True))
    pickle.dump((key, df), open(cache, "wb"))
    return df


def label_for(name, d):
    fn = MODELS[name][1]
    return (-d["finish_ratio"]) if fn is None else fn(d["finish"])


# ---------------------------------------------------------------- models
def fit_predict(name, cols, train, preds, seed):
    params = dict(BASE, **MODELS[name][0], seed=seed)
    tr, va = T.split_valid(train)
    is_rank = params["objective"] == "lambdarank"
    dtr = lgb.Dataset(tr[cols], label_for(name, tr), group=T.groups(tr) if is_rank else None)
    dva = lgb.Dataset(va[cols], label_for(name, va), group=T.groups(va) if is_rank else None)
    m = lgb.train(params, dtr, 3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(200, first_metric_only=True, verbose=False)])
    out = []
    for p in preds:
        s = m.predict(p[cols], num_iteration=m.best_iteration, raw_score=True)
        out.append(s)
    return out, m.best_iteration


def stage_scores(df, cols, train_mask, pred_frames, seeds, tag):
    """各モデル×シードで学習し、pred_frames それぞれについて (モデル数, 行数) のスコアを返す（シード平均）。"""
    train = df[train_mask]
    res = [np.zeros((len(MODELS), len(p))) for p in pred_frames]
    iters = {}
    for mi, name in enumerate(MODELS):
        for seed in range(seeds):
            outs, it = fit_predict(name, cols, train, pred_frames, seed)
            for r, s in zip(res, outs):
                r[mi] += s / seeds
            iters.setdefault(name, []).append(it)
        print(f"  [{tag}] {name}: iters={iters[name]}", flush=True)
    return res


# ---------------------------------------------------------------- combiner (着順別 Plackett-Luce)
def to_tensor(frame, scores):
    """レースごとに (R, MAXN, M) の z-score 化した特徴、マスク、着順インデックスを作る。"""
    frame = frame.reset_index(drop=True)
    races = frame["race_id"].values
    order = np.argsort(races, kind="stable")
    uniq, start = np.unique(races[order], return_index=True)
    R, M = len(uniq), scores.shape[0]
    X = np.zeros((R, MAXN, M))
    mask = np.zeros((R, MAXN), bool)
    idx = np.full((R, MAXN), -1)
    bounds = list(start) + [len(order)]
    for r in range(R):
        rows = order[bounds[r]:bounds[r + 1]][:MAXN]
        s = scores[:, rows].T
        sd = s.std(0)
        X[r, :len(rows)] = (s - s.mean(0)) / np.where(sd > 0, sd, 1)
        mask[r, :len(rows)] = True
        idx[r, :len(rows)] = rows
    return uniq, X, mask, idx


def finish_pos(frame, idx):
    f = frame["finish"].values
    R = idx.shape[0]
    pos = np.full((R, 3), -1)
    for r in range(R):
        valid = idx[r] >= 0
        fin = np.where(valid, f[np.maximum(idx[r], 0)], np.nan)
        for k in range(3):
            w = np.where(fin == k + 1)[0]
            if len(w) == 1:
                pos[r, k] = w[0]
    return pos


def utilities(w, X):
    M = X.shape[2]
    W = w.reshape(3, M)
    return np.einsum("rnm,km->krn", X, W)  # (3, R, N)


def neg_loglik(w, X, mask, pos, l2=1e-3):
    U = utilities(w, X)
    ok = (pos >= 0).all(1)
    U, m, p = U[:, ok], mask[ok], pos[ok]
    R = np.arange(len(p))
    ll = 0.0
    excl = ~m
    for k in range(3):
        u = np.where(excl, -np.inf, U[k])
        ll += (u[R, p[:, k]] - logsumexp(u, axis=1)).sum()
        excl = excl.copy()
        excl[R, p[:, k]] = True
    return -ll / len(p) + l2 * (w ** 2).sum()


def fit_combiner(X, mask, pos):
    M = X.shape[2]
    w0 = np.tile(np.r_[1.0, np.zeros(M - 1)], 3)
    r = minimize(neg_loglik, w0, args=(X, mask, pos), method="L-BFGS-B")
    return r.x, r.fun


def trifecta_table(u, n):
    """1レースの (3, n) 効用から、全順列の確率を降順で返す [(i,j,k,p), ...]（0始まりのインデックス）。"""
    e = np.exp(u - u.max(1, keepdims=True))
    out = []
    for i, j, k in itertools.permutations(range(n), 3):
        p1 = e[0, i] / e[0].sum()
        p2 = e[1, j] / (e[1].sum() - e[1, i])
        p3 = e[2, k] / (e[2].sum() - e[2, i] - e[2, j])
        out.append((i, j, k, p1 * p2 * p3))
    out.sort(key=lambda t: -t[3])
    return out


def evaluate(w, frame, X, mask, idx, pos, uniq, payouts, Ns=(1, 5, 10, 15, 20, 30, 50, 100)):
    U = utilities(w, X)
    umaban = frame["umaban"].values
    hits = {n: 0 for n in Ns}
    ret = {n: 0.0 for n in Ns}
    ranks = []
    n_eval = 0
    for r in range(len(uniq)):
        if (pos[r] < 0).any():
            continue
        n = mask[r].sum()
        tab = trifecta_table(U[:, r, :n], n)
        actual = tuple(pos[r])
        rank = next(q for q, t in enumerate(tab) if t[:3] == actual) + 1
        ranks.append(rank)
        n_eval += 1
        pay = payouts.get(uniq[r], 0)
        for N in Ns:
            if rank <= N:
                hits[N] += 1
                ret[N] += pay
    rows = [dict(N=N, races=n_eval, hit_rate=round(hits[N] / n_eval, 4),
                 recovery=round(ret[N] / (100 * N * n_eval), 3)) for N in Ns]
    return pd.DataFrame(rows), np.array(ranks)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries")
    ap.add_argument("--date", default="2026-12-27")
    ap.add_argument("--course", default="中山")
    ap.add_argument("--distance", type=int, default=2500)
    ap.add_argument("--surface", default="芝")
    ap.add_argument("--race-class", default="オープン")
    ap.add_argument("--grade", default="GⅠ")
    ap.add_argument("--weight-rule", default="定量")
    ap.add_argument("--cond", default="")
    ap.add_argument("--weather", default="")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--variant", default="both", choices=["nopop", "pop", "both"])
    ap.add_argument("--skip-backtest", action="store_true")
    ap.add_argument("--prefix", default="", help="予想出力ファイル名の頭に付ける文字（例: hopeful2026_）")
    a = ap.parse_args()

    df = load(a)
    tgt = df[df["race_id"] == TARGET].copy()
    hist = T.prep(df[df["race_id"] != TARGET])
    hist = hist[hist["date"] >= "2024-01-01"].reset_index(drop=True)
    y = hist["date"].dt.year
    tri = pd.read_csv(ROOT / "data" / "trifecta.csv", dtype={"race_id": str})
    # 同着の組み合わせは除外（評価対象は1組み合わせのレースのみ）
    tri = tri[~tri["race_id"].duplicated(keep=False)]
    payouts = dict(zip(tri["race_id"], tri["payout"]))
    REP.mkdir(exist_ok=True)
    variants = ["nopop", "pop"] if a.variant == "both" else [a.variant]
    summary = {}
    for v in variants:
        cols = feature_cols(hist, v == "pop")
        print(f"=== variant={v} features={len(cols)}", flush=True)
        f25, f26 = hist[y == 2025].reset_index(drop=True), hist[y == 2026].reset_index(drop=True)
        if not a.skip_backtest:
            (s25,) = stage_scores(hist, cols, (y == 2024).values, [f25], a.seeds, f"{v} S1")
            (s26,) = stage_scores(hist, cols, (y <= 2025).values, [f26], a.seeds, f"{v} S2")
            u25, X25, m25, i25 = to_tensor(f25, s25)
            u26, X26, m26, i26 = to_tensor(f26, s26)
            p25, p26 = finish_pos(f25, i25), finish_pos(f26, i26)
            w, nll = fit_combiner(X25, m25, p25)
            print(f"  combiner(2025) nll={nll:.4f} w={np.round(w, 3).tolist()}", flush=True)
            ev, ranks = evaluate(w, f26, X26, m26, i26, p26, u26, payouts)
            print(ev.to_string(index=False), flush=True)
            ev.to_csv(REP / f"trifecta_backtest_{v}.csv", index=False)
            summary[v] = dict(w_2025=w.tolist(), median_rank=float(np.median(ranks)))
            # 最終用の組み合わせ器：2025+2026
            Xall = np.concatenate([X25, X26]); mall = np.concatenate([m25, m26]); pall = np.concatenate([p25, p26])
            w_final, _ = fit_combiner(Xall, mall, pall)
            summary[v]["w_final"] = w_final.tolist()
            json.dump(summary, open(REP / "trifecta_summary.json", "w"), indent=1)
        else:
            w_final = np.array(json.load(open(REP / "trifecta_summary.json"))[v]["w_final"])
        if tgt.empty or (v == "pop" and tgt["popularity"].isna().all()):
            continue
        tframe = tgt.reset_index(drop=True)
        (st,) = stage_scores(hist, cols, np.ones(len(hist), bool), [tframe], a.seeds, f"{v} FINAL")
        _, Xt, mt, it = to_tensor(tframe, st)
        U = utilities(w_final, Xt)[:, 0, :mt[0].sum()]
        rows = it[0][:mt[0].sum()]
        names, nums = tframe["horse_name"].values[rows], tframe["umaban"].values[rows]
        tab = trifecta_table(U, len(rows))
        out = pd.DataFrame([dict(rank=q + 1, combo=f"{int(nums[i])}-{int(nums[j])}-{int(nums[k])}",
                                 names=f"{names[i]}→{names[j]}→{names[k]}", prob=round(p, 5))
                            for q, (i, j, k, p) in enumerate(tab)])
        out.to_csv(REP / f"{a.prefix}trifecta_target_{v}.csv", index=False)
        e = np.exp(U - U.max(1, keepdims=True)); P = e / e.sum(1, keepdims=True)
        horse = pd.DataFrame({"馬番": nums, "馬名": names, "1着効用": U[0].round(3), "2着効用": U[1].round(3),
                              "3着効用": U[2].round(3), "単勝確率(PL)": P[0].round(3)}).sort_values("1着効用", ascending=False)
        horse.to_csv(REP / f"{a.prefix}trifecta_target_horses_{v}.csv", index=False)
        print(horse.to_string(index=False))
        print(out.head(30).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
