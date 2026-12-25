"""LightGBM LambdaRank で単勝予想。年単位 walk-forward で「人気なし／人気あり」を比較する。

使い方:
    python src/train.py --test-years 2024 2025 2026

各テスト年 Y について：Y-1 年末までを学習（うち最後の約10%の日付を early stopping 用の検証）、Y 年をテスト。
評価指標：hit@1（予測1位の馬が1着になったレースの割合）。比較基準は単勝1番人気。
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import build, feature_cols

ROOT = Path(__file__).resolve().parent.parent
LABEL = {1: 3, 2: 2, 3: 2, 4: 1, 5: 1}  # 1着を重くする
PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 3], label_gain=[0, 1, 3, 15],
              learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7, lambda_l2=1.0,
              bagging_fraction=0.8, bagging_freq=1, lambdarank_truncation_level=5, verbose=-1, seed=0)


def prep(df):
    df = df[df["finish"].notna()].copy()  # 取消・除外・中止を除く
    df = df[df["surface_code"] != 2]  # 障害戦は除外
    df["label"] = df["finish"].map(LABEL).fillna(0).astype(int)
    return df.sort_values(["date", "race_id"]).reset_index(drop=True)


def groups(d):
    s = d.groupby("race_id", sort=False).size()
    assert s.sum() == len(d)
    return s.values


def hit_at_1(d, score):
    d = d.assign(score=score)
    top = d.loc[d.groupby("race_id")["score"].idxmax()]
    return float((top["finish"] == 1).mean()), len(top)


VALID_DAYS = 180  # early stopping 用：学習期間の直近180日


def split_valid(train):
    cut = train["date"].max() - pd.Timedelta(days=VALID_DAYS)
    return train[train["date"] <= cut], train[train["date"] > cut]


def run(df, cols, test_year, params=PARAMS):
    train = df[df["date"].dt.year < test_year]
    test = df[df["date"].dt.year == test_year]
    tr, va = split_valid(train)
    dtr = lgb.Dataset(tr[cols], tr["label"], group=groups(tr))
    dva = lgb.Dataset(va[cols], va["label"], group=groups(va))
    m = lgb.train(params, dtr, 3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(200, first_metric_only=True, verbose=False)])
    hit, n = hit_at_1(test, m.predict(test[cols], num_iteration=m.best_iteration))
    imp = pd.Series(m.feature_importance("gain"), index=cols).sort_values(ascending=False)
    return hit, n, m.best_iteration, imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-years", type=int, nargs="+", default=[2024, 2025, 2026])
    ap.add_argument("--min-history-year", type=int, default=2023, help="これより前の年は特徴量の助走期間として学習から除く")
    ap.add_argument("--gains", nargs="+", default=["0,1,3,15"],
                    help="label_gain の候補（ラベル0..3の重み）。複数指定で比較")
    a = ap.parse_args()

    raw = pd.read_csv(ROOT / "data" / "results.csv.gz", dtype={"horse_id": str, "trainer_id": str, "race_id": str})
    df = prep(build(raw))
    df = df[df["date"].dt.year >= a.min_history_year]

    results = []
    for y in a.test_years:
        test = df[df["date"].dt.year == y]
        if test.empty or df[df["date"].dt.year < y].empty:
            continue
        base, n = hit_at_1(test, -test["popularity"].fillna(99))
        row = {"year": y, "races": n, "1番人気": round(base, 4)}
        for gain in a.gains:
            params = dict(PARAMS, label_gain=[float(x) for x in gain.split(",")])
            r = dict(row, gain=gain)
            for name, wm in [("人気なし", False), ("人気あり", True)]:
                hit, _, it, imp = run(df, feature_cols(df, wm), y, params)
                r[name] = round(hit, 4)
                r[f"{name}_iter"] = it
                print(f"[{y} {gain} {name}] top features:", ", ".join(imp.index[:10]), flush=True)
            results.append(r)
            print(r, flush=True)
    out = pd.DataFrame(results)
    print(out.to_string(index=False))
    (ROOT / "reports").mkdir(exist_ok=True)
    out.to_csv(ROOT / "reports" / "walkforward.csv", index=False)
    json.dump(PARAMS, open(ROOT / "reports" / "params.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
