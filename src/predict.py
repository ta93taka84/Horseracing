"""出走予定馬の CSV から、指定レースの単勝予想（LambdaRank スコア順）を出す。

使い方:
    python src/predict.py entries/arima2026.csv --date 2026-12-27 --course 中山 --distance 2500 \
        --surface 芝 --race-class オープン --grade "GⅠ" --weight-rule 定量 [--cond 良]

entries CSV の列: horse_id, horse_name, kinryo, jockey[, jockey_id, trainer_id, waku, umaban, body_weight,
                  body_weight_diff, popularity]
空欄は欠損として扱う（LightGBM は欠損をそのまま扱える）。popularity があれば「人気あり」モデルも出す。
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import train as T
from features import build, feature_cols

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("entries")
    ap.add_argument("--date", required=True)
    ap.add_argument("--course", required=True)
    ap.add_argument("--distance", type=int, required=True)
    ap.add_argument("--surface", default="芝")
    ap.add_argument("--race-class", default="オープン")
    ap.add_argument("--grade", default="")
    ap.add_argument("--weight-rule", default="定量")
    ap.add_argument("--cond", default="")
    ap.add_argument("--weather", default="")
    ap.add_argument("--train-from", default="2024-01-01", help="学習に使う最初の日付（それ以前は特徴量の材料のみ）")
    ap.add_argument("--gain", default="0,1,3,15", help="label_gain（train.py の比較で選んだもの）")
    a = ap.parse_args()

    raw = pd.read_csv(ROOT / "data" / "results.csv.gz",
                      dtype={"horse_id": str, "trainer_id": str, "race_id": str, "jockey_id": str})
    ent = pd.read_csv(a.entries, dtype={"horse_id": str, "trainer_id": str, "jockey_id": str})
    target_id = "TARGET"
    ent = ent.assign(race_id=target_id, date=a.date, course=a.course, distance=a.distance, surface=a.surface,
                     race_class=a.race_class, grade=a.grade, weight_rule=a.weight_rule, track_cond=a.cond,
                     weather=a.weather, field_size=len(ent), finish=np.nan, blinker=False)
    if "umaban" not in ent or ent["umaban"].isna().all():
        ent["umaban"] = np.arange(1, len(ent) + 1)  # 枠順未確定：並び替え用の仮番号（モデルには欠損で渡す）
        ent["_umaban_tmp"] = True
    for c in ("jockey_id", "trainer_id", "waku", "body_weight", "body_weight_diff", "popularity", "rating"):
        if c not in ent:
            ent[c] = np.nan
    df = build(pd.concat([raw, ent], ignore_index=True))
    tgt = df[df["race_id"] == target_id].copy()
    if "_umaban_tmp" in ent:
        tgt[["umaban", "waku"]] = np.nan

    hist = T.prep(df[df["race_id"] != target_id])
    hist = hist[hist["date"] >= a.train_from]
    out = tgt[["horse_name", "umaban", "kinryo", "jockey", "n_starts", "prev1_finish", "avg5_finish_ratio"]].copy()
    variants = [("人気なし", False)] + ([("人気あり", True)] if tgt["popularity"].notna().any() else [])
    for name, wm in variants:
        cols = feature_cols(df, wm)
        tr, va = T.split_valid(hist)
        scores = []
        for seed in range(5):  # 乱数の違いによるぶれを平均で抑える
            p = dict(T.PARAMS, seed=seed, label_gain=[float(x) for x in a.gain.split(",")])
            m = lgb.train(p, lgb.Dataset(tr[cols], tr["label"], group=T.groups(tr)), 3000,
                          valid_sets=[lgb.Dataset(va[cols], va["label"], group=T.groups(va))],
                          callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
            scores.append(m.predict(tgt[cols], num_iteration=m.best_iteration))
        s = np.mean(scores, axis=0)
        out[f"{name}_score"] = s
        e = np.exp(s - s.max())
        out[f"{name}_勝率目安"] = (e / e.sum()).round(3)  # レース内 softmax（較正前の目安）
        out[f"{name}_順位"] = pd.Series(s, index=out.index).rank(ascending=False).astype(int)
    out = out.sort_values(f"{variants[0][0]}_順位")
    print(out.to_string(index=False))
    rep = ROOT / "reports" / (Path(a.entries).stem + "_prediction.csv")
    rep.parent.mkdir(exist_ok=True)
    out.to_csv(rep, index=False)
    print(f"-> {rep}")


if __name__ == "__main__":
    main()
