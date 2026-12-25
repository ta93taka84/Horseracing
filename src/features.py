"""data/results.csv.gz から学習用の特徴量を作る（リーク防止：過去走・前日までの集計のみ）。

当日の結果項目（着順・タイム・着差・通過順・上がり3F・人気）は、過去走（shift済み）の材料にしか使わない。
例外：popularity は「人気あり」モデル専用の列 `popularity` としてだけ残す（features.MARKET_COLS）。
"""
import re

import numpy as np
import pandas as pd

PRIOR_M = 20  # 騎手・調教師勝率のベイズ平滑化の強さ

# 当日に発走前から分かる列
PRE_RACE_COLS = ["waku", "umaban", "kinryo", "body_weight", "body_weight_diff", "age", "sex_code",
                 "field_size", "distance", "surface_code", "course_code", "cond_code", "weather_code",
                 "class_code", "allowance", "blinker_i", "is_handicap"]
MARKET_COLS = ["popularity", "pop_ratio"]


def time_to_sec(s):
    if not isinstance(s, str) or ":" not in s:
        return np.nan
    m, sec = s.split(":")
    try:
        return int(m) * 60 + float(sec)
    except ValueError:
        return np.nan


CLASS_ORDER = {"新馬": 0, "未勝利": 1, "1勝クラス": 2, "2勝クラス": 3, "3勝クラス": 4, "オープン": 5}


def class_code(row):
    g = str(row["grade"])
    if "G" in g or "Ｇ" in g:
        return 6 + ("Ⅰ" in g) * 2 + ("Ⅱ" in g) * 1
    return CLASS_ORDER.get(str(row["race_class"]), np.nan)


def build(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "race_id", "umaban"]).reset_index(drop=True)

    # ---- 当日（発走前）に分かる項目 ----
    df["age"] = pd.to_numeric(df["sex_age"].str.extract(r"(\d+)")[0], errors="coerce")
    df["sex_code"] = df["sex_age"].str.extract(r"^(\D+)")[0].map({"牡": 0, "牝": 1, "せん": 2})
    df["surface_code"] = df["surface"].map({"芝": 0, "ダート": 1, "障害": 2})
    df["course_code"] = df["course"].astype("category").cat.codes
    df["cond_code"] = df["track_cond"].map({"良": 0, "稍重": 1, "重": 2, "不良": 3})
    df["weather_code"] = df["weather"].astype("category").cat.codes
    df["class_code"] = df.apply(class_code, axis=1)
    mark = df["jockey"].fillna("").str.extract(r"^([▲△☆★◇]?)")[0]
    df["allowance"] = mark.map({"": 0, "◇": 1, "☆": 1, "△": 2, "▲": 3, "★": 4}).fillna(0)
    df["jockey_key"] = df["jockey_id"].astype(str).where(df["jockey_id"].notna(),
                                                         df["jockey"].str.replace(r"^[▲△☆★◇]\s*", "", regex=True))
    df["blinker_i"] = df["blinker"].astype(str).eq("True").astype(int)
    df["is_handicap"] = df["weight_rule"].eq("ハンデ").astype(int)
    df["pop_ratio"] = df["popularity"] / df["field_size"]

    # ---- 当日の結果（過去走の材料のみ） ----
    df["time_sec"] = df["time"].map(time_to_sec)
    df["win"] = (df["finish"] == 1).astype(int)
    df["finish_ratio"] = df["finish"] / df["field_size"]
    g = df.groupby("race_id")
    df["time_behind"] = df["time_sec"] - g["time_sec"].transform("min")
    df["l3f_rank_ratio"] = g["last3f"].rank(method="min") / df["field_size"]
    first_corner = pd.to_numeric(df["corner"].fillna("").str.split().str[0], errors="coerce")
    df["corner1_ratio"] = first_corner / df["field_size"]

    # ---- 馬の過去走（shift(1)） ----
    h = df.groupby("horse_id", sort=False)
    for k in (1, 2, 3):
        df[f"prev{k}_finish"] = h["finish"].shift(k)
        df[f"prev{k}_finish_ratio"] = h["finish_ratio"].shift(k)
    df["prev1_time_behind"] = h["time_behind"].shift(1)
    df["prev1_l3f_rank_ratio"] = h["l3f_rank_ratio"].shift(1)
    df["prev1_popularity"] = h["popularity"].shift(1)
    df["prev1_distance"] = h["distance"].shift(1)
    df["prev1_class"] = h["class_code"].shift(1)
    df["prev1_surface"] = h["surface_code"].shift(1)
    df["prev1_jockey"] = h["jockey_key"].shift(1)
    df["days_since"] = (df["date"] - h["date"].shift(1)).dt.days
    for col, w in [("finish_ratio", 5), ("time_behind", 5), ("l3f_rank_ratio", 5), ("corner1_ratio", 5)]:
        df[f"avg{w}_{col}"] = h[col].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
    df["n_starts"] = h.cumcount()
    df["n_wins"] = h["win"].transform(lambda s: s.shift(1).fillna(0).cumsum())
    df["win_rate_h"] = df["n_wins"] / df["n_starts"].replace(0, np.nan)
    df["dist_change"] = df["distance"] - df["prev1_distance"]
    df["class_change"] = df["class_code"] - df["prev1_class"]
    df["surface_change"] = (df["surface_code"] != df["prev1_surface"]).astype(float).where(df["prev1_surface"].notna())
    df["jockey_change"] = (df["jockey_key"] != df["prev1_jockey"]).astype(float).where(df["prev1_jockey"].notna())
    df["bw_vs_avg"] = df["body_weight"] - h["body_weight"].transform(lambda s: s.shift(1).expanding().mean())
    df["kinryo_change"] = df["kinryo"] - h["kinryo"].shift(1)

    # ---- 条件別の過去成績（同じ条件の過去走だけで集計、shift(1)） ----
    band = pd.cut(df["distance"], [0, 1400, 1800, 2200, 9999], labels=["S", "M", "I", "L"]).astype(str)
    df["_dist_key"] = df["surface"].astype(str) + band
    df["_course_key"] = df["course"].astype(str) + df["surface"].astype(str)
    df["_long"] = (df["distance"] >= 2200).astype(int)
    for name, key in [("dist", "_dist_key"), ("course", "_course_key"), ("surf", "surface"), ("long", "_long")]:
        gk = df.groupby(["horse_id", key], sort=False)
        df[f"{name}_n"] = gk.cumcount()
        df[f"{name}_avg_finish_ratio"] = gk["finish_ratio"].transform(lambda s: s.shift(1).expanding().mean())
        df[f"{name}_win_rate"] = gk["win"].transform(lambda s: s.shift(1).expanding().mean())
    df["best_finish_ratio_graded"] = (df["finish_ratio"].where(df["class_code"] >= 6)
                                  .groupby(df["horse_id"]).transform(lambda s: s.shift(1).expanding().min()))
    df = df.drop(columns=["_dist_key", "_course_key", "_long"])

    # ---- 騎手・調教師の勝率（日単位で集計し1日ずらす＋平滑化） ----
    prior = df["win"].mean()
    for key in ("jockey_key", "trainer_id"):
        daily = df.groupby([key, "date"]).agg(w=("win", "sum"), n=("win", "size")).reset_index()
        daily = daily.sort_values([key, "date"])
        daily["cw"] = daily.groupby(key)["w"].cumsum() - daily["w"]  # 前日まで
        daily["cn"] = daily.groupby(key)["n"].cumsum() - daily["n"]
        daily[f"{key}_wr"] = (daily["cw"] + PRIOR_M * prior) / (daily["cn"] + PRIOR_M)
        daily[f"{key}_n"] = daily["cn"]
        df = df.merge(daily[[key, "date", f"{key}_wr", f"{key}_n"]], on=[key, "date"], how="left")

    # ---- レース内の相対化 ----
    rel = ["avg5_finish_ratio", "avg5_time_behind", "avg5_l3f_rank_ratio", "avg5_corner1_ratio",
           "prev1_finish_ratio", "jockey_key_wr", "trainer_id_wr", "kinryo", "win_rate_h", "body_weight",
           "dist_avg_finish_ratio", "course_avg_finish_ratio", "best_finish_ratio_graded"]
    g = df.groupby("race_id")
    for c in rel:
        mu, sd = g[c].transform("mean"), g[c].transform("std")
        df[f"{c}_z"] = (df[c] - mu) / sd.replace(0, np.nan)
        df[f"{c}_rk"] = g[c].rank(pct=True)
    df["n_front_runners"] = g["avg5_corner1_ratio"].transform(lambda s: (s < 0.25).sum())
    return df


PAST_COLS = ["prev1_finish", "prev2_finish", "prev3_finish", "prev1_finish_ratio", "prev2_finish_ratio",
             "prev3_finish_ratio", "prev1_time_behind", "prev1_l3f_rank_ratio", "prev1_popularity", "days_since",
             "avg5_finish_ratio", "avg5_time_behind", "avg5_l3f_rank_ratio", "avg5_corner1_ratio", "n_starts",
             "n_wins", "win_rate_h", "dist_change", "class_change", "surface_change", "jockey_change", "bw_vs_avg",
             "jockey_key_wr", "jockey_key_n", "trainer_id_wr", "trainer_id_n", "n_front_runners", "kinryo_change",
             "dist_n", "dist_avg_finish_ratio", "dist_win_rate", "course_n", "course_avg_finish_ratio", "course_win_rate",
             "surf_n", "surf_avg_finish_ratio", "surf_win_rate", "long_n", "long_avg_finish_ratio", "long_win_rate",
             "best_finish_ratio_graded"]


def feature_cols(df, with_market: bool):
    rel = [c for c in df.columns if c.endswith("_z") or c.endswith("_rk")]
    cols = PRE_RACE_COLS + PAST_COLS + rel
    return cols + MARKET_COLS if with_market else cols
