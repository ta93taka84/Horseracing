"""有馬記念の3連単買い目：モデルの確率順（trifecta_target_{v}.csv）を、過去傾向の条件で絞って20点を選ぶ。

条件（umanity「有馬記念データ分析」2013年以降の傾向。確率は変えず、組み合わせを外すだけ）:
  除外1: 近2走とも6着以下の馬を含む組み合わせ
  除外2: 6歳以上で、過去の有馬記念で5着以内の経験がない馬を含む組み合わせ
  除外3: 3歳で、G1連対もG1での1番人気もない馬を含む組み合わせ
  除外4: 7番人気以下が2頭以上入る組み合わせ（entries に popularity があるときのみ）
買い目: 条件を通った組み合わせの確率上位15点 ＋ 穴5点
  穴: 16位以下から、モデル上位5頭以外の馬を1頭以上含み、1着が馬番11番以内の組み合わせ。
      3連単オッズ（--odds CSV: combo,odds）があれば「確率×オッズ（期待値）」の高い順、なければ確率の高い順。

使い方:
    python src/arima_tickets.py --variant nopop [--odds data/arima2026_trifecta_odds.csv]
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"


def horse_flags(entries):
    d = pd.read_csv(ROOT / "data" / "results.csv.gz", dtype={"horse_id": str})
    d["date"] = pd.to_datetime(d["date"])
    rows = []
    for _, r in entries.iterrows():
        h = d[d["horse_id"] == r["horse_id"]].sort_values("date")
        last2 = h["finish"].tail(2)
        g1 = h[h["grade"].astype(str).str.contains("Ⅰ")]
        arima = h[h["race_name"].astype(str).str.contains("有馬記念")]
        age = int(str(r["sex_age"])[-1]) if str(r["sex_age"])[-1].isdigit() else None
        reasons = []
        if len(last2) == 2 and (last2 >= 6).all():
            reasons.append("近2走とも6着以下")
        if age and age >= 6 and not (arima["finish"] <= 5).any():
            reasons.append("6歳以上で有馬記念5着以内の経験なし")
        if age == 3 and not ((g1["finish"] <= 2).any() or (g1["popularity"] == 1).any()):
            reasons.append("3歳でG1連対・G1の1番人気なし")
        rows.append(dict(umaban=int(r["umaban"]), horse_name=r["horse_name"], excluded=bool(reasons),
                         reason="、".join(reasons), popularity=r.get("popularity")))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="nopop")
    ap.add_argument("--entries", default="entries/arima2026.csv")
    ap.add_argument("--odds")
    ap.add_argument("--main", type=int, default=15)
    ap.add_argument("--longshot", type=int, default=5)
    ap.add_argument("--max-rank", type=int, default=0, help="穴の候補をモデル順位この位以内に限る（0=制限なし）")
    ap.add_argument("--prefix", default="", help="trifecta.py の --prefix と同じもの")
    ap.add_argument("--no-horse-filters", action="store_true", help="有馬記念用の馬の除外条件を使わない（人気の条件は使う）")
    a = ap.parse_args()

    ent = pd.read_csv(ROOT / a.entries, dtype={"horse_id": str})
    flags = horse_flags(ent)
    excl = set() if a.no_horse_filters else set(flags.loc[flags["excluded"], "umaban"])
    pop = dict(zip(flags["umaban"], flags["popularity"])) if "popularity" in ent else {}

    tab = pd.read_csv(REP / f"{a.prefix}trifecta_target_{a.variant}.csv")
    nums = tab["combo"].str.split("-", expand=True).astype(int)
    tab[["n1", "n2", "n3"]] = nums
    tab["drop"] = ""
    tab.loc[nums.isin(excl).any(axis=1), "drop"] = "除外馬を含む"
    if pop and pd.notna(list(pop.values())).all():
        n_low = nums.apply(lambda s: s.map(pop)).ge(7).sum(axis=1)
        tab.loc[(tab["drop"] == "") & (n_low >= 2), "drop"] = "7番人気以下が2頭以上"
    ok = tab[tab["drop"] == ""].reset_index(drop=True)

    main_t = ok.head(a.main).assign(区分="本線")
    horses = pd.read_csv(REP / f"{a.prefix}trifecta_target_horses_{a.variant}.csv")
    top5 = set(horses["馬番"].head(5))
    cand = ok.iloc[a.main:].copy()
    if a.max_rank:
        cand = cand[cand["rank"] <= a.max_rank]
    cand = cand[cand[["n1", "n2", "n3"]].apply(lambda s: not set(s) <= top5, axis=1) & ((cand["n1"] <= 11) | a.no_horse_filters)]
    if a.odds:
        odds = pd.read_csv(a.odds, dtype={"combo": str})
        cand = cand.merge(odds, on="combo", how="left")
        cand["期待値"] = cand["prob"] * cand["odds"]
        cand = cand.sort_values("期待値", ascending=False)
    long_t = cand.head(a.longshot).assign(区分="穴")
    out = pd.concat([main_t, long_t], ignore_index=True)
    if a.odds:  # 本線にもオッズと期待値を付ける
        out = out.drop(columns=["odds", "期待値"], errors="ignore").merge(odds, on="combo", how="left")
        out["期待値"] = out["prob"] * out["odds"]
    out["合計確率"] = out["prob"].sum()
    cols = ["区分", "rank", "combo", "names", "prob"] + (["odds", "期待値"] if a.odds else [])
    out[cols].to_csv(REP / f"{a.prefix or 'arima2026_'}tickets_{a.variant}.csv", index=False)
    flags.to_csv(REP / f"{a.prefix or 'arima2026_'}horse_flags.csv", index=False)

    print("除外した馬:")
    print(flags[flags["excluded"]][["umaban", "horse_name", "reason"]].to_string(index=False))
    print(f"\n除外前の上位20点の合計確率: {tab['prob'].head(20).sum():.3f}")
    print(f"買い目20点の合計確率（モデル上の的中確率）: {out['prob'].sum():.3f}\n")
    print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
