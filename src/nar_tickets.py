"""地方競馬版の3連単20点（人気あり版・人気なし版・両方の共通買い目を中心にした版）。

    python src/nar_tickets.py --prefix tokyodaishoten2026_ --entries entries/tokyodaishoten2026.csv --odds data/tokyodaishoten2026_trifecta_odds.csv
人気あり版: 確率上位15点 ＋ 穴5点（モデル上位100通りの中で確率×オッズの高い順、上位5頭だけの組み合わせは除く）
人気なし版: 確率上位20点（人気・オッズは使わない）
共通版    : 両方の版に共通の買い目 ＋ 両版の平均確率の高い順で20点まで
混合版    : （人気あり版と人気なし版の平均確率）と（3連単オッズから逆算した確率）を半々で混ぜ、高い順に20点
人気あり版と共通版は「7番人気以下が2頭以上入る組み合わせ」を除く。
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"
ap = argparse.ArgumentParser()
for k in ("--prefix", "--entries", "--odds"):
    ap.add_argument(k, required=True)
a = ap.parse_args()
ent = pd.read_csv(ROOT / a.entries)
pop = dict(zip(ent["umaban"], ent["popularity"]))
odds = pd.read_csv(ROOT / a.odds)
tp = pd.read_csv(REP / f"{a.prefix}trifecta_target_pop.csv")
tn = pd.read_csv(REP / f"{a.prefix}trifecta_target_nopop.csv")
low2 = lambda c: sum(pop[int(x)] >= 7 for x in c.split("-")) >= 2

p = tp[~tp["combo"].map(low2)].merge(odds, on="combo", how="left")
top5 = set(pd.read_csv(REP / f"{a.prefix}horses_pop.csv")["馬番"].head(5))
main = p.head(15).assign(区分="本線")
cand = p.iloc[15:]
cand = cand[(cand["rank"] <= 100) & ~cand["combo"].map(lambda c: {int(x) for x in c.split("-")} <= top5)]
cand = cand.assign(期待値=cand["prob"] * cand["odds"]).sort_values("期待値", ascending=False)
t_pop = pd.concat([main, cand.head(5).assign(区分="穴")])
t_np = tn.head(20).merge(odds, on="combo", how="left").assign(区分="本線")

u = tp.merge(tn, on="combo", suffixes=("_pop", "_np")).merge(odds, on="combo", how="left")
u = u[~u["combo"].map(low2)]
u["平均"] = (u["prob_pop"] + u["prob_np"]) / 2
core = set(t_pop["combo"]) & set(t_np["combo"])
c = u[u["combo"].isin(core)].sort_values("平均", ascending=False).assign(区分="共通")
t_core = pd.concat([c, u[~u["combo"].isin(core)].sort_values("平均", ascending=False).head(20 - len(c)).assign(区分="追加")])

m = u.copy()
m["市場"] = (1 / m["odds"]).fillna(0)
m["市場"] /= (1 / odds["odds"]).sum()  # 合計1にそろえる
m["混合"] = 0.5 * m["平均"] + 0.5 * m["市場"]
t_mix = m.sort_values("混合", ascending=False).head(20).assign(区分="混合")
horse_mix = {}
for c, pv in zip(m["combo"], m["混合"]):
    horse_mix[int(c.split("-")[0])] = horse_mix.get(int(c.split("-")[0]), 0) + pv
print("混合版の勝率:", {k: round(v, 3) for k, v in sorted(horse_mix.items(), key=lambda x: -x[1])[:8]})

for name, t, pc in (("pop", t_pop, "prob"), ("nopop", t_np, "prob"), ("core", t_core, "平均"), ("mix", t_mix, "混合")):
    t.to_csv(REP / f"{a.prefix}tickets_{name}.csv", index=False)
    print(f"=== {name}: モデル確率 {t[pc].sum():.3f}  市場の見込み {(0.72 / t["odds"]).sum():.3f}")
    print(" ".join(f"{r.combo}({r.odds:g})" for r in t.itertuples()))
if "prob_pop" in t_core:
    print("共通版の確率（人気あり / 人気なし）:", round(t_core["prob_pop"].sum(), 3), round(t_core["prob_np"].sum(), 3))
