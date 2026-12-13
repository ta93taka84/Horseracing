"""JRA公式サイトのオッズで、指定日のレースを複勝転がしの条件リスト（v3.1）に照らす
使い方:
  python3 scripts/jra_scan.py                  今日のこれから発走する全レースを一覧
  python3 scripts/jra_scan.py 20261219 --all   指定日の全レース（発走済みも含む）
  python3 scripts/jra_scan.py --detail 202606050411   1レースの全馬の表と条件チェック
前提: data/ が前日までの結果で更新済み（python3 scripts/jra_results.py 開始日 終了日）"""
import os, sys, io, json, contextlib, datetime
import pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
import jra, predict
from features import klass

ROOT = os.path.join(os.path.dirname(__file__), "..")
P_MIN, FUKU_LOW_MIN, N_MIN = 0.65, 1.2, 8  # 条件リスト v3.1


def load_race(cname):
    race, rows = jra.parse_odds(jra.post("/JRADB/accessO.html", cname), cname)
    race["klass"] = klass(dict(cond=race["cond"], name=race["name"]))
    e = pd.DataFrame(rows)
    e = e[e.odds.notna()].copy()  # 取消・除外を除く
    e["pop"] = e.odds.rank(method="min").astype(int)
    return race, e


def checks(race, e):
    t = e.iloc[0]
    return [("障害戦ではない", race["surface"] != "障", race["surface"]),
            (f"{N_MIN}頭以上（7頭以下は複勝2着まで）", len(e) >= N_MIN, f"{len(e)}頭"),
            (f"推奨馬の補正後3着内確率 {P_MIN:.0%}以上", t.p_adj >= P_MIN, f"{t.p_adj:.1%}"),
            (f"推奨馬の複勝オッズ下限 {FUKU_LOW_MIN}倍以上", (t.fk_lo or 0) >= FUKU_LOW_MIN, f"{t.fk_lo}〜{t.fk_hi}倍")]


if __name__ == "__main__":
    args = sys.argv[1:]
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9)))
    base = lgb.Booster(model_file=os.path.join(ROOT, "models", "market_base.txt"))
    coef = json.load(open(os.path.join(ROOT, "models", "adjust.json")))["coef"]
    hist = predict.history()
    ymd = next((a for a in args if a.isdigit() and len(a) == 8), now.strftime("%Y%m%d"))
    if "--detail" in args:
        rid = args[args.index("--detail") + 1]
        race, e = load_race(jra.odds_race_links(ymd)[rid])
        e = predict.score(race, e, hist, base, coef, now.strftime("%H:%M"))
        t = e.iloc[0]
        print(f"\n推奨馬: {t.umaban}番 {t.horse}（{t['pop']}番人気）  複勝 {t.fk_lo}〜{t.fk_hi}倍  補正要因: {t['要因'] or 'なし'}")
        cs = checks(race, e)
        for name, ok, val in cs:
            print(f"  {'○' if ok else '×'} {name}: {val}")
        print("  判定:", "条件をすべて満たす" if all(c[1] for c in cs) else "見送り")
        sys.exit()
    show_all = "--all" in args or ymd != now.strftime("%Y%m%d")
    for rid, cname in sorted(jra.odds_race_links(ymd).items(), key=lambda x: x[0]):
        try:
            race, e = load_race(cname)
            if not show_all and race["post"] <= now.strftime("%H:%M"):
                continue
            if race["surface"] == "障":
                print(race["post"], rid, race["place"], race["name"][:20], "障害→対象外", flush=True); continue
            with contextlib.redirect_stdout(io.StringIO()):
                e = predict.score(race, e, hist, base, coef)
            t = e.iloc[0]; ok = all(c[1] for c in checks(race, e))
            print(race["post"], rid, race["place"], race["name"][:24], f"{race['surface']}{race['dist']}", f"{len(e)}頭",
                  f"{t.umaban}番{t.horse}({t['pop']}人気)", f"p={t.p_adj:.1%}", f"単{t.odds}", f"複{t.fk_lo}-{t.fk_hi}",
                  "要因:" + (t["要因"] or "なし"), "★全条件OK" if ok else "見送り", flush=True)
        except Exception as ex:
            print(rid, "ERR", ex, flush=True)
