"""地方競馬情報サイトの3連単オッズ（人気順の表）を combo,odds の CSV にする。

    python src/nar_odds.py --date 2026/12/29 --baba 20 --race 9 --out data/tokyodaishoten2026_trifecta_odds.csv
"""
import argparse
import re
import urllib.request

import pandas as pd
from bs4 import BeautifulSoup

URL = "https://www.keiba.go.jp/KeibaWeb/TodayRaceInfo/Odds3LenTan?k_raceDate={d}&k_raceNo={r}&k_babaCode={b}"

ap = argparse.ArgumentParser()
for k in ("--date", "--baba", "--race", "--out"):
    ap.add_argument(k, required=True)
a = ap.parse_args()
html = urllib.request.urlopen(urllib.request.Request(URL.format(d=a.date.replace("/", "%2F"), r=a.race, b=a.baba),
                                                     headers={"User-Agent": "Mozilla/5.0"}), timeout=90).read().decode("utf-8", "replace")
rows = []
for t in BeautifulSoup(html, "lxml").select("table.odd_ranking_table"):
    for tr in t.select("tr"):
        td = [x.get_text(strip=True) for x in tr.find_all("td")]
        if len(td) >= 2 and re.fullmatch(r"\d+-\d+-\d+", td[0]) and re.fullmatch(r"[\d,.]+", td[1]):
            rows.append((td[0], float(td[1].replace(",", ""))))
df = pd.DataFrame(rows, columns=["combo", "odds"]).drop_duplicates("combo")
df = df[df["odds"] > 0]  # 票が入っていない組み合わせ（0.0）は除く
df.to_csv(a.out, index=False)
print(len(df), "通り →", a.out, " 暗黙確率の合計", round((1 / df["odds"]).sum(), 3))
