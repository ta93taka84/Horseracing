"""JRA公式のオッズページから単勝オッズ・人気と3連単オッズを取得する。

    python src/fetch_odds.py --tan pw151ouS306202605081120261227Z/76 --tri pw158ouS306202605081120261227Z/12 \
        --entries entries/arima2026.csv --out data/arima2026_trifecta_odds.csv
単勝オッズから人気（popularity）を付けた entries を <entries>_odds.csv として書き出す。
"""
import argparse
import datetime as dt
import re
import urllib.parse
import urllib.request

import pandas as pd
from bs4 import BeautifulSoup

URL = "https://www.jra.go.jp/JRADB/accessO.html"


def get(cname):
    req = urllib.request.Request(URL, data=urllib.parse.urlencode({"cname": cname}).encode(),
                                 headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("cp932", errors="replace")


def stamp(html):
    m = re.search(r"(\d+)時(\d+)分現在", html)
    return f"{m.group(1)}:{m.group(2)}" if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tan", required=True)
    ap.add_argument("--tri", required=True)
    ap.add_argument("--entries", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    html = get(a.tan)
    s = BeautifulSoup(html, "lxml")
    rows = []
    for tr in s.select("tr"):
        t, um = tr.select_one("td.odds_tan"), tr.select_one("td.num")
        if t and um and um.get_text(strip=True).isdigit():
            try:
                rows.append((int(um.get_text(strip=True)), float(t.get_text(strip=True))))
            except ValueError:  # 取消など
                pass
    tan = pd.DataFrame(rows, columns=["umaban", "win_odds"])
    tan["popularity"] = tan["win_odds"].rank(method="min").astype(int)
    ent = pd.read_csv(a.entries, dtype=str)
    ent["umaban"] = ent["umaban"].astype(int)
    ent = ent.drop(columns=[c for c in ("win_odds", "popularity") if c in ent]).merge(tan, on="umaban", how="left")
    eout = a.entries.replace(".csv", "_odds.csv")
    ent.to_csv(eout, index=False)

    html3 = get(a.tri)
    s3 = BeautifulSoup(html3, "lxml")
    tri = []
    for li in s3.select("ul.tan3_list > li"):
        nums = [d.get_text(strip=True) for d in li.select("div.p_line div.num")]
        if len(nums) < 2:
            continue
        for tr in li.select("table.tan3 tr"):
            th, td = tr.select_one("th"), tr.select_one("td")
            txt = td.get_text(strip=True).replace(",", "") if td else ""
            if th and re.fullmatch(r"[\d.]+", txt):
                tri.append((f"{nums[0]}-{nums[1]}-{th.get_text(strip=True)}", float(txt)))
    pd.DataFrame(tri, columns=["combo", "odds"]).to_csv(a.out, index=False)
    print(f"単勝 {len(tan)}頭（{stamp(html)}現在） → {eout}")
    print(f"3連単 {len(tri)}通り（{stamp(html3)}現在） → {a.out}  取得 {dt.datetime.now():%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
