"""JRA公式の出馬表ページから entries CSV を作る（取消・除外の馬は除く）。

    python src/fetch_entries.py --cname pw01dde0106202605071120261226/A3 --out entries/hopeful2026.csv
"""
import argparse
import re
import urllib.parse
import urllib.request

import pandas as pd
from bs4 import BeautifulSoup


def get(cname):
    req = urllib.request.Request("https://www.jra.go.jp/JRADB/accessD.html",
                                 data=urllib.parse.urlencode({"cname": cname}).encode(),
                                 headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("cp932", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cname", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = BeautifulSoup(get(a.cname), "lxml")
    rows = []
    for tr in s.select("table tbody tr"):
        num = tr.select_one("td.num")
        if not num or not num.get_text(strip=True).isdigit():
            continue
        name = tr.select_one("td.horse div.name a")
        hid = re.search(r"pw01dud\d{2}(\d{10})", name.get("href", "")) if name else None
        jk = tr.select_one("td.jockey p.jockey a")
        jid = re.search(r"pw04kmk(\d+)", jk.get("onclick", "")) if jk else None
        tn = tr.select_one("td.horse p.trainer a")
        tid = re.search(r"pw05cmk(\d+)", tn.get("onclick", "")) if tn else None
        waku = tr.select_one("td.waku img")
        wt = tr.select_one("td.jockey p.weight")
        if "取消" in tr.get_text() or "除外" in tr.get_text() or not wt:
            print("除外/取消:", num.get_text(strip=True), name.get_text(strip=True) if name else "")
            continue
        div = tr.select_one("td.horse p.trainer span.division")
        rows.append(dict(
            waku=int(re.search(r"(\d)", waku.get("alt", "")).group(1)) if waku else None,
            umaban=int(num.get_text(strip=True)),
            horse_id="10" + hid.group(1) if hid else "",
            horse_name=name.get_text(strip=True) if name else "",
            sex_age=tr.select_one("td.jockey p.age").get_text(strip=True).split("/")[0],
            kinryo=float(re.sub(r"[^\d.]", "", wt.get_text())),
            jockey=jk.get_text(strip=True) if jk else "", jockey_id=jid.group(1) if jid else "",
            trainer_id=tid.group(1) if tid else "",
            trainer=(tn.get_text(strip=True) + " " + div.get_text(strip=True)) if tn else ""))
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
