"""地方競馬情報サイトの出馬表（DebaTable）から、出走馬と過去5走を取り出す。

    python src/nar_entries.py --date 2026/12/29 --baba 20 --race 9 --out entries/tokyodaishoten2026
→ <out>.csv（出走馬）と <out>_runs.csv（過去5走）
"""
import argparse
import re
import unicodedata
import urllib.request

import pandas as pd
from bs4 import BeautifulSoup

URL = "https://www.keiba.go.jp/KeibaWeb/TodayRaceInfo/DebaTable?k_raceDate={d}&k_raceNo={r}&k_babaCode={b}"
N = lambda s: unicodedata.normalize("NFKC", s or "").strip()


def cells(tr):
    return [c.get_text("|", strip=True) for c in tr.find_all("td", recursive=False)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--baba", required=True)
    ap.add_argument("--race", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    url = URL.format(d=a.date.replace("/", "%2f"), r=a.race, b=a.baba)
    html = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read().decode("utf-8", "replace")
    s = BeautifulSoup(html, "lxml")
    t = next(t for t in s.select("table") if t.select_one("td.horseNum"))
    trs = t.select("tbody > tr")
    starts = [i for i, tr in enumerate(trs) if tr.select_one("td.horseNum")]
    horses, runs = [], []
    for st in starts:
        r0, r7, r8, r9, r10 = (cells(trs[st + k]) for k in (0, 7, 8, 9, 10))
        waku_td = trs[st].select_one("td.courseNum")
        um = int(trs[st].select_one("td.horseNum").get_text(strip=True))
        name = N(r0[2] if waku_td else r0[1])
        jk = N(r0[3 if waku_td else 2]).split("|")
        odds_txt = N(trs[st].select_one("td.odds_weight").get_text(" ", strip=True))
        om = re.match(r"([\d.]+)\s*\((\d+)人気\)", odds_txt)
        sex_age = N(cells(trs[st + 8])[0]) if False else None
        # 性齢・斤量は r7 の先頭付近（例: 'セン6','鹿毛','02.27生','57.0　10-3-0-16'）
        info = cells(trs[st + 8 - 1])  # r7 と同じ行
        sa = next((N(x) for x in info if re.fullmatch(r"(牡|牝|セン|騸)\d+", N(x))), "")
        kin = next((float(m.group(1)) for x in info if (m := re.match(r"(\d\d\.\d)\s", N(x)))), None)
        horses.append(dict(umaban=um, horse_name=name, jockey=jk[0], belong=jk[1].strip("()（）") if len(jk) > 1 else "",
                           sex_age=sa, kinryo=kin, win_odds=float(om.group(1)) if om else None,
                           popularity=int(om.group(2)) if om else None))
        heads, names, pops, times, margins = r0[-5:], r7[-5:], r8[-5:], r9[-5:], r10[-5:]
        for k in range(5):
            h = N(heads[k])
            m = re.match(r"(\d+)\|(\d\d)\.(\d\d)\.(\d\d)\s+(\S+)\s+(\d+)頭\|(\S+)\s+(\S+)", h)
            if not m:
                continue
            fin, yy, mm, dd, cond, field, track, dist = m.groups()
            dm = re.search(r"(芝)?\D*(\d{3,4})", dist)
            pm = re.match(r"(\d+)人", N(pops[k]))
            tm = N(times[k]).split()
            mg = re.match(r"(-?[\d.]+)", N(margins[k]))
            def sec(x):
                mm_ = re.fullmatch(r"(\d):(\d\d\.\d)", x)
                return int(mm_.group(1)) * 60 + float(mm_.group(2)) if mm_ else (float(x) if re.fullmatch(r"\d+\.\d", x) else None)
            l3 = tm[2] if len(tm) >= 3 else None
            runs.append(dict(umaban=um, k=k + 1, date=f"20{yy}-{mm}-{dd}", finish=int(fin), field=int(field), cond=cond,
                             track=track, surface="芝" if dm and dm.group(1) else "ダート", distance=int(dm.group(2)) if dm else None,
                             race_name=N(names[k]), popularity=int(pm.group(1)) if pm else None,
                             time=sec(tm[0]) if tm else None, last3f=float(l3) if l3 and re.fullmatch(r"\d+\.\d", l3) else None,
                             margin=float(mg.group(1)) if mg else None))
    H, Rn = pd.DataFrame(horses), pd.DataFrame(runs)
    H.to_csv(a.out + ".csv", index=False)
    Rn.to_csv(a.out + "_runs.csv", index=False)
    print(H.to_string(index=False))
    print(Rn.groupby("umaban").size().to_dict())


if __name__ == "__main__":
    main()
