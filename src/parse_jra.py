"""data/raw/ のレース結果HTML（pw01sde*）を1行=1頭のCSVに変換する。

使い方:
    python src/parse_jra.py            # -> data/results.csv.gz
"""
import gzip
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "results.csv.gz"

# pw01sde10 + 場(2) + 年(4) + 回(2) + 日(2) + R(2) + 日付(8)
META_RE = re.compile(r"pw01sde\d{2}(\d{2})(\d{4})(\d{2})(\d{2})(\d{2})(\d{8})")
COURSE = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
          "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}


def txt(el):
    return el.get_text(" ", strip=True) if el else ""


def parse(path: Path):
    m = META_RE.search(path.name)
    if not m:
        return []
    course, year, kai, nichi, rno, date = m.groups()
    soup = BeautifulSoup(gzip.open(path, "rt", encoding="utf-8").read(), "lxml")
    hdr = soup.select_one("div.race_header")
    if hdr is None:
        return []
    baba = {li.select_one(".cap").get_text(strip=True): li.select_one(".txt").get_text(strip=True)
            for li in hdr.select("div.baba li") if li.select_one(".cap") and li.select_one(".txt")}
    weather = baba.pop("天候", "")
    surface, cond = (next(iter(baba.items())) if baba else ("", ""))
    crs = txt(hdr.select_one("div.course"))
    dist = re.search(r"([\d,]+)\s*メートル", crs)
    detail = re.search(r"（([^）]*)）", crs)
    race = dict(
        race_id=f"{year}{course}{kai}{nichi}{rno}", date=pd.Timestamp(date), course=COURSE.get(course, course),
        kai=int(kai), nichi=int(nichi), race_no=int(rno),
        race_name=txt(hdr.select_one("span.race_name")),
        grade=(hdr.select_one("span.grade_icon img") or {}).get("alt", "") if hdr.select_one("span.grade_icon img") else "",
        category=txt(hdr.select_one("div.category")), race_class=txt(hdr.select_one("div.class")),
        rule=txt(hdr.select_one("div.rule")), weight_rule=txt(hdr.select_one("div.weight")),
        distance=int(dist.group(1).replace(",", "")) if dist else None,
        course_detail=detail.group(1) if detail else "",
        weather=weather, surface=surface, track_cond=cond,
    )
    rows = []
    for tr in soup.select("table tbody tr"):
        place = tr.select_one("td.place")
        horse = tr.select_one("td.horse a")
        if place is None or horse is None:
            continue
        hid = re.search(r"pw01dud(\d+)", horse.get("href", ""))
        waku = tr.select_one("td.waku img")
        hw = txt(tr.select_one("td.h_weight"))
        hwm = re.match(r"(\d+)\s*\(?([+-]?\d+)?\)?", hw)
        jk = tr.select_one("td.jockey a")
        tn = tr.select_one("td.trainer a")
        jid = re.search(r"pw04kmk(\d+)", jk.get("onclick", "")) if jk else None
        tid = re.search(r"pw05cmk(\d+)", tn.get("onclick", "")) if tn else None
        rows.append(dict(
            race,
            place_raw=txt(place),
            waku=int(re.search(r"(\d)", waku.get("alt", "")).group(1)) if waku else None,
            umaban=txt(tr.select_one("td.num")),
            horse_name=horse.get_text(strip=True), horse_id=hid.group(1) if hid else "",
            sex_age=txt(tr.select_one("td.age")), kinryo=txt(tr.select_one("td.weight")),
            jockey=txt(tr.select_one("td.jockey")), jockey_id=jid.group(1) if jid else "",
            time=txt(tr.select_one("td.time")), margin=txt(tr.select_one("td.margin")),
            corner=txt(tr.select_one("td.corner")), last3f=txt(tr.select_one("td.f_time")),
            body_weight=hwm.group(1) if hwm else "", body_weight_diff=hwm.group(2) if hwm and hwm.group(2) else "",
            trainer=txt(tr.select_one("td.trainer")), trainer_id=tid.group(1) if tid else "",
            popularity=txt(tr.select_one("td.pop")), rating=txt(tr.select_one("td.rat")),
            blinker=bool(tr.select_one("div.blinker")),
        ))
    # 単勝払戻（勝ち馬のオッズ）
    win = soup.select_one("li.win div.line")
    if win is not None and rows:
        pay = re.search(r"([\d,]+)円", win.get("aria-label", ""))
        for r in rows:
            r["win_payout"] = int(pay.group(1).replace(",", "")) if pay else None
    return rows


def safe_parse(p):
    try:
        return parse(p)
    except Exception as e:
        print(f"parse error {p.name}: {e}", file=sys.stderr)
        return []


def main():
    files = sorted(RAW.glob("pw01sde*.html.gz"))
    with Pool(4) as pool:
        rows = [r for rs in pool.imap(safe_parse, files, chunksize=100) for r in rs]
    df = pd.DataFrame(rows)
    df["finish"] = pd.to_numeric(df["place_raw"], errors="coerce")  # 取消・除外・中止は NaN
    for c in ["umaban", "kinryo", "last3f", "body_weight", "body_weight_diff", "popularity", "rating"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["field_size"] = df.groupby("race_id")["horse_id"].transform("size")
    df.sort_values(["date", "race_id", "umaban"]).to_csv(OUT, index=False, compression="gzip")
    print(f"races={df.race_id.nunique()} rows={len(df)} -> {OUT}")


if __name__ == "__main__":
    main()
