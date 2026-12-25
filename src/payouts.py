"""data/raw/ のレース結果HTMLから3連単の払戻金を取り出す -> data/trifecta.csv

列: race_id, first, second, third, payout(100円あたり), pop(人気順)。同着で複数の組み合わせがある場合は複数行。
"""
import gzip
import re
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
META_RE = re.compile(r"pw01sde\d{2}(\d{2})(\d{4})(\d{2})(\d{2})(\d{2})(\d{8})")
TRI_RE = re.compile(r'aria-label="3連単、(\d+)番(\d+)番(\d+)番、([\d,]+)円、(\d+)番人気"')


def one(path):
    m = META_RE.search(path.name)
    if not m:
        return []
    course, year, kai, nichi, rno, _ = m.groups()
    rid = f"{year}{course}{kai}{nichi}{rno}"
    html = gzip.open(path, "rt", encoding="utf-8").read()
    return [dict(race_id=rid, first=int(a), second=int(b), third=int(c), payout=int(p.replace(",", "")), pop=int(k))
            for a, b, c, p, k in TRI_RE.findall(html)]


def main():
    files = sorted(RAW.glob("pw01sde*.html.gz"))
    with Pool(4) as pool:
        rows = [r for rs in pool.imap_unordered(one, files, chunksize=200) for r in rs]
    df = pd.DataFrame(rows).drop_duplicates()
    df.to_csv(ROOT / "data" / "trifecta.csv", index=False)
    print(f"races={df.race_id.nunique()} rows={len(df)}")


if __name__ == "__main__":
    main()
