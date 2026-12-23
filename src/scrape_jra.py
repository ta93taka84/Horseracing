"""JRA公式「過去レース結果検索」から過去レース結果を取得する。

使い方:
    python src/scrape_jra.py --from 2022-01 --to 2026-12

- 取得したHTMLは data/raw/ に gzip で保存（再実行時は再取得しない＝途中再開可）
- リクエスト間隔は --interval 秒（既定 1.0 秒）
"""
import argparse
import gzip
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ENDPOINT = "https://www.jra.go.jp/JRADB/accessS.html"
SEED_MONTH = "pw01skl10202508/E1"  # 任意の月ページ（ここから前後の月リンクをたどる）
RECENT = "pw01sli00/AF"  # 最近のレース結果（直近開催の日ページへのリンク）
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

MONTH_RE = re.compile(r"pw01skl10(\d{6})/[A-F0-9]{2}")
DAY_RE = re.compile(r"pw01srl\d+/[A-F0-9]{2}")
RACE_RE = re.compile(r"pw01sde\d+/[A-F0-9]{2}")

_last = 0.0


def fetch(cname: str, interval: float) -> str:
    """cname のページを取得（キャッシュ優先）。Shift_JIS をデコードして返す。"""
    global _last
    path = RAW / (cname.replace("/", "_") + ".html.gz")
    if path.exists():
        return gzip.open(path, "rt", encoding="utf-8").read()
    wait = interval - (time.time() - _last)
    if wait > 0:
        time.sleep(wait)
    data = urllib.parse.urlencode({"cname": cname}).encode()
    req = urllib.request.Request(ENDPOINT, data=data, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read()
            break
        except Exception as e:  # ネットワーク一時エラーは再試行
            if attempt == 3:
                raise
            print(f"retry {cname}: {e}")
            time.sleep(5 * (attempt + 1))
    _last = time.time()
    html = body.decode("cp932", errors="replace")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(html)
    return html


def collect_months(start: str, end: str, interval: float) -> dict:
    """月ページの前後リンクをたどり、期間内の月 cname を集める。"""
    found = {}
    queue = [SEED_MONTH]
    seen = set()
    while queue:
        c = queue.pop()
        if c in seen:
            continue
        seen.add(c)
        ym = MONTH_RE.match(c).group(1)
        lo, hi = start[:4] + start[5:7], end[:4] + end[5:7]
        seed_ym = MONTH_RE.match(SEED_MONTH).group(1)
        # シードから対象期間までの途中の月はたどるだけ（記録しない）。それより外側はたどらない
        if ym < min(lo, seed_ym) or ym > max(hi, seed_ym):
            continue
        if lo <= ym <= hi:
            found[ym] = c
        html = fetch(c, interval)
        for m in MONTH_RE.finditer(html):
            if m.group(0) not in seen:
                queue.append(m.group(0))
    return dict(sorted(found.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="2022-01")
    ap.add_argument("--to", dest="end", default="2026-12")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--recent", action="store_true",
                    help="月ページに未掲載の直近開催分を「最近のレース結果」ページ（毎回取り直す）からたどる")
    a = ap.parse_args()

    if a.recent:
        cache = RAW / (RECENT.replace("/", "_") + ".html.gz")
        cache.unlink(missing_ok=True)  # 一覧は更新されるので毎回取り直す
        days = sorted(set(DAY_RE.findall(fetch(RECENT, a.interval))))
        n_race = 0
        for dc in days:
            for rc in sorted(set(RACE_RE.findall(fetch(dc, a.interval)))):
                fetch(rc, a.interval)
                n_race += 1
        print(f"recent: days={len(days)} races={n_race}", flush=True)
        print("done", flush=True)
        return

    months = collect_months(a.start, a.end, a.interval)
    print(f"months: {len(months)} ({min(months)}..{max(months)})", flush=True)
    n_race = 0
    for ym, mc in months.items():
        days = sorted(set(DAY_RE.findall(fetch(mc, a.interval))))
        for dc in days:
            races = sorted(set(RACE_RE.findall(fetch(dc, a.interval))))
            for rc in races:
                fetch(rc, a.interval)
                n_race += 1
        print(f"{ym}: days={len(days)} total_races={n_race}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
