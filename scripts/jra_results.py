"""JRA公式サイトからレース結果を取得し、data/races.csv・data/results.csv に未取り込み分を追記する
使い方: python3 scripts/jra_results.py 開始日YYYYMMDD 終了日YYYYMMDD"""
import os, sys, csv
sys.path.insert(0, os.path.dirname(__file__))
import jra

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def append(name, rows):
    p = os.path.join(DATA, name)
    cols = next(csv.reader(open(p)))
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writerows(rows)


if __name__ == "__main__":
    start, end = sys.argv[1], sys.argv[2]
    months = sorted({start[:6], end[:6]} | {f"{y}{m:02d}" for y in range(int(start[:4]), int(end[:4]) + 1) for m in range(1, 13)
                                              if start[:6] <= f"{y}{m:02d}" <= end[:6]})
    have = {r["race_id"] for r in csv.DictReader(open(os.path.join(DATA, "races.csv")))}
    days = [d for d in jra.result_day_links(months) if start <= d.split("/")[0][-8:] <= end]
    print(len(days), "days", flush=True)
    n = 0
    for d in days:
        for c in jra.result_race_links(d):
            rid, _ = jra.cname_race_id(c, "pw01sde10")
            if rid in have:
                continue
            try:
                race, rows = jra.parse_result(jra.post("/JRADB/accessS.html", c), c)
            except Exception as e:
                print("ERR", c, e, flush=True); continue
            append("races.csv", [race]); append("results.csv", rows); have.add(rid); n += 1
        print(d, "total", n, flush=True)
    print("done", n, "races added")
