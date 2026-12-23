#!/bin/bash
# 取得の見張り役：異常終了しても自動で再起動し、全期間が終わったら data/scrape.done を作る。
# 二重起動は flock で防ぐ。取得済みページは data/raw/ のキャッシュで飛ばされるので、再起動しても続きから進む。
cd "$(dirname "$0")/.."
exec 9>data/.scrape.lock
flock -n 9 || { echo "already running"; exit 0; }
LOG=data/scrape.log
# 最後に、月ページ未掲載の直近開催分を取る
# 新しい年を先に取る（有馬記念の予想用）→ 残りの期間
for range in "2024-01 2026-12" "2022-01 2023-12"; do
  set -- $range
  until python3 src/scrape_jra.py --from "$1" --to "$2" >> "$LOG" 2>&1; do
    echo "[supervisor] $(date -u +%FT%TZ) scraper exited abnormally ($1..$2), restart in 60s" >> "$LOG"
    sleep 60
  done
  echo "[supervisor] $(date -u +%FT%TZ) range done $1..$2" >> "$LOG"
done
until python3 src/scrape_jra.py --recent >> "$LOG" 2>&1; do sleep 60; done
date -u +%FT%TZ > data/scrape.done
echo "[supervisor] all done" >> "$LOG"
