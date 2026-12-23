#!/bin/bash
set -euo pipefail

# クラウドセッションでだけ動かす
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-.}"

# Python パッケージ（requirements.txt が変わったときだけ入れ直す）
pyhashes="$(python3 -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/.session-start.sha256"
if ! sha256sum --check --status "$pyhashes" 2>/dev/null; then
  rm -f "$pyhashes"
  python3 -m pip install -q -r requirements.txt
  sha256sum requirements.txt > "$pyhashes" || rm -f "$pyhashes"
fi

# データ取得が未完了なら、見張り役をバックグラウンドで再開する（二重起動は見張り役側の flock で防ぐ）
mkdir -p data
if [ ! -f data/scrape.done ]; then
  setsid nohup bash scripts/run_scrape.sh > /dev/null 2>&1 < /dev/null &
fi
