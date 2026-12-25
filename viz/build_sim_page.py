"""reports/race_sim_*.json を viz/arima_sim_template.html に埋め込み、viz/arima_sim.html を作る。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tpl = (ROOT / "viz" / "arima_sim_template.html").read_text(encoding="utf-8")
rep = json.loads((ROOT / "reports" / "race_sim_replay.json").read_text(encoding="utf-8"))
summ = json.loads((ROOT / "reports" / "race_sim_summary.json").read_text(encoding="utf-8"))
# </script> を含まないように < をエスケープ
enc = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
html = tpl.replace("/*REPLAY*/", enc(rep)).replace("/*SUMMARY*/", enc(summ))
(ROOT / "viz" / "site" / "index.html").write_text(html, encoding="utf-8")
print(len(html), "bytes")
