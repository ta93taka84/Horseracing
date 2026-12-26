"""reports/<prefix>race_sim_*.json を viz/arima_sim_template.html に埋め込み、3D再生ページを作る。

    python viz/build_sim_page.py                                  # 有馬記念 → viz/site/index.html
    python viz/build_sim_page.py --race hopeful                   # ホープフルS → viz/site_hopeful/index.html
"""
import argparse
import html as H
import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RACES = {
    "arima": dict(prefix="", out="site", title="有馬記念2026 レース展開シミュレーション", h1="有馬記念2026 展開シミュレーション",
                  where="中山 芝2500m", name="有馬記念"),
    "hopeful": dict(prefix="hopeful2026_", out="site_hopeful", title="ホープフルS2026 レース展開シミュレーション",
                    h1="ホープフルS2026 展開シミュレーション", where="中山 芝2000m・稍重", name="ホープフルステークス"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--race", default="arima", choices=RACES)
ap.add_argument("--v2", action="store_true", help="関節つきの馬・中継カメラ・実況字幕の描画（viz/sim_template_v2.html）を使う")
args = ap.parse_args()
r = RACES[args.race]
tpl = (ROOT / "viz" / ("sim_template_v2.html" if args.v2 else "arima_sim_template.html")).read_text(encoding="utf-8")
rep = json.loads((ROOT / "reports" / f"{r['prefix']}race_sim_replay.json").read_text(encoding="utf-8"))
summ = json.loads((ROOT / "reports" / f"{r['prefix']}race_sim_summary.json").read_text(encoding="utf-8"))
c = rep["course"]
if "phases" not in c:  # 有馬記念の旧形式
    S0, CV, L = c["s0"], math.pi * c["R"], c["straight"]
    c["phases"] = [(30, "スタート"), (S0 + CV, "1周目 3〜4コーナー"), (S0 + CV + L, "1周目 スタンド前"), (S0 + 2 * CV + L, "1〜2コーナー"),
                   (S0 + 2 * CV + 2 * L, "向こう正面"), (S0 + 3 * CV + 2 * L, "3〜4コーナー"), (c["race"], "最後の直線")]
n = len(rep["horses"])
dist = int(c["race"])
desc = (f"{r['name']}（{r['where']}）のレース展開を1頭ずつの動きで再現したシミュレーションの、最も典型的な1本を3Dで再生するページ。"
        f"再生・一時停止・速度・視点を切り替えながら{n}頭の位置取りと直線の追い比べを見られ、下にシミュレーション全体の勝率と3連単の出現率を表で示す。"
        "競馬の3Dリプレイ、レースシミュレーター。")
# </script> を含まないように < をエスケープ
enc = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
page = (tpl.replace("/*REPLAY*/", enc(rep)).replace("/*SUMMARY*/", enc(summ))
        .replace("{{TITLE}}", H.escape(r["title"])).replace("{{DESC}}", H.escape(desc)).replace("{{H1}}", H.escape(r["h1"]))
        .replace("{{SUB}}", H.escape(f"{r['where']}・{n}頭。シミュレーションで最も典型的だった1本を再生します")).replace("{{DIST}}", str(dist)))
out = ROOT / "viz" / (r["out"] + ("_v2" if args.v2 else ""))
(out / "lib").mkdir(parents=True, exist_ok=True)
if out.name != "site":
    for f in (ROOT / "viz" / "site" / "lib").iterdir():
        shutil.copy(f, out / "lib" / f.name)
(out / "index.html").write_text(page, encoding="utf-8")
print(out / "index.html", len(page), "bytes")
