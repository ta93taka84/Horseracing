"""JRA公式サイト（www.jra.go.jp/JRADB）からレース結果・出馬表オッズを取得する

JRADB は cname パラメータ（末尾2桁はチェックサム）をPOSTするページ遷移なので、
必ず上位ページのリンクから cname を拾ってたどる。
race_id は netkeiba と同じ形式（YYYY + 場 + 回 + 日 + R）に揃える。
馬ID・騎手ID・調教師IDも netkeiba と同じ番号体系（血統登録番号など）。
"""
import re, time, random, html, unicodedata, urllib.request, urllib.parse

BASE = "https://www.jra.go.jp"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"
PLACE = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
GRADE = {"GⅠ": "(G1)", "GⅡ": "(G2)", "GⅢ": "(G3)", "L": "(L)", "J・GⅠ": "(JG1)", "J・GⅡ": "(JG2)", "J・GⅢ": "(JG3)"}


def post(path, cname, tries=6):
    data = urllib.parse.urlencode({"cname": cname}).encode()
    for i in range(tries):
        try:
            req = urllib.request.Request(BASE + path, data=data, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                b = r.read()
            time.sleep(0.4 + random.random() * 0.4)
            return b.decode("cp932", errors="replace")
        except Exception:
            time.sleep(min(2 ** i, 20))
    raise RuntimeError(f"fail {path} {cname}")


def txt(x):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", html.unescape(re.sub(r"<[^>]+>", " ", x)))).strip()


def links(s, prefix):
    return sorted(set(re.findall(prefix + r"[0-9A-Za-z]*/[0-9A-F]{2}", s)))


def cname_race_id(cname, head):
    """'pw01sde10' + 場2 + 年4 + 回2 + 日2 + R2 + 日付8 → (race_id, 日付)"""
    body = cname[len(head):]
    pp, yyyy, kk, dd, rr, ymd = body[0:2], body[2:6], body[6:8], body[8:10], body[10:12], body[12:20]
    return yyyy + pp + kk + dd + rr, f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"


# ---------------------------------------------------------------- レース結果
def result_day_links(year_month_list):
    """指定年月(YYYYMM)の開催日ページ(srl)の cname 一覧"""
    s = post("/JRADB/accessS.html", "pw01skl00999999/B3")
    months = {m[9:15]: m for m in links(s, "pw01skl[01]0")}
    seen, out = set(), set()
    queue = list(months.values())
    while queue:
        c = queue.pop()
        if c in seen:
            continue
        seen.add(c)
        p = post("/JRADB/accessS.html", c)
        for m in links(p, "pw01skl[01]0"):
            if m[9:15] in year_month_list and m not in seen:
                queue.append(m)
        if c[9:15] in year_month_list:
            out.update(links(p, "pw01srl"))
    return sorted(out)


def result_race_links(day_cname):
    return links(post("/JRADB/accessS.html", day_cname), "pw01sde")


def parse_result(s, cname):
    race_id, date = cname_race_id(cname, "pw01sde10")
    head = txt(s[s.find('class="race_header'):s.find('class="race_title')])
    title = s[s.find('class="race_title'):]
    title = title[:title.find("</h2>") + 5] + title[title.find('class="type"'):][:1500]
    name = txt(re.search(r'class="race_name">(.*?)(?:<span class="grade_icon|</span>)', title, re.S).group(1))
    g = re.search(r'grade_icon[^>]*><img[^>]*alt="([^"]+)"', title)
    if g:
        name += GRADE.get(html.unescape(g.group(1)), "")
    tp = txt(re.search(r'class="type">(.*?)コース', title, re.S).group(1))
    course = txt(re.search(r"コース[:：](.*?)</div>", title, re.S).group(1))
    dist = int(re.search(r"([\d,]+)\s*メートル", course).group(1).replace(",", ""))
    surf = "障" if ("障害" in course or "障害" in tp or "障害" in name) else ("ダ" if "ダート" in course else "芝")
    turn = (re.search(r"[・(（](右|左|直線)", course) or [None, ""])[1]
    weather = (re.search(r"天候\s*(\S+)", head) or [None, ""])[1]
    going = (re.search(r"(?:芝|ダート)\s*(良|稍重|重|不良)", head) or [None, ""])[1]
    race = dict(race_id=race_id, date=date, place=race_id[4:6], rno=int(race_id[10:]), name=name, surface=surf, turn=turn,
                outer="外" if re.search(r"[右左]\s*外", course) else "", dist=dist, weather=weather, going=going, cond=tp)
    pay = {}
    for n, y in re.findall(r'aria-label="複勝、(\d+)番、([\d,]+)円', s):
        pay[n] = y.replace(",", "")
    rows = []
    tb = s[s.find("<tbody"):]
    tb = tb[:tb.find("</tbody>")]
    for tr in re.findall(r"<tr>(.*?)</tr>", tb, re.S):
        cell = lambda c: txt((re.search(rf'<td class="{c}"[^>]*>(.*?)</td>', tr, re.S) or [None, ""])[1])
        hid = re.search(r"pw01dud\d\d(\d{10})/", tr)
        jid = re.search(r"pw04kmk\d*?(\d{5})/", tr)
        tid = re.search(r"pw05cmk\d*?(\d{5})/", tr)
        waku = re.search(r"枠(\d)", tr)
        corners = re.findall(r'<li title="\dコーナー通過順位">(\d+)</li>', tr)
        hw = re.match(r"(\d+)\s*\(([+-]?\d+)\)", cell("h_weight"))
        num = cell("num")
        rows.append(dict(race_id=race_id, rank=cell("place"), waku=waku.group(1) if waku else "", umaban=num,
                         horse=cell("horse"), horse_id=hid.group(1) if hid else "", sexage=cell("age"), kinryo=cell("weight"),
                         jockey=cell("jockey").replace(" ", ""), jockey_id=jid.group(1) if jid else "", time=cell("time"), margin=cell("margin"),
                         passing="-".join(corners), last3f=cell("f_time"), odds="", pop=cell("pop"),
                         weight=hw.group(1) if hw else "", wdiff=hw.group(2) if hw else "", trainer=cell("trainer").replace(" ", ""),
                         trainer_area="", trainer_id=tid.group(1) if tid else "", owner_id="", prize="",
                         fukusho_pay=pay.get(num, "0")))
    race["n_runners"] = len(rows)
    return race, rows


# ---------------------------------------------------------------- 出馬表・オッズ（当日）
def odds_race_links(ymd):
    """指定日(YYYYMMDD)の単複オッズページ cname 一覧（R順）"""
    s = post("/JRADB/accessO.html", "pw15oli00/6D")
    out = {}
    for day in links(s, "pw15orl"):
        if day.split("/")[0].endswith(ymd):
            for r in links(post("/JRADB/accessO.html", day), "pw151ou"):
                if r.split("/")[0].endswith(ymd + "Z"):
                    rid, _ = cname_race_id(r, r[:9])
                    out[rid] = r
    return out


def parse_odds(s, cname):
    rid, date = cname_race_id(cname, cname[:9])
    head = txt(s[s.find('race_header'):][:2000])
    post_t = re.search(r"発走時刻[:：]\s*(\d+)時(\d+)分", head)
    m = re.search(r"\d+回\S+?\d+日\s*発走時刻[:：]\s*\d+時\d+分\s*(.*?)コース[:：]\s*([\d,]+)\s*メートル\s*[(（](.*?)[)）]", head)
    namecond, dist, course = m.group(1), int(m.group(2).replace(",", "")), m.group(3)
    g = re.search(r'grade_icon[^>]*><img[^>]*alt="([^"]+)"', s)
    race = dict(race_id=rid, date=date, post=f"{int(post_t.group(1)):02d}:{post_t.group(2)}" if post_t else "",
                name=namecond + (GRADE.get(html.unescape(g.group(1)), "") if g else ""), cond=namecond, dist=dist, place=PLACE.get(rid[4:6], ""),
                surface="障" if ("障害" in course or "障害" in namecond) else ("ダ" if "ダート" in course else "芝"),
                )
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", s, re.S):
        if 'class="odds_tan"' not in tr:
            continue
        cell = lambda c: txt((re.search(rf'<td class="{c}"[^>]*>(.*?)</td>', tr, re.S) or [None, ""])[1])
        if not cell("num").isdigit():
            continue
        tan, lo, hi = cell("odds_tan"), re.search(r'class="min">([\d.]+)', tr), re.search(r'class="max">([\d.]+)', tr)
        hid = re.search(r"pw01dud\d\d(\d{10})/", tr)
        jid = re.search(r"pw04kmk\d*?(\d{5})/", tr)
        rows.append(dict(umaban=int(cell("num")), horse_id=hid.group(1) if hid else "", horse=cell("horse"),
                         odds=float(tan) if re.match(r"^[\d.]+$", tan) else None,
                         fk_lo=float(lo.group(1)) if lo else None, fk_hi=float(hi.group(1)) if hi else None,
                         sexage=cell("age"), kinryo=float(cell("weight") or 0), jockey=cell("jockey").replace(" ", ""),
                         jockey_id=jid.group(1) if jid else ""))
    return race, rows
