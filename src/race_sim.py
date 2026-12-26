"""有馬記念（中山芝2500m）のレース展開シミュレーション（1頭ずつの動きを再現する方式）。

入力（各馬）: モデルの能力（3連単モデルの1着効用）、脚質（近5走の1角通過位置）、末脚（近5走の上がり順位）、
             スタミナ（2200m以上での成績）、馬番（スタート時の内外）
再現するもの: スタート（出遅れ）、位置取り、レースのペース（スロー〜ハイ）、当日の調子のぶれ、
             前が詰まったときの減速と外への進路変更、内ラチへの寄り、コーナーで外を回るロス、
             スタミナの消費とバテ、直線の追い比べ
コース（近似）: 半径110mのコーナー×6、直線488m（最後の直線は310m）。スタートは外回り3コーナー手前177m。

使い方:
    python src/race_sim.py --minutes 10
出力: reports/race_sim_summary.json（集計）, reports/race_sim_replay.json（最も典型的な1本の軌跡）
"""
import argparse
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"
DT = 0.25
# コース設定（どちらも近似。--course で切り替え）
#   arima  : 中山芝2500m（外回り3コーナー手前の向こう正面からスタート、コーナー6つ）
#   hopeful: 中山芝2000m（スタンド前からスタート、1コーナーまで約405m、コーナー4つ）
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--course", default="arima", choices=["arima", "hopeful"])
_pre.add_argument("--prefix", default="")
COURSE, PREFIX = (lambda n: (n.course, n.prefix))(_pre.parse_known_args()[0])
STRAIGHT = 488.0
if COURSE == "arima":
    RACE = 2500.0
    R = 110.0
    CURVE = np.pi * R
    S0 = RACE - (3 * CURVE + 2 * STRAIGHT + 310.0)  # スタート→3コーナー
    LAYOUT = [("S", S0), ("C", CURVE), ("S", STRAIGHT), ("C", CURVE), ("S", STRAIGHT), ("C", CURVE), ("S", 310.0)]
    CHECK = np.array([400.0, 900.0, 1400.0, 1900.0, 2200.0])  # 位置取りを記録する地点
    V = RACE / 146.5  # 基準速度（勝ち時計がおおむね2分32秒前後になるよう調整）
    PHASES = [(30, "スタート"), (S0 + CURVE, "1周目 3〜4コーナー"), (S0 + CURVE + STRAIGHT, "1周目 スタンド前"),
              (S0 + 2 * CURVE + STRAIGHT, "1〜2コーナー"), (S0 + 2 * CURVE + 2 * STRAIGHT, "向こう正面"),
              (S0 + 3 * CURVE + 2 * STRAIGHT, "3〜4コーナー"), (RACE, "最後の直線")]
else:
    RACE = 2000.0
    S0 = 405.0  # スタート→1コーナー
    R = (RACE - S0 - STRAIGHT - 310.0) / (2 * np.pi)  # 距離が合うようにコーナー半径を決める（約127m）
    CURVE = np.pi * R
    LAYOUT = [("S", S0), ("C", CURVE), ("S", STRAIGHT), ("C", CURVE), ("S", 310.0)]
    CHECK = np.array([400.0, 800.0, 1200.0, 1500.0, 1700.0])
    V = RACE / 116.3  # 勝ち時計がおおむね2分1〜2秒になるよう調整（有馬記念と同じ比率で換算）
    PHASES = [(30, "スタート"), (S0, "スタンド前"), (S0 + CURVE, "1〜2コーナー"), (S0 + CURVE + STRAIGHT, "向こう正面"),
              (S0 + 2 * CURVE + STRAIGHT, "3〜4コーナー"), (RACE, "最後の直線")]
# (開始距離, 終了距離, 種別)
SEGS = []
_d = 0.0
for kind, ln in LAYOUT:
    SEGS.append((_d, _d + ln, kind))
    _d += ln


def on_curve(d):
    c = np.zeros_like(d, dtype=bool)
    for a, b, k in SEGS:
        if k == "C":
            c |= (d >= a) & (d < b)
    return c


def horse_inputs():
    _, df = pickle.load(open(ROOT / "data" / "features_trifecta.pkl", "rb"))
    t = df[df["race_id"] == "TARGET"].sort_values("umaban").reset_index(drop=True)
    hz = pd.read_csv(REP / f"{PREFIX}trifecta_target_horses_nopop.csv")
    u = t["umaban"].map(dict(zip(hz["馬番"], hz["1着効用"]))).values
    model_p = t["umaban"].map(dict(zip(hz["馬番"], hz["単勝確率(PL)"]))).values

    def z(x):
        x = pd.Series(x, dtype=float)
        x = x.fillna(x.mean())
        return ((x - x.mean()) / (x.std() or 1)).values

    return dict(
        umaban=t["umaban"].astype(int).values, name=t["horse_name"].values,
        ability=z(u),
        style=t["avg5_corner1_ratio"].fillna(0.5).clip(0, 1).values,  # 0=逃げ 1=追込
        kick=-z(t["avg5_l3f_rank_ratio"]),  # 上がり順位が良いほど大きい
        stamina=-z(t["long_avg_finish_ratio"]),
        model_p=model_p / model_p.sum(),
    )


def simulate(h, n, rng, a_scale, form_sd, record=None, ks=1.0):
    """n 本のレースを同時に走らせる。record=インデックスならその1本の軌跡も返す。"""
    H = len(h["umaban"])
    abil = a_scale * h["ability"][None, :] + rng.normal(0, form_sd, (n, H))  # 当日の調子
    pace = rng.normal(0, 0.012, (n, 1))  # レース全体のペース（+ハイ / -スロー）
    style = np.clip(h["style"][None, :] + rng.normal(0, 0.12, (n, H)), 0, 1)
    kick = h["kick"][None, :]
    E = 1.0 + 0.06 * h["stamina"][None, :] + 0.03 * abil
    delay = np.where(rng.random((n, H)) < 0.06, rng.uniform(0.3, 1.2, (n, H)), 0.0)  # 出遅れ
    d = np.zeros((n, H))
    lane = np.tile(0.8 + 0.6 * (h["umaban"][None, :] - 1), (n, 1)).astype(float)
    v = np.zeros((n, H))
    t = 0.0
    fin = np.full((n, H), np.inf)
    ranks_at = np.full((n, H, len(CHECK)), np.nan)
    traj = []
    vc = V * (1 + pace) * 0.985
    while np.isinf(fin).any() and t < 220:
        t += DT
        running = np.isinf(fin)
        order = np.argsort(-d, axis=1)
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(H)[None, :], axis=1)
        rr = rank / (H - 1)  # 0=先頭
        late = d >= RACE - 650
        early = d < 400
        lead = d.max(1, keepdims=True)
        gap_target = 3.0 + 28.0 * style  # 脚質に応じた先頭との差（m）
        vdes = vc * (1 + 0.006 * abil) + np.clip(0.06 * ((lead - d) - gap_target), -0.6, 0.6)
        vdes = np.where(early, vc * (1 + 0.045 * (0.5 - style) + 0.01 * abil), vdes)
        kick_v = V * (1.035 + ks * 0.012 * kick + 0.02 * abil)  # ks: 末脚の効き（能力値に一部含まれるため調整）
        tired = np.clip(E / 0.15, 0, 1)
        vdes = np.where(late, kick_v * (0.86 + 0.14 * tired), vdes)
        vdes = np.where(E <= 0, 0.9 * V, vdes)
        started = t > delay
        acc = np.where(d < 50, 3.2, 1.1) * DT
        vnew = np.where(started, np.clip(vdes, v - acc, v + acc), 0.0)
        # 前が詰まる：同じ進路（横1.3m以内）で前3m以内に馬がいれば、その馬の速さまで
        dd = d[:, None, :] - d[:, :, None]  # [i,j] = d_j - d_i
        dl = lane[:, None, :] - lane[:, :, None]
        ahead = (dd > 0) & (dd < 2.5) & (np.abs(dl) < 1.0)
        blocked = ahead.any(2) & running
        cap = np.where(ahead, v[:, None, :] + 0.05, np.inf).min(2)
        vnew = np.minimum(vnew, cap)
        # 進路：詰まったら外へ、空いていれば内ラチへ
        near = (np.abs(dd) < 2.0)
        out_busy = (near & (dl > 0.3) & (dl < 1.5)).any(2)
        in_busy = ((np.abs(dd) < 1.5) & (dl < -0.2) & (dl > -1.1)).any(2)
        move_out = blocked & ~out_busy
        move_in = ~blocked & ~in_busy & (lane > 0.8) & ~(late & (rr > 0.3))  # 直線の後方は内に入らない
        lane = lane + 0.5 * move_out - np.where(early, 0.35, 0.25) * move_in
        lane = np.clip(lane, 0.5, 25.0)
        # 前進（コーナーでは外を回る分だけ内ラチ換算の前進が減る）
        curve = on_curve(d)
        step = vnew * DT * np.where(curve, R / (R + lane), 1.0)
        # 先頭に近いほど消耗が大きく、後ろの馬は風よけで消耗が少ない
        E = E - DT / 151.5 * (vnew / V) ** 4 * (1 + 0.3 * (1 - rr)) * np.where(blocked, 0.9, 1.0)
        prev = d
        d = np.where(running, d + step, d)
        v = vnew
        cross = running & (d >= RACE)
        frac = np.where(cross, (RACE - prev) / np.maximum(d - prev, 1e-9), 0)
        fin = np.where(cross, t - DT + frac * DT, fin)
        for ci, c in enumerate(CHECK):
            hit = (prev < c) & (d >= c)
            if hit.any():
                ranks_at[..., ci] = np.where(hit, rr, ranks_at[..., ci])
        if record is not None and int(round(t / DT)) % 2 == 0:
            traj.append([round(t, 2), np.round(np.minimum(d[record], RACE + 60), 1).tolist(),
                         np.round(lane[record], 2).tolist()])
    order = np.argsort(fin, axis=1)
    return order, fin, ranks_at, traj, pace[:, 0]


def calibrate(h, rng):
    best = None
    for a_scale, form_sd, ks in itertools.product((0.8, 1.2), (0.9, 1.3), (0.0, 0.5, 1.0)):
        if True:
            order, *_ = simulate(h, 3000, rng, a_scale, form_sd, ks=ks)
            p = np.bincount(order[:, 0], minlength=len(h["umaban"])) / len(order)
            kl = float(np.sum(h["model_p"] * np.log(h["model_p"] / np.maximum(p, 1e-4))))
            print(f"  calib a_scale={a_scale} form_sd={form_sd} ks={ks} KL={kl:.4f} top={np.round(np.sort(p)[::-1][:5], 3)}", flush=True)
            if best is None or kl < best[0]:
                best = (kl, a_scale, form_sd, ks)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--course", default="arima", choices=["arima", "hopeful"])
    ap.add_argument("--prefix", default="", help="入力（予想）と出力のファイル名の頭に付ける文字")
    a = ap.parse_args()
    h = horse_inputs()
    H = len(h["umaban"])
    t0 = time.time()
    kl, a_scale, form_sd, ks = calibrate(h, np.random.default_rng(0))
    print(f"calibrated: a_scale={a_scale} form_sd={form_sd} ks={ks} KL={kl:.4f} ({time.time() - t0:.0f}s)", flush=True)

    t0 = time.time()
    orders, ranks, paces, times, seeds = [], [], [], [], []
    b = 0
    while time.time() - t0 < a.minutes * 60:
        seed = 1000 + b
        order, fin, ra, _, pace = simulate(h, a.batch, np.random.default_rng(seed), a_scale, form_sd, ks=ks)
        orders.append(order[:, :3].astype(np.int8)); ranks.append(ra.astype(np.float32))
        paces.append(pace.astype(np.float32)); times.append(np.sort(fin, 1)[:, 0].astype(np.float32))
        seeds.append(seed)
        b += 1
        if b % 20 == 0:
            print(f"  {b * a.batch:,} races  {time.time() - t0:.0f}s", flush=True)
    top3 = np.concatenate(orders); ranks = np.concatenate(ranks); paces = np.concatenate(paces)
    wtime = np.concatenate(times)
    N = len(top3)
    print(f"simulated {N:,} races in {time.time() - t0:.0f}s", flush=True)

    win = np.bincount(top3[:, 0], minlength=H) / N
    plc = np.zeros(H)
    for k in range(3):
        plc += np.bincount(top3[:, k], minlength=H) / N
    combos, counts = np.unique(top3, axis=0, return_counts=True)
    top = np.argsort(-counts)[:20]
    um = h["umaban"]
    mean_rank = np.nanmean(ranks, axis=0)  # (H, CHECK)
    # 最も典型的な1本：最頻の3連単の中で、各地点の位置取りが全体平均に最も近いもの
    mode = combos[top[0]]
    cand = np.where((top3 == mode).all(1))[0]
    dist = np.nansum((ranks[cand] - mean_rank[None]) ** 2, axis=(1, 2)) + 50 * (paces[cand] ** 2)
    pick = cand[np.argmin(dist)]
    bi, ii = divmod(int(pick), a.batch)
    order, fin, ra, traj, pace = simulate(h, a.batch, np.random.default_rng(seeds[bi]), a_scale, form_sd, record=ii, ks=ks)
    assert (order[ii, :3] == mode).all()

    summary = dict(
        n_races=int(N), minutes=a.minutes, a_scale=a_scale, form_sd=form_sd, ks=ks, calib_kl=kl,
        horses=[dict(umaban=int(um[i]), name=str(h["name"][i]), win=round(float(win[i]), 4),
                     top3=round(float(plc[i]), 4), model_win=round(float(h["model_p"][i]), 4),
                     style=round(float(h["style"][i]), 3), mean_rank_by_point=np.round(mean_rank[i], 3).tolist())
                for i in range(H)],
        check_points=CHECK.tolist(),
        top_trifecta=[dict(combo="-".join(str(int(um[x])) for x in combos[j]), prob=round(float(counts[j] / N), 5))
                      for j in top],
        winner_time_median=round(float(np.median(wtime)), 2),
        pace_quantiles=np.round(np.quantile(paces, [0.1, 0.5, 0.9]), 4).tolist(),
    )
    replay = dict(
        course=dict(name=COURSE, R=R, straight=STRAIGHT, s0=S0, race=RACE, segs=SEGS, phases=PHASES),
        horses=[dict(umaban=int(um[i]), name=str(h["name"][i])) for i in range(H)],
        finish_order=[int(um[x]) for x in order[ii]], finish_time=[round(float(fin[ii][x]), 2) for x in order[ii]],
        pace=round(float(pace[ii]), 4), frames=traj,
    )
    REP.mkdir(exist_ok=True)
    json.dump(summary, open(REP / f"{PREFIX}race_sim_summary.json", "w"), ensure_ascii=False, indent=1)
    json.dump(replay, open(REP / f"{PREFIX}race_sim_replay.json", "w"), ensure_ascii=False)
    print(pd.DataFrame(summary["horses"])[["umaban", "name", "win", "top3", "model_win"]]
          .sort_values("win", ascending=False).to_string(index=False))
    print("top trifecta:", summary["top_trifecta"][:10])
    print("typical race:", replay["finish_order"], replay["finish_time"][:3], "pace", replay["pace"])


if __name__ == "__main__":
    main()
