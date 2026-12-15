"""SO-101 시연 데이터셋의 떨림(지터)과 끊김(멈칫) 측정기.

한 에피소드를 시간축 그래프 한 장으로 보여 주고, 동작을 구간(대기·접근·정렬·파지·이동·놓기·복귀)으로
자동으로 나눠 어느 구간·어느 관절이 가장 많이 떨리는지 숫자로 낸다. 전체 에피소드 요약도 만든다.

재는 값 (관절마다, 명령값 = leader action, 실제값 = follower observation.state, 단위 도)
- 떨림 세기: 신호에서 3 Hz 저역통과(위상 지연 없는 Butterworth)를 뺀 나머지의 RMS.
  사람 손 동작은 대부분 3 Hz 아래라, 그 위 성분을 떨림으로 본다.
- 방향 뒤집힘: 0.2 도/프레임 이상 움직이던 관절이 3프레임 안에 반대로 움직인 횟수 (초당).
- 끊김(멈칫): 움직여야 하는 구간(접근·정렬·이동·복귀)에서 팔과 그리퍼가 모두 0.2 s 이상 멈췄다가
  다시 움직인 곳. 앞뒤 0.6 s 안에 움직임이 있어야 한다.
- 서보 계단: 명령은 움직이는데 실제 관절은 3프레임 이상 그대로인 곳 (정지마찰·데드밴드).

구간 나누기
- 파지: 그리퍼가 닫힌 뒤 follower 그리퍼가 주사위에 막혀 8~24 에 머무는 첫 닫힘. 닫히기 시작한 때부터
  명령·실제 그리퍼가 모두 멈출 때까지.
- 이동: 쥔 채로 들어 올려 적재함까지. 놓기: 그 뒤 첫 열림. 복귀: 놓은 뒤 팔이 멈출 때까지.
- 정렬: 접근의 끝부분, 그리퍼 끝 높이(tools/so101_kin.py 순기구학)가 4 cm 아래로 내려온 뒤 닫기 직전까지.

사용 (설치 없이 두 파이썬을 나눠 씀: parquet 읽기는 lerobot 환경, 계산·그래프는 시스템 파이썬)
  /usr/bin/python3 tools/jitter_report.py --repo mongster7/so101_act_red_dice_v2 --auto 3
  /usr/bin/python3 tools/jitter_report.py --repo mongster7/so101_act_red_dice_v2 --episodes 0 7 12
  잘라낸 데이터셋: --repo mongster7/so101_act_red_dice_v2_trim --root ~/.cache/huggingface/lerobot/mongster7/so101_act_red_dice_v2_trim --out results/jitter_trim
  추론 기록:      --csv act_s1.csv act_s0.csv --out results/jitter_rollout   (tools/smooth_rollout.py 가 남긴 파일)
결과: results/jitter/ (에피소드별 timeline 그래프·구간 프레임, summary 그래프·표)
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np
from scipy.signal import butter, filtfilt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import so101_kin  # noqa: E402

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FLAT_C = "#dc3c3d"
TICK = 360 / 4096  # 서보 분해능 1눈금 [도]
ACTIVE = ["접근", "정렬", "파지", "이동", "놓기", "복귀"]
MOVING = ["접근", "정렬", "이동", "복귀"]

LOADER = r'''
import glob, json, sys
import numpy as np, pandas as pd
from huggingface_hub import snapshot_download
repo, out, root = sys.argv[1], sys.argv[2], sys.argv[3]
if not root:
    try:
        root = snapshot_download(repo, repo_type="dataset", local_files_only=True)
    except Exception:
        root = snapshot_download(repo, repo_type="dataset")
info = json.load(open(root + "/meta/info.json"))
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + "/data/*/*.parquet"))])
df = df.sort_values("index")
ep = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + "/meta/episodes/*/*.parquet"))])
ep = ep.sort_values("episode_index")
vkey = [k for k, v in info["features"].items() if v["dtype"] == "video"][0]
vfiles, vfrom = [], []
for _, r in ep.iterrows():
    vfiles.append(root + "/" + info["video_path"].format(video_key=vkey,
                  chunk_index=int(r[f"videos/{vkey}/chunk_index"]), file_index=int(r[f"videos/{vkey}/file_index"])))
    vfrom.append(float(r[f"videos/{vkey}/from_timestamp"]))
np.savez(out, action=np.stack(df["action"].values).astype(np.float64),
         state=np.stack(df["observation.state"].values).astype(np.float64),
         episode=df["episode_index"].values, fps=info["fps"],
         names=np.array(info["features"]["action"]["names"]),
         ep_index=ep["episode_index"].values, video_file=np.array(vfiles), video_from=np.array(vfrom))
print(root)
'''


# ---------------------------------------------------------------- 데이터 읽기
def load(repo, cache, py_data, root=""):
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        r = subprocess.run([py_data, "-I", "-c", LOADER, repo, cache, root], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit("데이터셋 읽기 실패:\n" + r.stderr[-2000:])
    z = np.load(cache, allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_csv(path, series):
    """tools/smooth_rollout.py 기록을 (명령, 관절값, fps) 로 읽는다. series: raw(정책 명령) 또는 cmd(보낸 명령)."""
    rows = list(csv.DictReader(open(path)))
    t = np.array([float(r["t"]) for r in rows])
    a = np.array([[float(r[f"{series}_{j}"]) for j in JOINTS] for r in rows])
    s = np.array([[float(r[f"obs_{j}"]) for j in JOINTS] for r in rows])
    ok = ~np.isnan(s).any(axis=1)
    fs = 1.0 / np.median(np.diff(t))
    return a[ok], s[ok], fs


# ---------------------------------------------------------------- 신호 처리
def lowpass(x, fc, fs):
    b, a = butter(4, fc / (fs / 2))
    return filtfilt(b, a, x, axis=0)


def rolling_rms(x, win):
    k = np.ones(win) / win
    return np.sqrt(np.apply_along_axis(lambda c: np.convolve(c * c, k, mode="same"), 0, x))


def runs(mask):
    """True 가 이어지는 구간 [(시작, 끝(포함 안 함))]."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


# ---------------------------------------------------------------- 구간 나누기
def events(x, thr, min_change, sign):
    """x 가 sign 방향으로 프레임당 thr 이상 계속 변한 구간 중 총변화가 min_change 이상인 것."""
    d = np.diff(x, prepend=x[0]) * sign
    return [(r0, r1) for r0, r1 in runs(d > thr) if (x[r1 - 1] - x[max(r0 - 1, 0)]) * sign >= min_change]


def segment(a, s, z, fs):
    """구간 [(이름, 시작, 끝)] 과 팔 속도, 메모.

    그리퍼 명령(leader)의 닫힘·열림 이벤트를 시간 순서로 본다.
    - 파지: 닫힘 이벤트 뒤 0.6 s 동안 follower 그리퍼가 8~24 에 머물고 leader 보다 덜 닫힘 (주사위에 막힘).
      처음 그런 닫힘이 파지다 (도중에 조금 닫았다 다시 여는 조정은 막힘이 없어 제외된다).
    - 놓기: 파지 뒤 첫 열림 이벤트.
    - 정렬: 접근의 끝부분, 파지 직전 그리퍼 끝 높이가 4 cm 아래로 내려온 뒤.
    """
    n = len(a)
    a_lp = lowpass(a, 5.0, fs)
    sp = np.r_[0, np.linalg.norm(np.diff(a_lp[:, :5], axis=0), axis=1)]  # 팔 5관절 속도 [도/프레임]
    mv = [r for r in runs(sp > 0.3) if r[1] - r[0] >= 3]
    if not mv:
        return None, sp, "움직임 없음"
    ms, me = mv[0][0], mv[-1][1]
    g, ga = a_lp[:, 5], s[:, 5]
    grasp = None
    for c0, c1 in events(g, 0.4, 6, -1):
        if c0 < ms:
            continue
        w = slice(c1, min(n, c1 + int(0.6 * fs)))
        if 8 <= np.median(ga[w]) <= 24 and np.median(ga[w] - a[w, 5]) >= 1:
            grasp = (c0, c1)
            break
    if grasp is None:
        return [("대기(시작)", 0, ms), ("동작(쥔 상태 없음)", ms, me), ("대기(끝)", me, n)], sp, "파지를 찾지 못함"
    c0, c1 = grasp
    dga = np.abs(np.diff(ga, prepend=ga[0]))
    dg = np.abs(np.diff(g, prepend=g[0]))
    ge = c1
    while ge < min(n - 3, c1 + int(1.0 * fs)) and not ((dga[ge:ge + 3] < 0.3).all() and (dg[ge:ge + 3] < 0.3).all()):
        ge += 1
    rel = [e for e in events(g, 0.3, 4, +1) if e[0] >= ge]
    if not rel:
        return [("대기(시작)", 0, ms), ("접근", ms, c0), ("파지", c0, ge), ("이동·이후", ge, n)], sp, "놓기를 찾지 못함"
    r0, r1 = rel[0]
    # 정렬: c0 직전, 높이가 4 cm 위에서 아래로 마지막으로 내려온 때부터
    al = c0
    while al > ms and z[al - 1] < 4.0:
        al -= 1
    me = max(me, r1 + 1)
    ph = [("대기(시작)", 0, ms), ("접근", ms, al), ("정렬", al, c0), ("파지", c0, ge), ("이동", ge, r0),
          ("놓기", r0, r1), ("복귀", r1, me), ("대기(끝)", me, n)]
    return [p for p in ph if p[2] > p[1]], sp, ""


# ---------------------------------------------------------------- 측정
def analyze(a, s, z, fs, fc):
    n = len(a)
    ph, sp, note = segment(a, s, z, fs)
    hf_a = a - lowpass(a, fc, fs)
    hf_s = s - lowpass(s, fc, fs)
    win = int(round(0.5 * fs))
    roll_a, roll_s = rolling_rms(hf_a, win), rolling_rms(hf_s, win)

    # 방향 뒤집힘 (관절별 프레임 표시)
    rev = np.zeros((n, 6), bool)
    for j in range(6):
        v = np.diff(a[:, j])
        idx = np.where(np.abs(v) >= 0.2)[0]
        for i0, i1 in zip(idx[:-1], idx[1:]):
            if i1 - i0 <= 3 and np.sign(v[i0]) != np.sign(v[i1]):
                rev[i1 + 1, j] = True

    # 서보 계단: 명령 이동, 실제 정지
    a_lp = lowpass(a, 5.0, fs)
    va = np.abs(np.diff(a_lp, axis=0, prepend=a_lp[:1]))
    vs = np.abs(np.diff(s, axis=0, prepend=s[:1]))
    stair = np.zeros((n, 6), bool)
    for j in range(5):
        for r0, r1 in runs((va[:, j] > 0.3) & (vs[:, j] < 0.03)):
            if r1 - r0 >= 3:
                stair[r0:r1, j] = True

    # 끊김(멈칫): 움직여야 하는 구간에서 팔·그리퍼 모두 정지
    g_lp = a_lp[:, 5]
    gstill = np.abs(np.diff(g_lp, prepend=g_lp[0])) < 0.3
    flats = []
    if ph:
        for name, p0, p1 in ph:
            if name not in MOVING:
                continue
            for r0, r1 in runs((sp[p0:p1] < 0.12) & gstill[p0:p1]):
                r0, r1 = r0 + p0, r1 + p0
                if r1 - r0 < int(0.2 * fs):
                    continue
                w = int(0.6 * fs)
                if sp[max(0, r0 - w):r0].max(initial=0) > 0.5 and sp[r1:r1 + w].max(initial=0) > 0.5:
                    flats.append((name, r0, r1))

    rows = []
    for name, p0, p1 in ph or []:
        dur = (p1 - p0) / fs
        for j in range(6):
            blocked = j == 5 and name in ("파지", "이동", "놓기")
            rows.append(dict(phase=name, joint=JOINTS[j], t0=p0 / fs, t1=p1 / fs,
                             hf_cmd=float(np.sqrt(np.mean(hf_a[p0:p1, j] ** 2))),
                             hf_act=float(np.sqrt(np.mean(hf_s[p0:p1, j] ** 2))),
                             rev_per_s=float(rev[p0:p1, j].sum() / dur),
                             stair_s=float(stair[p0:p1, j].sum() / fs),
                             track_rms=float("nan") if blocked else float(np.sqrt(np.mean((a[p0:p1, j] - s[p0:p1, j]) ** 2)))))
    return dict(phases=ph, note=note, sp=sp, roll_a=roll_a, roll_s=roll_s, rev=rev, stair=stair,
                flats=flats, rows=rows)


def score(res):
    """에피소드 떨림 점수: 움직이는 구간 팔 5관절 명령 떨림 RMS 의 평균 [도]."""
    v = [r["hf_cmd"] for r in res["rows"] if r["phase"] in ACTIVE and r["joint"] != "gripper"]
    return float(np.mean(v)) if v else float("nan")


# ---------------------------------------------------------------- 그래프
def style(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def shade(ax, ph, fs, label=False):
    for i, (name, p0, p1) in enumerate(ph):
        ax.axvspan(p0 / fs, p1 / fs, color="#f3f3f3" if i % 2 else "#ffffff", zorder=0, lw=0)
        if i:
            ax.axvline(p0 / fs, color=AXIS, lw=0.8, zorder=1)
        if label:
            ax.text((p0 + p1) / 2 / fs, 1.02, name.replace("(시작)", "").replace("(끝)", ""),
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9, color=INK)


def plot_episode(ep, a, s, fs, res, z_cm, path):
    t = np.arange(len(a)) / fs
    ph, flats = res["phases"], res["flats"]
    fig = plt.figure(figsize=(13, 13.5))
    gs = fig.add_gridspec(5, 1, height_ratios=[3.2, 1.3, 1.2, 2.2, 2.4], hspace=0.42)
    axs = [fig.add_subplot(gs[i]) for i in range(4)]
    for ax in axs[1:]:
        ax.sharex(axs[0])

    ax = axs[0]
    shade(ax, ph, fs, label=True)
    for (_, r0, r1) in flats:
        ax.axvspan(r0 / fs, r1 / fs, color=FLAT_C, alpha=0.18, lw=0, zorder=1)
    for j in range(5):
        ax.plot(t, a[:, j], color=COLORS[j], lw=1.8, label=JOINTS[j], zorder=3)
        ax.plot(t, s[:, j], color=COLORS[j], lw=1.0, ls=(0, (3, 2)), zorder=3)
    ax.set_ylabel("관절 각도 [도]")
    h, lb = ax.get_legend_handles_labels()
    h += [plt.Line2D([], [], color=INK2, lw=1.8), plt.Line2D([], [], color=INK2, lw=1.0, ls=(0, (3, 2))),
          matplotlib.patches.Patch(color=FLAT_C, alpha=0.3)]
    lb += ["명령 (leader)", "실제 (follower)", "끊김(멈칫) 구간"]
    ax.legend(h, lb, ncol=8, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.2), frameon=False)
    style(ax)

    ax = axs[1]
    shade(ax, ph, fs)
    ax.plot(t, a[:, 5], color=COLORS[5], lw=1.8)
    ax.plot(t, s[:, 5], color=COLORS[5], lw=1.0, ls=(0, (3, 2)))
    ax.set_ylabel("그리퍼\n(0 닫힘~100)")
    style(ax)

    ax = axs[2]
    shade(ax, ph, fs)
    ax.plot(t, z_cm, color=INK2, lw=1.5)
    ax.set_ylabel("그리퍼 끝\n높이 [cm]")
    style(ax)

    ax = axs[3]
    shade(ax, ph, fs)
    for j in range(6):
        ax.plot(t, res["roll_a"][:, j], color=COLORS[j], lw=1.4, label=JOINTS[j])
    ax.set_ylabel("떨림 세기 [도]\n(명령, 0.5 s RMS)")
    ax.set_xlabel("시간 [s]")
    ax.legend(ncol=6, fontsize=8.5, loc="upper left", frameon=False)
    style(ax)
    for ax in axs[:3]:
        plt.setp(ax.get_xticklabels(), visible=False)

    # 구간별 막대
    ax = fig.add_subplot(gs[4])
    names = [p[0] for p in ph if p[0] in ACTIVE]
    x = np.arange(len(names))
    rows = res["rows"]

    def m(name, key):
        return np.mean([r[key] for r in rows if r["phase"] == name and r["joint"] != "gripper"])

    cmd = [m(nm, "hf_cmd") for nm in names]
    act = [m(nm, "hf_act") for nm in names]
    ax.bar(x - 0.2, cmd, 0.36, color=COLORS[0], label="명령 떨림 (팔 5관절 평균)")
    ax.bar(x + 0.2, act, 0.36, color=COLORS[1], label="실제 떨림")
    for i, nm in enumerate(names):
        revs = np.sum([r["rev_per_s"] for r in rows if r["phase"] == nm and r["joint"] != "gripper"])
        nf = sum(1 for f in res["flats"] if f[0] == nm)
        ax.text(i, max(cmd[i], act[i]) * 1.04, f"뒤집힘 {revs:.1f}/s · 끊김 {nf}", ha="center",
                va="bottom", fontsize=8.5, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.axhline(TICK, color=INK2, lw=1, ls=(0, (4, 3)), label=f"서보 1눈금 ({TICK:.3f}°)", zorder=0.5)
    ax.set_xticks(x, names)
    ax.set_ylabel("떨림 RMS [도]")
    ax.set_ylim(0, max(cmd + act + [TICK]) * 1.55)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    style(ax)
    ax.set_title("구간별 떨림 (3 Hz 이상 성분)", fontsize=10, color=INK, loc="left")

    label = f"에피소드 {ep}" if isinstance(ep, (int, np.integer)) else str(ep)
    fig.suptitle(f"{label}: 떨림·끊김 시간축 ({len(a) / fs:.1f} s)", fontsize=13, color=INK, x=0.125,
                 ha="left", y=0.955)
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def phase_frames(ep, res, fs, vfile, vfrom, path):
    """구간 경계 시각의 손목 카메라 프레임을 한 줄로 붙인다 (구간 나누기 눈 확인용)."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", 17)
    marks = [(f"{nm} 시작", p0) for nm, p0, _ in res["phases"] if nm in ACTIVE]
    marks.append(("복귀 끝", res["phases"][-1][1]))
    tiles = []
    for lab, fr in marks:
        tsec = vfrom + fr / fs
        tmp = path + f".{fr}.jpg"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{tsec:.3f}", "-i", vfile, "-frames:v", "1",
                        "-vf", "scale=320:-1", tmp], check=True)
        im = Image.open(tmp).convert("RGB")
        os.remove(tmp)
        canvas = Image.new("RGB", (im.width, im.height + 30), "white")
        canvas.paste(im, (0, 30))
        ImageDraw.Draw(canvas).text((6, 5), f"{lab} ({fr / fs:.2f} s)", font=font, fill=INK)
        tiles.append(canvas)
    W = sum(t.width for t in tiles) + 6 * (len(tiles) - 1)
    out = Image.new("RGB", (W, tiles[0].height), "white")
    x = 0
    for t in tiles:
        out.paste(t, (x, 0))
        x += t.width + 6
    out.save(path, quality=88)


def plot_summary(all_res, scores, picked, path):
    eps = sorted(all_res)
    M = np.full((len(ACTIVE), 6), np.nan)
    for i, nm in enumerate(ACTIVE):
        for j, jn in enumerate(JOINTS):
            v = [r["hf_cmd"] for e in eps for r in all_res[e]["rows"] if r["phase"] == nm and r["joint"] == jn]
            if v:
                M[i, j] = np.mean(v)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(19, 5.4),
                                     gridspec_kw=dict(width_ratios=[1, 1.25, 0.8], wspace=0.28))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f7fbff", "#9dc8f7", "#257de0", "#0e3d7e"])
    im = a1.imshow(M, cmap=cmap, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            c = "white" if M[i, j] > np.nanmax(M) * 0.6 else INK
            a1.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9, color=c)
    a1.set_xticks(range(6), [j.replace("_", "\n") for j in JOINTS], fontsize=9)
    a1.set_yticks(range(len(ACTIVE)), ACTIVE, fontsize=10)
    a1.set_title(f"구간 × 관절 명령 고주파 RMS [도] (에피소드 {len(eps)}개 평균)", fontsize=10, color=INK, loc="left")
    a1.text(0, -0.2, f"서보 1눈금 = {TICK:.3f}°. 파지·놓기의 gripper 값은 빠르게 닫고 여는 동작 자체가 3 Hz 이상 성분을 만든 것.",
            transform=a1.transAxes, fontsize=8.5, color=INK2)
    fig.colorbar(im, ax=a1, fraction=0.04)

    order = sorted(eps, key=lambda e: -scores[e])
    cols = [COLORS[1] if e in picked else "#9dc8f7" for e in order]
    a2.bar(range(len(order)), [scores[e] for e in order], color=cols)
    a2.axhline(TICK, color=INK2, lw=1, ls=(0, (4, 3)))
    a2.text(len(order) - 0.5, TICK, f"서보 1눈금 {TICK:.3f}°", ha="right", va="bottom", fontsize=8.5, color=INK2)
    a2.set_xticks(range(len(order)), [str(e) for e in order], fontsize=8.5)
    a2.set_xlabel("에피소드 번호 (떨림 큰 순)")
    a2.set_ylabel("팔 5관절 명령 고주파 RMS 평균 [도]")
    a2.set_title("에피소드별 떨림 점수 (주황 = 그래프를 뽑은 에피소드)", fontsize=10, color=INK, loc="left")
    style(a2)

    cnt = [sum(1 for e in eps for f in all_res[e]["flats"] if f[0] == nm) for nm in MOVING]
    dur = [sum((f[2] - f[1]) for e in eps for f in all_res[e]["flats"] if f[0] == nm) / 25.0 for nm in MOVING]
    a3.bar(range(len(MOVING)), cnt, color=FLAT_C, width=0.6)
    for i in range(len(MOVING)):
        a3.text(i, cnt[i], f"{cnt[i]}회\n총 {dur[i]:.1f} s", ha="center", va="bottom", fontsize=9, color=INK)
    a3.set_xticks(range(len(MOVING)), MOVING)
    a3.set_ylim(0, max(cnt + [1]) * 1.3)
    a3.set_ylabel("끊김(멈칫) 횟수")
    a3.set_title(f"구간별 끊김: 팔·그리퍼가 0.2 s 이상 멈춘 곳 ({len(eps)}개 합)", fontsize=10, color=INK, loc="left")
    style(a3)
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return M


# ---------------------------------------------------------------- 추론 기록
def report_csv(args, out, kin):
    """추론 기록마다 정책 명령(raw)과 보낸 명령(cmd) 그래프를 그리고 구간별 숫자를 낸다."""
    summ = {}
    for path in args.csv:
        stem = os.path.splitext(os.path.basename(path))[0]
        for series, name in (("raw", "정책 명령"), ("cmd", "보낸 명령")):
            a, s, fs = load_csv(path, series)
            z = np.array([kin.fk(np.radians(q[:5]))[2, 3] for q in s]) * 100
            res = analyze(a, s, z, fs, args.fc)
            plot_episode(f"{stem} ({name})", a, s, fs, res, z, os.path.join(out, f"{stem}_{series}_timeline.png"))
            summ[f"{stem}_{series}"] = dict(
                fps=round(fs, 2), note=res["note"], score=round(score(res), 4), flats=len(res["flats"]),
                phases={r["phase"]: round(float(np.mean([x["hf_cmd"] for x in res["rows"] if x["phase"] == r["phase"]
                                                         and x["joint"] != "gripper"])), 4)
                        for r in res["rows"]})
            print(stem, series, json.dumps(summ[f"{stem}_{series}"], ensure_ascii=False))
    json.dump(summ, open(os.path.join(out, "rollout_summary.json"), "w"), ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="mongster7/so101_act_red_dice_v2")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "jitter"))
    ap.add_argument("--episodes", type=int, nargs="*")
    ap.add_argument("--auto", type=int, default=3, help="떨림 큰/중간/작은 순으로 자동 선택할 개수")
    ap.add_argument("--fc", type=float, default=3.0, help="떨림으로 볼 주파수 하한 [Hz]")
    ap.add_argument("--py-data", default=os.path.expanduser("~/miniconda3/envs/lerobot_0.6/bin/python"))
    ap.add_argument("--root", default="", help="노트북에 만든 데이터셋 폴더 (예: tools/trim_dataset.py 결과)")
    ap.add_argument("--csv", nargs="*", help="tools/smooth_rollout.py 추론 기록 파일 (데이터셋 대신)")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    kin = so101_kin.SO101()
    if args.csv:
        return report_csv(args, out, kin)
    D = load(args.repo, os.path.join(out, "cache", args.repo.replace("/", "__") + ".npz"), args.py_data,
             os.path.expanduser(args.root))
    fs = float(D["fps"])

    all_res, scores, data = {}, {}, {}
    for k, e in enumerate(D["ep_index"]):
        e = int(e)
        sel = D["episode"] == e
        a, s = D["action"][sel], D["state"][sel]
        z = np.array([kin.fk(np.radians(q[:5]))[2, 3] for q in s]) * 100  # 그리퍼 끝 높이 [cm]
        res = analyze(a, s, z, fs, args.fc)
        all_res[e], scores[e], data[e] = res, score(res), (a, s, z, k)

    if args.episodes:
        picked = args.episodes
    else:
        order = sorted(all_res, key=lambda e: -scores[e])
        idx = np.linspace(0, len(order) - 1, args.auto).round().astype(int)
        picked = [order[i] for i in idx]

    for e in picked:
        a, s, z, k = data[e]
        plot_episode(e, a, s, fs, all_res[e], z, os.path.join(out, f"ep{e:02d}_timeline.png"))
        phase_frames(e, all_res[e], fs, str(D["video_file"][k]), float(D["video_from"][k]),
                     os.path.join(out, f"ep{e:02d}_phase_frames.jpg"))
    M = plot_summary(all_res, scores, picked, os.path.join(out, "summary.png"))

    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "phase", "joint", "t0", "t1", "hf_cmd", "hf_act",
                                          "rev_per_s", "stair_s", "track_rms"])
        w.writeheader()
        for e in sorted(all_res):
            for r in all_res[e]["rows"]:
                w.writerow({"episode": e, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}})
    with open(os.path.join(out, "flats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "phase", "t0", "t1", "duration_s"])
        for e in sorted(all_res):
            for nm, r0, r1 in all_res[e]["flats"]:
                w.writerow([e, nm, round(r0 / fs, 2), round(r1 / fs, 2), round((r1 - r0) / fs, 2)])

    summ = dict(repo=args.repo, fc_hz=args.fc, picked=picked,
                scores={int(e): round(v, 4) for e, v in scores.items()},
                notes={int(e): r["note"] for e, r in all_res.items() if r["note"]},
                phase_joint_hf_cmd={nm: {jn: round(float(M[i, j]), 4) for j, jn in enumerate(JOINTS)}
                                    for i, nm in enumerate(ACTIVE)},
                flats_per_phase={nm: sum(1 for r in all_res.values() for f in r["flats"] if f[0] == nm)
                                 for nm in MOVING},
                phases={int(e): [(nm, round(p0 / fs, 2), round(p1 / fs, 2)) for nm, p0, p1 in r["phases"]]
                        for e, r in all_res.items()})
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print("뽑은 에피소드:", picked)
    print("결과:", out)


if __name__ == "__main__":
    main()
