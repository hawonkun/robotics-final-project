"""확인용 시트: 측정기가 찾은 끊김(멈칫) 후보를 사람이 영상과 그래프로 보고 자를지 정하게 한다.

후보마다 한 줄:
- 왼쪽 그래프: 후보 앞뒤 1.5 s 동안 팔 5관절의 각도 변화(후보 시작 시각 기준, 도)와 그리퍼. 빨간 띠 = 후보.
  기울기 0(평평)이면 멈춘 것이다.
- 오른쪽 사진 5장: 손목 카메라의 후보 0.4 s 전, 시작, 가운데, 끝, 0.4 s 뒤.

판단 표: results/jitter/flats_review.csv (처음 한 번만 만들고, 이미 있으면 고친 내용을 덮어쓰지 않는다)
- decision 칸: 자름 / 남김. 기본은 자름.
- t0, t1 을 고치면 자를 범위가 바뀐다. 놓친 멈칫은 줄을 새로 추가하면 된다 (episode, t0, t1, decision=자름).
- tools/trim_dataset.py 는 이 표가 있으면 decision 이 자름인 줄만 지운다.

사용
  /usr/bin/python3 tools/review_sheet.py            # results/jitter/review/review_01.jpg ...
"""
import argparse
import csv
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jitter_report as J  # noqa: E402  (글꼴·색·데이터 읽기 공유)

plt = J.plt
KEEP_C = "#00b894"
FIELDS = ["id", "episode", "phase", "t0", "t1", "duration_s", "decision", "note"]


def grab(vfile, tsec, path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{tsec:.3f}", "-i", vfile, "-frames:v", "1",
                    "-vf", "scale=240:-1", path], check=True)
    return plt.imread(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jitter", default=os.path.join(HERE, "..", "results", "jitter"))
    ap.add_argument("--repo", default="mongster7/so101_act_red_dice_v2")
    ap.add_argument("--per-page", type=int, default=6)
    ap.add_argument("--out", default="", help="그림을 저장할 폴더 (기본: <jitter>/review)")
    args = ap.parse_args()
    jd = os.path.abspath(args.jitter)
    out = os.path.abspath(args.out) if args.out else os.path.join(jd, "review")
    os.makedirs(out, exist_ok=True)
    D = J.load(args.repo, os.path.join(jd, "cache", args.repo.replace("/", "__") + ".npz"), "")
    fs = float(D["fps"])

    review = os.path.join(jd, "flats_review.csv")
    if not os.path.exists(review):
        rows = list(csv.DictReader(open(os.path.join(jd, "flats.csv"))))
        with open(review, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for i, r in enumerate(rows, 1):
                w.writerow(dict(id=i, episode=r["episode"], phase=r["phase"], t0=r["t0"], t1=r["t1"],
                                duration_s=r["duration_s"], decision="자름", note=""))
        print("판단 표를 만들었다:", review)
    else:
        print("판단 표가 이미 있어 그대로 둔다:", review)
    cand = list(csv.DictReader(open(review)))

    tmp = os.path.join(out, "_frame.jpg")
    pages = [cand[i:i + args.per_page] for i in range(0, len(cand), args.per_page)]
    for p, page in enumerate(pages, 1):
        H = 2.55 * len(page) + 0.9
        fig = plt.figure(figsize=(19, H))
        gs = fig.add_gridspec(len(page), 6, width_ratios=[2.4, 1, 1, 1, 1, 1], hspace=0.55, wspace=0.06,
                              top=1 - 0.95 / H, bottom=0.35 / H)
        for r, c in enumerate(page):
            ep, t0, t1 = int(c["episode"]), float(c["t0"]), float(c["t1"])
            k = int(np.where(D["ep_index"] == ep)[0][0])
            sel = D["episode"] == ep
            a = D["action"][sel]
            n = len(a)
            i0, i1 = int(round(t0 * fs)), int(round(t1 * fs))
            w0, w1 = max(0, i0 - int(1.5 * fs)), min(n, i1 + int(1.5 * fs))
            t = np.arange(w0, w1) / fs
            cut = c["decision"] == "자름"
            mc = J.FLAT_C if cut else KEEP_C
            ax = fig.add_subplot(gs[r, 0])
            ax.axvspan(t0, t1, color=mc, alpha=0.18, lw=0)
            for j in range(5):
                ax.plot(t, a[w0:w1, j] - a[i0, j], color=J.COLORS[j], lw=1.6, label=J.JOINTS[j])
            ax.plot(t, (a[w0:w1, 5] - a[i0, 5]) / 5, color=J.COLORS[5], lw=1.2, ls=(0, (3, 2)), label="gripper ÷5")
            ax.set_ylabel("각도 변화 [도]", fontsize=8.5)
            ax.set_xlabel("시간 [s]", fontsize=8.5)
            J.style(ax)
            if r == 0:
                ax.legend(ncol=6, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.13), frameon=False)
            mark = f"  [판단: {c['decision']}]"
            ax.set_title(f"#{c['id']}  에피소드 {ep} · {c['phase']} · {t0:.2f}–{t1:.2f} s "
                         f"({float(c['duration_s']):.2f} s){mark}", fontsize=10, color=J.INK, loc="left")
            times = [(t0 - 0.4, "0.4 s 전"), (t0, "시작"), ((t0 + t1) / 2, "가운데"), (t1 - 1 / fs, "끝"),
                     (t1 + 0.4, "0.4 s 뒤")]
            for q, (tt, lab) in enumerate(times):
                tt = min(max(tt, 0), (n - 1) / fs)
                img = grab(str(D["video_file"][k]), float(D["video_from"][k]) + tt, tmp)
                axi = fig.add_subplot(gs[r, q + 1])
                axi.imshow(img)
                axi.set_xticks([])
                axi.set_yticks([])
                for s in axi.spines.values():
                    s.set_color(mc if 1 <= q <= 3 else J.AXIS)
                    s.set_linewidth(2 if 1 <= q <= 3 else 1)
                axi.set_title(f"{lab} ({tt:.2f} s)", fontsize=8.5, color=J.INK2)
        fig.suptitle(f"끊김 후보 확인 ({p}/{len(pages)}) — 색 띠·굵은 테두리 = 후보 구간 (빨강 = 자름, 초록 = 남김). "
                     f"판단은 flats_review.csv 의 decision 칸", fontsize=12, color=J.INK, x=0.125,
                     ha="left", y=1 - 0.15 / H)
        if len(page) == 1:
            c = page[0]
            path = os.path.join(out, f"후보{int(c['id']):02d}_ep{int(c['episode']):02d}_{c['phase']}_{c['decision']}.jpg")
        else:
            path = os.path.join(out, f"review_{p:02d}.jpg")
        fig.savefig(path, dpi=85, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(path, flush=True)
    if os.path.exists(tmp):
        os.remove(tmp)


if __name__ == "__main__":
    main()
