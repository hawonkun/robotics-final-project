"""전처리: 시연 데이터셋에서 멈칫(끊김) 구간과 앞뒤 대기 프레임을 잘라 새 LeRobot 데이터셋을 만든다.

잘라내는 곳 (tools/jitter_report.py 가 찾은 위치)
- 끊김(멈칫): results/jitter/flats_review.csv 에서 decision 이 자름인 구간 (tools/review_sheet.py 로 사람이
  영상을 보고 고른 표). 그 표가 없으면 flats.csv 전체. 팔·그리퍼가 모두 멈춘 구간이라 앞뒤 자세가 거의 같으므로,
  양 끝 1프레임씩만 남기고 가운데를 지운다. 동작이 순간이동처럼 튀지 않는다.
- 시작 대기: 처음 움직이기 전 프레임. 움직이기 직전 --keep-idle 초만 남긴다.
- 끝 대기: 팔이 멈춘 뒤 프레임. 멈춘 뒤 --keep-idle 초만 남긴다.

행동(action)·관절(observation.state)·손목 영상 프레임을 같은 위치에서 함께 지우고, 영상은 다시 인코딩한다.
원본 데이터셋은 건드리지 않는다. 새 데이터셋은 노트북에만 만들고 허깅페이스에는 올리지 않는다.

사용 (lerobot 환경 파이썬)
  /usr/bin/python3 tools/jitter_report.py --repo mongster7/so101_act_red_dice_v2   # flats.csv, summary.json 먼저
  ~/miniconda3/envs/lerobot_0.6/bin/python tools/trim_dataset.py \
      --src mongster7/so101_act_red_dice_v2 --dst mongster7/so101_act_red_dice_v2_trim
결과: ~/.cache/huggingface/lerobot/<dst> (학습 때 --dataset.repo_id=<dst> 로 그대로 읽힘), trim_log.csv
"""
import argparse
import csv
import json
import os

import av
import numpy as np
from huggingface_hub import snapshot_download

from lerobot.datasets.lerobot_dataset import LeRobotDataset

HERE = os.path.dirname(os.path.abspath(__file__))


def drop_plan(n, fps, phases, flats, keep_idle):
    """에피소드 하나의 지울 프레임 표시 (True = 지움)와 이유별 개수."""
    drop = np.zeros(n, bool)
    why = {"start_idle": 0, "end_idle": 0, "pause": 0}
    k = int(round(keep_idle * fps))
    for name, t0, t1 in phases:
        p0, p1 = int(round(t0 * fps)), int(round(t1 * fps))
        if name == "대기(시작)" and p1 - k > 0:
            drop[: p1 - k] = True
            why["start_idle"] += p1 - k
        if name == "대기(끝)" and p0 + k < n:
            drop[p0 + k:] = True
            why["end_idle"] += n - (p0 + k)
    for t0, t1 in flats:
        r0, r1 = int(round(t0 * fps)), int(round(t1 * fps))
        if r1 - r0 > 2:
            drop[r0 + 1: r1 - 1] = True
            why["pause"] += r1 - r0 - 2
    return drop, why


def video_frames(path):
    """영상 파일의 프레임을 처음부터 (시각[s], HxWx3 uint8) 로 차례로 돌려준다."""
    with av.open(path) as c:
        s = c.streams.video[0]
        for f in c.decode(s):
            yield float(f.pts * s.time_base), f.to_ndarray(format="rgb24")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="mongster7/so101_act_red_dice_v2")
    ap.add_argument("--dst", default="mongster7/so101_act_red_dice_v2_trim")
    ap.add_argument("--jitter", default=os.path.join(HERE, "..", "results", "jitter"),
                    help="jitter_report.py 결과 폴더 (flats.csv, summary.json)")
    ap.add_argument("--keep-idle", type=float, default=0.5, help="시작·끝 대기에서 남길 시간 [s]")
    args = ap.parse_args()

    summ = json.load(open(os.path.join(args.jitter, "summary.json")))
    assert summ["repo"] == args.src, f"summary.json 은 {summ['repo']} 결과다"
    review = os.path.join(args.jitter, "flats_review.csv")
    src_csv = review if os.path.exists(review) else os.path.join(args.jitter, "flats.csv")
    flats, skipped = {}, 0
    for r in csv.DictReader(open(src_csv)):
        if r.get("decision", "자름").strip() != "자름":
            skipped += 1
            continue
        flats.setdefault(int(r["episode"]), []).append((float(r["t0"]), float(r["t1"])))
    print(f"자를 멈칫 구간: {src_csv} 에서 {sum(map(len, flats.values()))}곳 (남김 {skipped}곳 제외)")

    src = LeRobotDataset(args.src, root=snapshot_download(args.src, repo_type="dataset"))
    meta = src.meta
    fps = meta.fps
    vkey = meta.video_keys[0]
    feats = {k: v for k, v in meta.features.items()
             if k not in ("timestamp", "frame_index", "episode_index", "index", "task_index")}
    for k in meta.video_keys:
        feats[k] = {kk: vv for kk, vv in feats[k].items() if kk != "info"}
    hf = src.hf_dataset.with_format("numpy")
    A, S, E = np.stack(hf["action"]), np.stack(hf["observation.state"]), np.asarray(hf["episode_index"])
    tasks = meta.tasks.index.tolist() if hasattr(meta.tasks, "index") else list(meta.tasks)
    task = tasks[0]

    dst = LeRobotDataset.create(args.dst, fps=fps, features=feats, robot_type=meta.robot_type, use_videos=True)
    print("새 데이터셋:", dst.root)

    vpath = os.path.join(src.root, meta.get_video_file_path(0, vkey))
    frames = video_frames(vpath)
    log = []
    for ep in range(meta.total_episodes):
        sel = np.where(E == ep)[0]
        n = len(sel)
        epm = meta.episodes[ep]
        assert os.path.join(src.root, meta.get_video_file_path(ep, vkey)) == vpath, "영상 파일이 여러 개인 경우는 처리 안 함"
        v0 = float(epm[f"videos/{vkey}/from_timestamp"])
        drop, why = drop_plan(n, fps, summ["phases"][str(ep)], flats.get(ep, []), args.keep_idle)
        got = 0
        while got < n:
            t, img = next(frames)
            i = int(round((t - v0) * fps))
            if i < 0:
                continue
            assert i == got, f"에피소드 {ep} 영상 프레임 순서 어긋남 ({i} != {got})"
            if not drop[i]:
                dst.add_frame({"action": A[sel[i]].astype(np.float32),
                               "observation.state": S[sel[i]].astype(np.float32),
                               vkey: img, "task": task})
            got += 1
        dst.save_episode()
        kept = int((~drop).sum())
        log.append(dict(episode=ep, frames_before=n, frames_after=kept, removed=n - kept, **why,
                        seconds_before=round(n / fps, 2), seconds_after=round(kept / fps, 2)))
        print(f"에피소드 {ep:2d}: {n} → {kept} 프레임 (멈칫 {why['pause']}, 시작 대기 {why['start_idle']}, "
              f"끝 대기 {why['end_idle']})", flush=True)
    dst.finalize()

    out = os.path.join(args.jitter, "trim_log.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    tb, ta = sum(r["frames_before"] for r in log), sum(r["frames_after"] for r in log)
    print(f"전체 {tb} → {ta} 프레임 ({100 * (tb - ta) / tb:.1f} % 지움). 기록: {out}")


if __name__ == "__main__":
    main()
