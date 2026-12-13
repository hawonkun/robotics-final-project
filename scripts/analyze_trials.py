#!/usr/bin/env python3
"""logs/trials/*/ 의 기록으로 시험 기록표(마크다운)를 만든다. 평가 전용 ground truth만 쓴다.

라인 이탈 판정: 바퀴 축 중심과 라인 중심선 사이 횡거리 d.
  라인(폭 3 cm)이 두 바퀴(윤거 10 cm) 사이에 남아 있으면 이탈 아님 → |d| ≤ L/2 − w/2 = 0.035 m.
  출발 자세를 일부러 라인에서 벗어나게 둔 시험이 있으므로, 처음으로 |d| < 1 cm가 된 뒤(수렴 후)의 최대 |d|로 판정한다.

  python3 scripts/analyze_trials.py [ID 접두어 ...] > docs/시험기록표.md
"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUT = yaml.safe_load(open(os.path.join(ROOT, 'config', 'layout.yaml'), encoding='utf-8'))
BED_X = LAYOUT['duckiebot']['bed_center_x']
LIMIT = LAYOUT['duckiebot']['wheel_base'] / 2 - LAYOUT['track']['line_width'] / 2


sys.path.insert(0, os.path.join(ROOT, 'sim'))
import track_geom  # noqa: E402

POLY = track_geom.polyline(LAYOUT['track'])


def dist_to_track(p):
    best = 1e9
    for a, b in zip(POLY[:-1], POLY[1:]):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
        best = min(best, np.linalg.norm(p - (a + t * ab)))
    return best


def line_tracking(rows):
    ds, times = [], []
    for r in rows:
        if r['follower_state'] not in ('SEARCH', 'FOLLOW', 'APPROACH'):
            continue
        try:
            x, y, yaw = float(r['bed_x']), float(r['bed_y']), math.radians(float(r['bed_yaw_deg']))
        except ValueError:
            continue
        axle = np.array([x - BED_X * math.cos(yaw), y - BED_X * math.sin(yaw)])
        ds.append(dist_to_track(axle))
        times.append(float(r['t']))
    if not ds:
        return None
    ds = np.array(ds)
    conv = np.nonzero(ds < 0.01)[0]
    if len(conv) == 0:
        return {'converged': False, 'max_after': float(ds.max()), 'conv_t': None, 'initial': float(ds[0])}
    i = conv[0]
    return {'converged': True, 'max_after': float(ds[i:].max()), 'mean_after': float(ds[i:].mean()),
            'conv_t': times[i] - times[0], 'initial': float(ds[0])}


def main():
    prefixes = sys.argv[1:] or ['']
    dirs = sorted(d for d in glob.glob(os.path.join(ROOT, 'logs', 'trials', '*'))
                  if os.path.isdir(d) and any(os.path.basename(d).startswith(p) for p in prefixes))
    print('| 시험 ID | 초기 조건 (x, y, yaw) | 라인 이탈 (수렴 후 최대 횡거리) | 정지 오차 진행 / 횡 / 방향 | 큐브 (적재함 기준) | 소요 시간 | 판정 |')
    print('|---|---|---|---|---|---|---|')
    for d in dirs:
        sp = os.path.join(d, 'summary.json')
        if not os.path.exists(sp):
            continue
        s = json.load(open(sp, encoding='utf-8'))
        rows = list(csv.DictReader(open(os.path.join(d, 'timeline.csv'))))
        start = ''
        if rows:
            r0 = rows[0]
            try:
                yaw = math.radians(float(r0['bed_yaw_deg']))
                ax = float(r0['bed_x']) - BED_X * math.cos(yaw)
                ay = float(r0['bed_y']) - BED_X * math.sin(yaw)
                start = f'({ax:.2f}, {ay:.2f}, {float(r0["bed_yaw_deg"]):.0f}°)'
            except ValueError:
                pass
        lt = line_tracking(rows)
        if lt is None:
            lt_s = '—'
        elif lt['converged']:
            ok = lt['max_after'] <= LIMIT
            lt_s = f"{lt['max_after'] * 1000:.1f} mm {'(이탈 없음)' if ok else '(**이탈**)'}"
            if lt['initial'] > 0.01:
                lt_s += f", 출발 {lt['initial'] * 100:.0f} cm → {lt['conv_t']:.1f} s 만에 1 cm 안"
        else:
            lt_s = f"수렴 안 함 (최대 {lt['max_after'] * 1000:.0f} mm)"
        dk = s.get('dock')
        dk_s = f"{dk['along_m'] * 1000:+.1f} mm / {dk['across_m'] * 1000:+.1f} mm / {dk['yaw_deg']:+.2f}°" if dk else '—'
        cb = s.get('cube')
        flat_z = LAYOUT['duckiebot']['bed_floor_z'] + LAYOUT['workcell']['cube']['size'] / 2
        tilted = bool(cb) and abs(cb['z_m'] - flat_z) > 0.003
        cb_s = (f"({cb['rel_bed_xy_m'][0] * 1000:+.0f}, {cb['rel_bed_xy_m'][1] * 1000:+.0f}) mm, z {cb['z_m']:.3f} m"
                + (' (**벽에 걸쳐 기울어짐**)' if tilted else '') if cb else '—')
        tm = s.get('times', {})
        dur = []
        if 'arrived' in tm:
            dur.append(f"도착 {tm['arrived']:.1f} s")
        if 'mission_DONE' in tm:
            dur.append(f"완료 {tm['mission_DONE']:.1f} s")
        if 'arm_done' in tm:
            dur.append(f"적재 끝 {tm['arm_done']:.1f} s")
        tid = os.path.basename(d)
        if os.path.exists(os.path.join(d, 'INVALID.txt')):
            why = open(os.path.join(d, 'INVALID.txt'), encoding='utf-8').read().strip().split('→')[0]
            print(f"| {tid} | {start} | — | {dk_s} | — | — | **무효** ({why.strip()}) |")
            continue
        kind = tid.split('_')[-1][0]
        if kind == 'A':
            ok = s['dock_ok'] and (lt is None or (lt['converged'] and lt['max_after'] <= LIMIT))
        elif kind == 'B':
            ok = s['cube_ok']
        else:
            ok = s['dock_ok'] and s['cube_ok'] and s.get('final_mission_state') == 'DONE'
        verdict = '성공' if ok else '실패'
        if tid.split('_')[-1].startswith('I-F'):   # 실패 처리 시험: STOP으로 끝나야 정상
            verdict = ('실패 처리 확인 (의도한 실패 → STOP)' if s.get('final_mission_state') == 'STOP'
                       else '실패 처리 안 됨')
        if ok and tilted:
            verdict = '성공 (경계: 기울어짐)'
        print(f"| {tid} | {start} | {lt_s} | {dk_s} | {cb_s} | {', '.join(dur)} | {verdict} |")


if __name__ == '__main__':
    main()
