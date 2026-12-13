#!/usr/bin/env python3
"""라인 추종 파라미터 조정 실험(P- 시험) 집계: 구간 종류별 라인 이탈, 직선 흔들림, 완주 시간, 정지 오차.

  python3 scripts/analyze_sweep.py P- > docs/파라미터_조정실험.md   (logs/trials/P-*/params.json 필요)

라인 이탈 = 바퀴 축 중심과 라인 중심선 사이 거리. 기준 35 mm(= 윤거/2 − 라인폭/2)를 넘으면 이탈.
구간은 바퀴 축에서 가장 가까운 중심선 위치(호 길이)로 정한다. 출발 직후 1 cm 안에 들어오기 전은 뺀다.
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
sys.path.insert(0, os.path.join(ROOT, 'sim'))
import track_geom  # noqa: E402

LAYOUT = yaml.safe_load(open(os.path.join(ROOT, 'config', 'layout.yaml'), encoding='utf-8'))
TRACK = LAYOUT['track']
BED_X = LAYOUT['duckiebot']['bed_center_x']
LIMIT = LAYOUT['duckiebot']['wheel_base'] / 2 - TRACK['line_width'] / 2

# 구간 경계(호 길이)와 종류
BOUNDS = []
s0 = 0.0
for seg in TRACK['path']:
    if 'straight' in seg:
        L, kind = seg['straight'], 'straight'
    else:
        L = abs(math.radians(seg['arc'])) * seg['radius']
        kind = f"r{seg['radius']:.2f}"
    BOUNDS.append((s0, s0 + L, kind))
    s0 += L
POLY = track_geom.polyline(TRACK)
SEG_LEN = np.linalg.norm(POLY[1:] - POLY[:-1], axis=1)
CUM = np.concatenate([[0.0], np.cumsum(SEG_LEN)])


def project(p):
    """중심선까지 거리와 그 지점의 호 길이."""
    a, b = POLY[:-1], POLY[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
    q = a + ab * t[:, None]
    d = np.linalg.norm(q - p, axis=1)
    i = int(np.argmin(d))
    return float(d[i]), float(CUM[i] + t[i] * SEG_LEN[i])


def kind_at(s):
    for a, b, k in BOUNDS:
        if a <= s <= b:
            return k
    return 'straight'


def analyze(d):
    rows = list(csv.DictReader(open(os.path.join(d, 'timeline.csv'))))
    by_kind, conv = {}, False
    for r in rows:
        if r['follower_state'] not in ('SEARCH', 'FOLLOW', 'APPROACH'):
            continue
        try:
            yaw = math.radians(float(r['bed_yaw_deg']))
            axle = np.array([float(r['bed_x']) - BED_X * math.cos(yaw), float(r['bed_y']) - BED_X * math.sin(yaw)])
        except ValueError:
            continue
        dist, s = project(axle)
        if not conv:
            conv = dist < 0.01
            if not conv:
                continue
        by_kind.setdefault(kind_at(s), []).append(dist)
    out = {k: (max(v), float(np.sqrt(np.mean(np.square(v))))) for k, v in by_kind.items()}
    return out


def main():
    prefixes = sys.argv[1:] or ['P-']
    dirs = sorted(d for d in glob.glob(os.path.join(ROOT, 'logs', 'trials', '*'))
                  if any(os.path.basename(d).startswith(p) for p in prefixes)
                  and os.path.exists(os.path.join(d, 'summary.json')))
    kinds = sorted({k for _, _, k in BOUNDS}, key=lambda k: (k != 'straight', k))
    head = ['시험 ID', '바꾼 값']
    for k in kinds:
        name = '직선' if k == 'straight' else f'반지름 {k[1:]} m 커브'
        head.append(f'{name} 최대 / RMS [mm]')
    head += ['라인 놓친 프레임', '완주 (도착) 시간', '정지 오차 진행 / 횡', '판정']
    print('| ' + ' | '.join(head) + ' |')
    print('|' + '---|' * len(head))
    for d in dirs:
        s = json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8'))
        pp = os.path.join(d, 'params.json')
        prm = json.load(open(pp, encoding='utf-8')) if os.path.exists(pp) else {}
        changed = ', '.join(f'{k} = {v}' for k, v in prm.get('changed', {}).items()) or '기준값'
        res = analyze(d)
        cells = [os.path.basename(d), changed]
        worst = 0.0
        for k in kinds:
            if k in res:
                mx, rms = res[k]
                worst = max(worst, mx)
                cells.append(f"{mx * 1000:.1f}{' **이탈**' if mx > LIMIT else ''} / {rms * 1000:.1f}")
            else:
                cells.append('—')
        tm = s.get('times', {})
        dk = s.get('dock')
        cells.append(str(s.get('line_lost_frames', '—')))
        cells.append(f"{tm['arrived']:.1f} s" if 'arrived' in tm else '도착 못 함')
        cells.append(f"{dk['along_m'] * 1000:+.1f} / {dk['across_m'] * 1000:+.1f} mm" if dk else '—')
        ok = s.get('dock_ok') and worst <= LIMIT
        cells.append('성공' if ok else '실패')
        print('| ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
