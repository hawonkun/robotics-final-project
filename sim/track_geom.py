"""트랙 중심선 계산 (numpy만 사용: Isaac 장면 스크립트와 시험 분석 스크립트가 같이 쓴다).

config/layout.yaml의 track.start = [x, y, 진행 방향 deg], track.path = 구간 목록
  {straight: 길이 m}
  {arc: 회전각 deg (+ 좌회전, − 우회전), radius: 반지름 m}
"""
import math

import numpy as np


def _arc_steps(angle_deg: float) -> int:
    return max(8, int(math.ceil(abs(angle_deg) / 2.5)))


def walk(track: dict, arc_step_deg: float | None = None):
    """구간을 차례로 따라가며 (점 목록, 구간 정보 목록, 끝 자세)를 돌려준다."""
    x, y, h = (float(v) for v in track['start'])
    h = math.radians(h)
    pts = [np.array([x, y])]
    info = []
    for seg in track['path']:
        if 'straight' in seg:
            L = float(seg['straight'])
            x, y = x + L * math.cos(h), y + L * math.sin(h)
            pts.append(np.array([x, y]))
            info.append(('straight', L))
        else:
            ang, r = math.radians(float(seg['arc'])), float(seg['radius'])
            side = 1.0 if ang > 0 else -1.0                      # 좌회전이면 중심이 왼쪽
            cx, cy = x - side * r * math.sin(h), y + side * r * math.cos(h)
            n = _arc_steps(math.degrees(ang)) if arc_step_deg is None else \
                max(2, int(math.ceil(abs(math.degrees(ang)) / arc_step_deg)))
            a0 = math.atan2(y - cy, x - cx)
            for k in range(1, n + 1):
                a = a0 + ang * k / n
                pts.append(np.array([cx + r * math.cos(a), cy + r * math.sin(a)]))
            x, y = pts[-1]
            h += ang
            info.append(('arc', math.degrees(ang), r))
    return pts, info, (x, y, math.degrees(h))


def segments(track: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """라인을 평판으로 깔 선분 목록 (곡선은 2.5°마다 나눈다)."""
    pts, _, _ = walk(track)
    return list(zip(pts[:-1], pts[1:]))


def polyline(track: dict) -> np.ndarray:
    """라인 이탈 거리 계산용 촘촘한 중심선 (곡선 0.5°마다)."""
    pts, _, _ = walk(track, arc_step_deg=0.5)
    return np.array(pts)


def end_pose(track: dict):
    return walk(track)[2]
