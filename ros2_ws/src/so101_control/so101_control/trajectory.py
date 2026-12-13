"""관절 공간 궤적: 경로점 사이 3차 다항식 보간 (강좌 매핑: 궤적 계획).

경로점 i → i+1 구간 (시간 T):
    q(t) = q_i + (q_{i+1} − q_i)·(3s² − 2s³),   s = t/T ∈ [0, 1]
경계 조건 q(0) = q_i, q(T) = q_{i+1}, q̇(0) = q̇(T) = 0 (경로점에서 속도 0).
최대 속도는 s = 0.5에서 1.5·|Δq|/T → 관절 속도 제한 v_max를 넘지 않도록 T ≥ 1.5·|Δq|max / v_max로 늘린다.

그리퍼는 따로 다룬다: 경로점에 dwell(머무름)이 있으면 팔이 도착한 뒤 dwell 동안 그리퍼를 움직이고
(③ 파지: 내려간 뒤 닫기, ⑥ 놓기: 내려간 뒤 열기), dwell이 없으면 팔과 함께 움직인다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ARM = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
ALL = ARM + ('gripper',)


def cubic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 3 * s * s - 2 * s * s * s


@dataclass
class Segment:
    name: str
    label: str
    q0: np.ndarray      # 6 (팔 5 + 그리퍼)
    q1: np.ndarray
    t_start: float
    move_time: float
    dwell: float
    gripper_in_dwell: bool

    @property
    def t_end(self):
        return self.t_start + self.move_time + self.dwell


def build_plan(waypoints: list[dict], q_start: np.ndarray, joint_vel_max: float = 1.5,
               retreat: bool = True) -> list[Segment]:
    """경로점 목록 → 구간 목록. retreat=True면 ⑥ 뒤에 ⑤ 위치로 올라갔다가 ① 준비로 돌아간다."""
    seq = list(waypoints)
    if retreat:
        by_name = {w['name']: w for w in waypoints}
        up = dict(by_name['move'])
        up = {**up, 'name': 'retreat', 'label': '⑦ 빠지기', 'dwell': 0.0,
              'joints': {**by_name['move']['joints'], 'gripper': by_name['place']['joints']['gripper']}}
        home = {**by_name['ready'], 'name': 'home', 'label': '⑧ 준비 복귀'}
        seq += [up, home]
    plan, t, q_prev = [], 0.0, np.asarray(q_start, dtype=float)
    for w in seq:
        q1 = np.array([w['joints'][n] for n in ALL], dtype=float)
        dq = np.abs(q1[:5] - q_prev[:5]).max()
        move = max(float(w['move_time']), 1.5 * dq / joint_vel_max)
        seg = Segment(w['name'], w['label'], q_prev.copy(), q1, t, move, float(w.get('dwell', 0.0)),
                      float(w.get('dwell', 0.0)) > 0)
        plan.append(seg)
        t = seg.t_end
        q_prev = q1
    return plan


def sample(plan: list[Segment], t: float) -> tuple[np.ndarray, Segment | None]:
    """시각 t의 관절 목표 (6). 계획이 끝났으면 (마지막 값, None)."""
    for seg in plan:
        if t < seg.t_end:
            tau = t - seg.t_start
            q = seg.q0.copy()
            a = cubic(tau / seg.move_time) if seg.move_time > 0 else 1.0
            q[:5] = seg.q0[:5] + (seg.q1[:5] - seg.q0[:5]) * a
            if seg.gripper_in_dwell:
                g = cubic((tau - seg.move_time) / max(seg.dwell * 0.6, 1e-3)) if tau > seg.move_time else 0.0
            else:
                g = a
            q[5] = seg.q0[5] + (seg.q1[5] - seg.q0[5]) * g
            return q, seg
    return plan[-1].q1.copy(), None
