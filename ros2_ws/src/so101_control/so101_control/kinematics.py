"""SO-101 순기구학·역기구학 (URDF에서 직접 계산, numpy만 사용).

강좌 매핑: "좌표 변환·D-H 표현", "순기구학·역기구학".
- URDF의 각 joint는 <origin xyz rpy>(부모 링크 → 관절 틀 고정 변환)과 <axis>(관절 틀의 회전축)로 정의된다.
  D-H 파라미터 대신 이 고정 변환과 축 회전을 차례로 곱해 순기구학을 만든다.
      T_base→tcp(q) = Π_i [ T_origin,i · Rot(axis_i, q_i) ] · T_gripper_frame
- 역기구학은 수치 방식(감쇠 최소제곱, Damped Least Squares)으로 푼다.
  목표: TCP 위치 (x, y, z) + 그리퍼가 아래를 향하도록(TCP z축이 월드 -z) 하는 5자유도 문제.

단위: 길이 [m], 각도 [rad]. 0점은 so101_new_calib.urdf 규약(각 관절 범위의 가운데).
"""
from __future__ import annotations

import math
import pathlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

ARM_JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
ALL_JOINTS = ARM_JOINTS + ('gripper',)
TCP_JOINT = 'gripper_frame_joint'  # gripper_link → gripper_frame_link (고정, 집게 끝 근처)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF rpy (고정축 X→Y→Z) → 3x3 회전행렬. R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """로드리게스 공식: 단위축 axis 둘레로 angle 만큼 회전."""
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def homogeneous(rot: np.ndarray, pos) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = pos
    return t


@dataclass
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4
    axis: np.ndarray
    lower: float
    upper: float


class SO101Kinematics:
    """base_link 기준 TCP(gripper_frame_link) 자세를 계산한다."""

    def __init__(self, urdf_path: str | pathlib.Path):
        root = ET.parse(str(urdf_path)).getroot()
        self.joints: dict[str, Joint] = {}
        for j in root.findall('joint'):  # transmission 안의 <joint>는 제외
            o = j.find('origin')
            xyz = [float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
            rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
            ax = j.find('axis')
            axis = np.array([float(v) for v in (ax.get('xyz') if ax is not None else '0 0 1').split()])
            lim = j.find('limit')
            lower = float(lim.get('lower')) if lim is not None else 0.0
            upper = float(lim.get('upper')) if lim is not None else 0.0
            self.joints[j.get('name')] = Joint(
                j.get('name'), j.get('type'), j.find('parent').get('link'), j.find('child').get('link'),
                homogeneous(rpy_to_matrix(*rpy), xyz), axis, lower, upper)
        # 팔 사슬: base_link → ... → gripper_link → gripper_frame_link
        self.chain = [self.joints[n] for n in ARM_JOINTS] + [self.joints[TCP_JOINT]]
        self.lower = np.array([self.joints[n].lower for n in ARM_JOINTS])
        self.upper = np.array([self.joints[n].upper for n in ARM_JOINTS])

    def limits(self, name: str) -> tuple[float, float]:
        return self.joints[name].lower, self.joints[name].upper

    def frames(self, q) -> list[np.ndarray]:
        """각 관절 틀(회전 적용 후)의 base_link 기준 4x4 변환 목록. 마지막은 TCP."""
        t = np.eye(4)
        out = []
        for i, j in enumerate(self.chain):
            t = t @ j.origin
            if j.kind == 'revolute':
                t = t @ homogeneous(axis_angle(j.axis, q[i]), [0, 0, 0])
            out.append(t.copy())
        return out

    def fk(self, q) -> np.ndarray:
        """q: 팔 관절 5개 [rad] → base_link 기준 TCP 4x4."""
        return self.frames(q)[-1]

    # ---------------- 역기구학 ----------------
    def _error(self, q, target_pos, down_weight):
        t = self.fk(q)
        e_pos = target_pos - t[:3, 3]
        # TCP 틀의 z축이 월드 -z를 향하도록(그리퍼가 아래를 봄). 실측으로 어느 축인지 확인해 tool_axis를 정한다.
        tool = t[:3, :3] @ self.tool_axis
        e_dir = np.cross(tool, np.array([0.0, 0.0, -1.0]))
        return np.concatenate([e_pos, down_weight * e_dir])

    tool_axis = np.array([0.0, 0.0, 1.0])

    def ik(self, target_pos, q0=None, wrist_roll: float | None = None, down_weight: float = 0.3,
           iters: int = 300, tol: float = 1e-4) -> tuple[np.ndarray, float]:
        """감쇠 최소제곱 수치 역기구학.

        Returns: (q[5], 위치 오차 [m])
        """
        q = np.zeros(5) if q0 is None else np.array(q0, dtype=float)
        target = np.asarray(target_pos, dtype=float)
        lam = 0.05
        for _ in range(iters):
            e = self._error(q, target, down_weight)
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < tol * 10:
                break
            jac = np.zeros((6, 5))
            h = 1e-6
            for k in range(5):
                dq = q.copy()
                dq[k] += h
                jac[:, k] = -(self._error(dq, target, down_weight) - e) / h
            if wrist_roll is not None:
                jac[:, 4] = 0.0
            dq = jac.T @ np.linalg.solve(jac @ jac.T + lam ** 2 * np.eye(6), e)
            q = np.clip(q + dq, self.lower, self.upper)
            if wrist_roll is not None:
                q[4] = wrist_roll
        err = float(np.linalg.norm(target - self.fk(q)[:3, 3]))
        return q, err


if __name__ == '__main__':
    import sys
    urdf = sys.argv[1] if len(sys.argv) > 1 else str(
        pathlib.Path(__file__).resolve().parents[4] / 'assets' / 'so101' / 'so101_new_calib.urdf')
    kin = SO101Kinematics(urdf)
    np.set_printoptions(precision=4, suppress=True)
    for name in ALL_JOINTS:
        lo, hi = kin.limits(name)
        print(f'{name:14s} [{lo:+.4f}, {hi:+.4f}] rad = [{math.degrees(lo):+7.1f}, {math.degrees(hi):+7.1f}] deg')
    print('TCP at q=0:', kin.fk(np.zeros(5))[:3, 3])
    print('TCP R at q=0:\n', kin.fk(np.zeros(5))[:3, :3])
