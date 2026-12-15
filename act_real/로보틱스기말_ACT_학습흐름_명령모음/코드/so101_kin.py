"""SO-101 순기구학·역기구학 (URDF 를 직접 읽어 계산, numpy 만 사용).

- 순기구학: base_link 기준 gripper_frame_link(손가락 끝 사이 기준점) 의 위치·자세
- 역기구학: 감쇠 최소제곱(DLS). 위치 + "그리퍼가 아래를 향함" 조건을 함께 맞춘다.
경로점 설계(tools/design_waypoints.py)와 보고서 표 계산에 쓴다.
"""
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

URDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "so101", "so101_new_calib.urdf")
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL = ARM + ["gripper"]


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_R(axis, q):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K


def T(R=np.eye(3), p=(0, 0, 0)):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p
    return M


class SO101:
    def __init__(self, urdf=URDF):
        root = ET.parse(urdf).getroot()
        self.joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in o.get("xyz").split()] if o is not None else [0, 0, 0]
            rpy = [float(v) for v in o.get("rpy").split()] if o is not None else [0, 0, 0]
            ax = j.find("axis")
            axis = [float(v) for v in ax.get("xyz").split()] if ax is not None else [0, 0, 1]
            lim = j.find("limit")
            lo, hi = (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else (0.0, 0.0)
            self.joints[j.get("name")] = dict(type=j.get("type"), parent=j.find("parent").get("link"),
                                              child=j.find("child").get("link"), T=T(rpy_to_R(*rpy), xyz),
                                              axis=axis, lower=lo, upper=hi)
        # base_link → gripper_frame_link 사슬
        self.chain = ARM + ["gripper_frame_joint"]
        self.lower = np.array([self.joints[n]["lower"] for n in ALL])
        self.upper = np.array([self.joints[n]["upper"] for n in ALL])

    def fk(self, q, link="gripper_frame"):
        """q: 팔 5관절 [rad]. 반환 4x4 (base_link 기준)."""
        M = np.eye(4)
        for i, n in enumerate(self.chain):
            j = self.joints[n]
            M = M @ j["T"]
            if j["type"] == "revolute":
                M = M @ T(axis_R(j["axis"], q[i]))
            if link == n:
                break
        return M

    def ik(self, p_target, q0, down=True, yaw=None, iters=400, tol=1e-4):
        """위치 p_target(base_link 기준 [m]) + (선택) 그리퍼 접근축이 -z(아래)를 향하도록.
        yaw: 지정하면 손가락 벌림 방향(그리퍼 x축)의 수평 방위를 맞춘다."""
        q = np.array(q0, float)
        lo, hi = self.lower[:5], self.upper[:5]
        lam = 0.02
        for _ in range(iters):
            e = self._err(q, p_target, down, yaw)
            if np.linalg.norm(e) < tol:
                break
            Jm = np.zeros((len(e), 5))
            for k in range(5):
                dq = np.zeros(5)
                dq[k] = 1e-6
                Jm[:, k] = (self._err(q + dq, p_target, down, yaw) - e) / 1e-6
            step = -np.linalg.solve(Jm.T @ Jm + lam ** 2 * np.eye(5), Jm.T @ e)
            q = np.clip(q + step, lo, hi)
        return q, float(np.linalg.norm(self._err(q, p_target, down, yaw)))

    def _err(self, q, p, down, yaw):
        M = self.fk(q)
        e = list(M[:3, 3] - np.asarray(p))
        if down:
            # gripper_frame 의 z 축이 손가락이 뻗는 방향(접근축). 아래(-Z)를 향하도록
            z = M[:3, 2]
            e += list(0.05 * (z - np.array([0, 0, -1.0])))
        if yaw is not None:
            x = M[:3, 0]
            e += [0.05 * (math.atan2(x[1], x[0]) - yaw)]
        return np.array(e)

    def ik_approach(self, p_target, pan_seed, roll=0.0, psi_list=None, seeds=None):
        """위치는 정확히, 그리퍼 접근축은 수직(아래)에 최대한 가깝게.
        psi: 접근축이 수평면과 이루는 아래쪽 각 [deg]. 90 부터 줄여 가며 위치 오차 < 0.5 mm 인 첫 해를 쓴다.
        wrist_roll 은 roll 로 고정. 반환 (q, psi_deg, pos_err)."""
        p = np.asarray(p_target, float)
        radial = np.array([p[0], p[1], 0.0])
        radial = radial / (np.linalg.norm(radial) + 1e-9)
        psi_list = psi_list or list(range(90, 9, -5))
        seeds = seeds or [[pan_seed, -0.3, 0.6, 1.1], [pan_seed, 0.2, 0.3, 1.1], [pan_seed, -0.6, 1.0, 1.0],
                          [pan_seed, 0.0, 0.0, 1.4], [pan_seed, -1.0, 1.2, 1.3], [pan_seed, 0.6, -0.3, 1.2],
                          [pan_seed, -0.9, 0.3, 1.5], [pan_seed, 0.9, -0.8, 1.5]]
        rng = np.random.default_rng(0)
        seeds += [[pan_seed] + list(rng.uniform(self.lower[1:4] * 0.8, self.upper[1:4] * 0.8)) for _ in range(16)]
        lo, hi = self.lower[:4], self.upper[:4]
        for psi in psi_list:
            zd = np.sin(np.radians(psi))   # 접근축의 아래쪽 성분 (수평 성분은 팔 평면 안에 저절로 놓임)
            best = None
            for s in seeds:
                q4 = np.array(s, float)
                for _ in range(200):
                    e = self._err4(q4, roll, p, zd)
                    if np.linalg.norm(e) < 1e-6:
                        break
                    J = np.zeros((4, 4))
                    for kk in range(4):
                        d = np.zeros(4); d[kk] = 1e-6
                        J[:, kk] = (self._err4(q4 + d, roll, p, zd) - e) / 1e-6
                    q4 = np.clip(q4 - np.linalg.solve(J.T @ J + 1e-4 * np.eye(4), J.T @ e), lo, hi)
                e = self._err4(q4, roll, p, zd)
                if best is None or np.linalg.norm(e) < best[1]:
                    best = (q4.copy(), np.linalg.norm(e))
            q = np.append(best[0], roll)
            pe = np.linalg.norm(self.fk(q)[:3, 3] - p)
            ze = abs(-self.fk(q)[2, 2] - zd)
            if pe < 5e-4 and ze < 0.01:
                return q, psi, pe
        return None, None, None

    def _err4(self, q4, roll, p, zd):
        M = self.fk(np.append(q4, roll))
        return np.concatenate([M[:3, 3] - p, [0.3 * (-M[2, 2] - zd)]])


if __name__ == "__main__":
    k = SO101()
    for n in ALL:
        j = k.joints[n]
        print(f"{n:14s} lower {math.degrees(j['lower']):8.2f}°  upper {math.degrees(j['upper']):8.2f}°  axis {j['axis']}")
    M = k.fk(np.zeros(5))
    print("q=0 gripper_frame pos", np.round(M[:3, 3], 4), "z-axis", np.round(M[:3, 2], 3), "x-axis", np.round(M[:3, 0], 3))
