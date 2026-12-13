"""Leader arm 원격조작 노드 (R4): 실물 SO-101 leader arm → Isaac Sim SO-101.

데이터 흐름
  leader arm (USB, Feetech STS3215) ──LeRobot FeetechMotorsBus.sync_read("Present_Position", normalize=False)──▶ 원시값 0~4095
  ──변환식(아래)──▶ 관절각 [rad] ──▶ /so101/joint_command/teleop (JointState, 30 Hz) ──command_mux(teleop 모드)──▶ /so101/joint_command

변환식 (팔 관절 j)
    q_j = s_j · (raw_j − c_j) · 2π / 4096 + o_j          [rad]
      c_j : 영점 원시값. LeRobot 보정 파일의 (range_min + range_max) / 2 (= 보정 때 잡은 관절 범위의 가운데)
            so101_new_calib.urdf도 "관절 범위의 가운데 = 0 rad" 규약이라 기본 영점이 같다.
      s_j : 방향 (+1/−1). 실물과 시뮬레이션을 나란히 놓고 관절마다 같은 방향으로 도는지 보고 정한다.
      o_j : 영점 보정 [rad]. 같은 자세에서 시뮬레이션 각도와 차이가 나면 넣는다 (기본 0).
      4096 tick = 1 회전 (STS3215 12-bit 엔코더) → 1 tick = 0.0879° = 0.001534 rad
그리퍼 (leader는 손잡이 방아쇠라 행정이 다르므로 비율로 맞춘다)
    p = clip((raw − range_min) / (range_max − range_min), 0, 1)
    q_gripper = g_closed + p · (g_open − g_closed)

소스
  --ros-args -p source:=lerobot  : 실물 leader arm (LeRobot 설치 필요, README 6절)
  --ros-args -p source:=fake     : 장비 없이 시험 (관절마다 느린 사인파 원시값)
"""
from __future__ import annotations

import json
import math

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from sensor_msgs.msg import JointState

from so101_control.trajectory import ALL

TICKS_PER_REV = 4096


def ticks_to_rad(raw: dict, calib: dict, mapping: dict, limits: dict) -> dict:
    """원시값 → 관절각 [rad]. 위 docstring의 변환식."""
    out = {}
    for name in ALL:
        r = float(raw[name])
        c = calib[name]
        m = mapping[name]
        if name == 'gripper':
            p = (r - c['range_min']) / max(c['range_max'] - c['range_min'], 1)
            if m.get('sign', 1) < 0:
                p = 1.0 - p
            p = min(max(p, 0.0), 1.0)
            q = m['closed'] + p * (m['open'] - m['closed'])
        else:
            center = (c['range_min'] + c['range_max']) / 2.0
            q = m.get('sign', 1) * (r - center) * 2 * math.pi / TICKS_PER_REV + m.get('offset', 0.0)
        lo, hi = limits[name]
        out[name] = min(max(q, lo), hi)
    return out


class FakeSource:
    """장비 없이 시험: 관절마다 다른 주기로 영점 ±400 tick(±35°)을 오간다."""

    def __init__(self, calib):
        self.calib = calib
        self.t0 = None

    def read(self, t):
        if self.t0 is None:
            self.t0 = t
        s = t - self.t0
        raw = {}
        for i, n in enumerate(ALL):
            c = self.calib[n]
            mid = (c['range_min'] + c['range_max']) / 2
            amp = 0.45 * (c['range_max'] - c['range_min']) if n == 'gripper' else 400
            raw[n] = int(mid + amp * math.sin(2 * math.pi * s / (6.0 + 1.5 * i)))
        return raw


class LeRobotSource:
    """LeRobot SO101Leader로 원시값을 읽는다 (보정값 변환은 이 노드가 직접 한다)."""

    def __init__(self, port, robot_id):
        from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig
        self.leader = SO101Leader(SO101LeaderConfig(port=port, id=robot_id))
        self.leader.connect(calibrate=False)

    def read(self, t):
        pos = self.leader.bus.sync_read('Present_Position', normalize=False)
        return {n: int(pos[n]) for n in ALL}


class LeaderTeleop(Node):
    def __init__(self):
        super().__init__('leader_teleop')
        dp = self.declare_parameter
        source = dp('source', 'fake').value
        calib_file = dp('calibration_file', '').value      # LeRobot 보정 JSON
        mapping_file = dp('mapping_file', '').value        # 방향·영점·그리퍼 대응 (config/leader_mapping.yaml)
        urdf_limits = dp('limits_file', '').value          # config/so101_limits.yaml
        self.alpha = dp('smoothing', 0.5).value            # 1차 저역통과 (1 = 끔)
        rate = dp('rate_hz', 30.0).value
        with open(mapping_file, encoding='utf-8') as f:
            self.mapping = yaml.safe_load(f)['joints']
        with open(urdf_limits, encoding='utf-8') as f:
            self.limits = {k: tuple(v) for k, v in yaml.safe_load(f)['limits_rad'].items()}
        if calib_file:
            with open(calib_file, encoding='utf-8') as f:
                self.calib = json.load(f)
        else:
            self.get_logger().warn('보정 파일 없음 → 기본값(범위 0~4095, 영점 2047) 사용')
            self.calib = {n: {'range_min': 0, 'range_max': 4095} for n in ALL}
        if source == 'lerobot':
            self.src = LeRobotSource(dp('port', '/dev/ttyACM0').value, dp('leader_id', 'leader').value)
        else:
            self.src = FakeSource(self.calib)
        self.pub = self.create_publisher(JointState, '/so101/joint_command/teleop', 10)
        self.raw_pub = self.create_publisher(JointState, '/so101/leader_raw', 10)
        self.q = None
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(f'leader 원격조작 시작: source = {source}, {rate} Hz')

    def tick(self):
        t = self.get_clock().now().nanoseconds * 1e-9
        raw = self.src.read(t)
        q = ticks_to_rad(raw, self.calib, self.mapping, self.limits)
        qv = np.array([q[n] for n in ALL])
        self.q = qv if self.q is None else self.alpha * qv + (1 - self.alpha) * self.q
        stamp = self.get_clock().now().to_msg()
        rmsg = JointState(name=list(ALL), position=[float(raw[n]) for n in ALL])
        rmsg.header.stamp = stamp
        self.raw_pub.publish(rmsg)
        msg = JointState(name=list(ALL), position=[float(v) for v in self.q])
        msg.header.stamp = stamp
        self.pub.publish(msg)


def main():
    rclpy.init()
    rclpy.spin(LeaderTeleop())


if __name__ == '__main__':
    main()
