"""시험 기록·판정 노드 (평가 전용: ground truth를 여기서만 구독하고, 어떤 제어 명령도 내지 않는다).

/eval/trial (std_msgs/String) 으로 시험 ID를 받으면 이전 시험을 닫고 새 폴더를 연다:
  logs/trials/<ID>/timeline.csv   10 Hz: 미션·주행 상태, 적재함·큐브 실제 위치, 영상처리 측정값, v·ω
                   joints.csv     SO-101 관절 명령과 실제 값 (명령이 올 때마다)
                   events.txt     미션 이벤트 로그
                   summary.json   단계별 시각, 정지 오차(진행·횡·방향), 큐브 최종 위치, 성공 판정

판정
  도킹: 정지 0.5 s 뒤 적재함 중심의 오차 |진행| ≤ tol_along, |횡| ≤ tol_across, |방향| ≤ tol_yaw
  적재: 경로점 실행이 끝나고 settle 시간(기본 3 s) 뒤 큐브 중심이 적재함 안쪽(±bed_inner/2)·바닥 위에 있고,
        마지막 1 s 동안 1 cm 넘게 움직이지 않았으면 성공 (그리퍼를 연 뒤에도 그대로 있음)
"""
import csv
import json
import math
import os
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float32MultiArray, String


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Evaluator(Node):
    def __init__(self):
        super().__init__('evaluator')
        dp = self.declare_parameter
        self.out_root = dp('out_dir', 'logs/trials').value
        self.dock = dp('dock_bed_center', [1.30, 1.25]).value
        self.dock_yaw = math.radians(dp('dock_yaw_deg', 90.0).value)
        self.tol = (dp('tol_along', 0.025).value, dp('tol_across', 0.025).value, math.radians(dp('tol_yaw_deg', 10.0).value))
        self.bed_inner = dp('bed_inner', 0.102).value
        self.bed_floor = dp('bed_floor_z', 0.075).value
        self.settle = dp('settle_time', 3.0).value
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/eval/trial', self.on_trial, latched)
        self.create_subscription(PoseStamped, '/sim/ground_truth/duckie_bed', self.on_bed, 10)
        self.create_subscription(PoseStamped, '/sim/ground_truth/cube', self.on_cube, 10)
        self.create_subscription(String, '/mission/state', self.on_mstate, latched)
        self.create_subscription(String, '/mission/event', self.on_event, 50)
        self.create_subscription(String, '/duckie/follower_state', self.on_fstate, latched)
        self.create_subscription(Float32MultiArray, '/duckie/line_measure', self.on_meas, 10)
        self.create_subscription(Bool, '/mission/arrived', self.on_arrived, 10)
        self.create_subscription(String, '/so101/waypoint_segment', self.on_segment, 10)
        self.create_subscription(JointState, '/so101/joint_command', self.on_cmd, 10)
        self.create_subscription(JointState, '/so101/joint_states', self.on_js, 10)
        self.trial = None
        self.bed = self.cube = None
        self.mstate = self.fstate = ''
        self.meas = [0.0] * 7
        self.q_meas = [0.0] * 6
        self.pending = []      # (실행 시각, 함수)
        self.create_timer(0.1, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---------------- 시험 열고 닫기
    def on_trial(self, msg):
        self.close_trial()
        tid = msg.data
        if not tid:          # 빈 ID = 현재 시험만 닫기
            return
        d = os.path.join(self.out_root, tid)
        os.makedirs(d, exist_ok=True)
        self.trial = {
            'id': tid, 'dir': d, 'wall_start': time.strftime('%Y-%m-%d %H:%M:%S'), 't0': self.now(),
            'times': {}, 'dock': None, 'cube': None, 'line_lost_frames': 0, 'frames': 0,
            'max_abs_error_px': 0.0, 'cube_hist': [], 'cube_max_z': -1.0,
        }
        self.tl = open(os.path.join(d, 'timeline.csv'), 'w', newline='')
        self.tlw = csv.writer(self.tl)
        self.tlw.writerow(['t', 'mission_state', 'follower_state', 'bed_x', 'bed_y', 'bed_yaw_deg',
                           'cube_x', 'cube_y', 'cube_z', 'line_found', 'e_px', 'stop_found', 'stop_row', 'v', 'w'])
        self.jf = open(os.path.join(d, 'joints.csv'), 'w', newline='')
        self.jw = csv.writer(self.jf)
        names = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
        self.jw.writerow(['t'] + [f'cmd_{n}' for n in names] + [f'meas_{n}' for n in names])
        self.ev = open(os.path.join(d, 'events.txt'), 'w')
        self.get_logger().info(f'시험 시작: {tid} → {d}')

    def close_trial(self):
        if self.trial is None:
            return
        tr = self.trial
        summary = {k: tr[k] for k in ('id', 'wall_start', 'times', 'dock', 'cube', 'frames', 'line_lost_frames', 'max_abs_error_px')}
        summary['cube_max_z'] = tr['cube_max_z']
        summary['final_mission_state'] = self.mstate
        summary['dock_ok'] = bool(tr['dock'] and tr['dock']['ok'])
        summary['cube_ok'] = bool(tr['cube'] and tr['cube']['ok'])
        with open(os.path.join(tr['dir'], 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        for fh in (self.tl, self.jf, self.ev):
            fh.close()
        self.get_logger().info(f'시험 끝: {tr["id"]} dock_ok={summary["dock_ok"]} cube_ok={summary["cube_ok"]}')
        self.trial = None

    def mark(self, key):
        if self.trial is not None and key not in self.trial['times']:
            self.trial['times'][key] = round(self.now() - self.trial['t0'], 3)

    # ---------------- 구독
    def on_bed(self, m):
        self.bed = (m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation))

    def on_cube(self, m):
        self.cube = (m.pose.position.x, m.pose.position.y, m.pose.position.z)
        if self.trial is not None:
            self.trial['cube_max_z'] = max(self.trial['cube_max_z'], self.cube[2])

    def on_mstate(self, m):
        self.mstate = m.data
        self.mark(f'mission_{m.data}')
        if m.data in ('DONE', 'STOP') and self.trial is not None:
            self.pending.append((self.now() + self.settle + 0.5, self.close_trial))

    def on_event(self, m):
        if self.trial is not None:
            self.ev.write(m.data + '\n')
            self.ev.flush()

    def on_fstate(self, m):
        self.fstate = m.data
        self.mark(f'follower_{m.data}')

    def on_meas(self, m):
        self.meas = list(m.data)
        if self.trial is not None and self.fstate in ('SEARCH', 'FOLLOW', 'APPROACH'):
            self.trial['frames'] += 1
            if not m.data[0]:
                self.trial['line_lost_frames'] += 1
            else:
                self.trial['max_abs_error_px'] = max(self.trial['max_abs_error_px'], abs(float(m.data[1])))

    def on_arrived(self, m):
        self.mark('arrived')
        self.pending.append((self.now() + 0.5, self.eval_dock))

    def on_segment(self, m):
        self.mark(f'arm_{m.data}')
        if m.data == 'done':
            self.pending.append((self.now() + self.settle, self.eval_cube))

    def on_js(self, m):
        self.q_meas = list(m.position[:6])

    def on_cmd(self, m):
        if self.trial is not None:
            self.jw.writerow([f'{self.now():.3f}'] + [f'{v:.4f}' for v in m.position[:6]] + [f'{v:.4f}' for v in self.q_meas])

    # ---------------- 판정
    def eval_dock(self):
        if self.trial is None or self.bed is None:
            return
        x, y, yaw = self.bed
        dx, dy = x - self.dock[0], y - self.dock[1]
        c, s = math.cos(self.dock_yaw), math.sin(self.dock_yaw)
        along, across = c * dx + s * dy, -s * dx + c * dy
        dyaw = math.atan2(math.sin(yaw - self.dock_yaw), math.cos(yaw - self.dock_yaw))
        ok = abs(along) <= self.tol[0] and abs(across) <= self.tol[1] and abs(dyaw) <= self.tol[2]
        self.trial['dock'] = {'along_m': round(along, 4), 'across_m': round(across, 4), 'yaw_deg': round(math.degrees(dyaw), 2),
                              'bed_xy': [round(x, 4), round(y, 4)], 'ok': ok}
        self.get_logger().info(f'도킹 오차: 진행 {along*1000:+.1f} mm, 횡 {across*1000:+.1f} mm, 방향 {math.degrees(dyaw):+.2f}° → {"OK" if ok else "범위 밖"}')

    def eval_cube(self):
        if self.trial is None or self.bed is None or self.cube is None:
            return
        x, y, yaw = self.bed
        cx, cy, cz = self.cube
        c, s = math.cos(yaw), math.sin(yaw)
        rx, ry = c * (cx - x) + s * (cy - y), -s * (cx - x) + c * (cy - y)
        hist = self.trial['cube_hist'][-10:]
        moved = max((math.dist(h, self.cube) for h in hist), default=0.0)
        inside = abs(rx) < self.bed_inner / 2 and abs(ry) < self.bed_inner / 2 and self.bed_floor - 0.005 < cz < self.bed_floor + 0.04
        ok = inside and moved < 0.01
        self.trial['cube'] = {'rel_bed_xy_m': [round(rx, 4), round(ry, 4)], 'z_m': round(cz, 4),
                              'moved_last_1s_m': round(moved, 4), 'inside_bed': inside, 'ok': ok}
        self.get_logger().info(f'큐브: 적재함 기준 ({rx*1000:+.1f}, {ry*1000:+.1f}) mm, z = {cz:.3f} m → {"성공" if ok else "실패"}')

    def tick(self):
        t = self.now()
        due = [p for p in self.pending if p[0] <= t]
        self.pending = [p for p in self.pending if p[0] > t]
        for _, fn in due:
            fn()
        if self.trial is None:
            return
        if self.cube is not None:
            self.trial['cube_hist'].append(self.cube)
            self.trial['cube_hist'] = self.trial['cube_hist'][-20:]
        b = self.bed or (math.nan, math.nan, math.nan)
        cu = self.cube or (math.nan,) * 3
        self.tlw.writerow([f'{t - self.trial["t0"]:.2f}', self.mstate, self.fstate, f'{b[0]:.4f}', f'{b[1]:.4f}',
                           f'{math.degrees(b[2]):.2f}', f'{cu[0]:.4f}', f'{cu[1]:.4f}', f'{cu[2]:.4f}']
                          + [f'{v:.3f}' for v in self.meas[:6]])


def main():
    rclpy.init()
    node = Evaluator()
    try:
        rclpy.spin(node)
    finally:
        node.close_trial()


if __name__ == '__main__':
    main()
