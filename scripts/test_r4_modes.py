#!/usr/bin/env python3
"""R4 시험 (장비 없이): leader_teleop(fake) → command_mux → Isaac SO-101, 모드 분리 확인.

미리 띄울 것: sim/run_sim.sh, bringup.launch.py, 그리고
  ros2 run so101_control leader_teleop --ros-args -p source:=fake -p use_sim_time:=true \
       -p mapping_file:=config/leader_mapping.yaml -p limits_file:=config/so101_limits.yaml
결과는 logs/r4_test.txt에도 저장. 실물 leader arm 시험(방향·각도 일치)은 장비 연결 후 README 6절 절차로 한다.
"""
import sys
import time

import numpy as np
import rclpy
from logistics_interfaces.srv import SetMode
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']


def main():
    rclpy.init()
    n = Node('test_r4', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=True)])
    hist_cmd, hist_js = [], []
    st = {'teleop_in': 0}

    def on_cmd(m):
        hist_cmd.append((n.get_clock().now().nanoseconds * 1e-9, np.array(m.position[:6])))

    def on_js(m):
        hist_js.append((n.get_clock().now().nanoseconds * 1e-9, np.array(m.position[:6])))

    n.create_subscription(JointState, '/so101/joint_command', on_cmd, 50)
    n.create_subscription(JointState, '/so101/joint_states', on_js, 50)
    n.create_subscription(JointState, '/so101/joint_command/teleop', lambda m: st.__setitem__('teleop_in', st['teleop_in'] + 1), 50)
    mode = n.create_client(SetMode, '/so101/set_mode')
    pnp = n.create_client(Trigger, '/so101/run_pick_place')
    out = []

    def log(s):
        print(s, flush=True)
        out.append(s)

    def call(cli, req):
        cli.wait_for_service(timeout_sec=10)
        f = cli.call_async(req)
        rclpy.spin_until_future_complete(n, f, timeout_sec=5)
        return f.result()

    def spin_for(d):
        t_end = n.get_clock().now().nanoseconds * 1e-9 + d
        while n.get_clock().now().nanoseconds * 1e-9 < t_end:
            rclpy.spin_once(n, timeout_sec=0.05)

    spin_for(1.0)
    log('== R4-1 teleop 모드 전환 ==')
    r = call(mode, SetMode.Request(mode='teleop'))
    log(f'  set_mode teleop → {r.success} "{r.message}"')
    hist_cmd.clear()
    hist_js.clear()
    spin_for(12.0)
    log(f'  leader 명령 수신 {st["teleop_in"]}개, /so101/joint_command 전달 {len(hist_cmd)}개')
    # 추종 오차: 명령 시각 t의 명령과 t + lag의 실제 값 비교, lag를 0~0.5 s에서 찾는다
    tc = np.array([h[0] for h in hist_cmd])
    qc = np.stack([h[1] for h in hist_cmd])
    tj = np.array([h[0] for h in hist_js])
    qj = np.stack([h[1] for h in hist_js])
    best = None
    for lag in np.arange(0.0, 0.5, 0.0333):
        qi = np.stack([np.interp(tc + lag, tj, qj[:, k]) for k in range(6)], axis=1)
        mask = (tc + lag < tj[-1]) & (tc > tc[0] + 2.0)   # 모드 전환 직후 2 s(준비 자세 → leader 자세 이동)는 제외
        err = np.abs(qi[mask] - qc[mask])
        rms = float(np.sqrt((err[:, :5] ** 2).mean()))
        if best is None or rms < best[1]:
            best = (lag, rms, err.max(axis=0))
    jump = np.abs(qc[0] - np.interp(tc[0], tj, qj[:, 0]) * 0 - qj[np.searchsorted(tj, tc[0]) - 1])
    log(f'  전환 직후 첫 명령과 당시 실제 자세 차이 [deg] {np.round(np.degrees(jump), 1).tolist()}')
    log(f'  정상 상태 (전환 2 s 이후) 추종: 지연 약 {best[0] * 1000:.0f} ms에서 팔 관절 RMS 오차 {np.degrees(best[1]):.2f}°, '
        f'관절별 최대 오차 [deg] {np.round(np.degrees(best[2]), 2).tolist()}')
    log(f'  명령 범위 [deg] {np.round(np.degrees(qc.max(0) - qc.min(0)), 1).tolist()} (관절마다 다른 주기의 사인파)')
    log('== R4-2 teleop 모드에서 경로점 실행 요청 ==')
    r = call(pnp, Trigger.Request())
    log(f'  run_pick_place → {r.success} "{r.message}"')
    log('== R4-3 waypoint 모드로 돌아가 경로점 실행, 실행 중 teleop 전환 요청 ==')
    r = call(mode, SetMode.Request(mode='waypoint'))
    log(f'  set_mode waypoint → {r.success} "{r.message}"')
    spin_for(0.5)
    r = call(pnp, Trigger.Request())
    log(f'  run_pick_place → {r.success} "{r.message}"')
    spin_for(3.0)
    r = call(mode, SetMode.Request(mode='teleop'))
    log(f'  실행 중 set_mode teleop → {r.success} "{r.message}"')
    spin_for(17.0)
    r = call(mode, SetMode.Request(mode='teleop'))
    log(f'  실행 끝난 뒤 set_mode teleop → {r.success} "{r.message}"')
    r = call(mode, SetMode.Request(mode='waypoint'))
    log(f'  set_mode waypoint → {r.success} "{r.message}"')
    with open(sys.argv[1] if len(sys.argv) > 1 else 'logs/r4_test.txt', 'w', encoding='utf-8') as f:
        f.write(time.strftime('# %Y-%m-%d %H:%M:%S (source=fake)\n') + '\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
