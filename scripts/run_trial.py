#!/usr/bin/env python3
"""시험 한 번 실행: 장면 초기화 → 기록 시작 → 실행 → 판정 → summary.json.

  python3 scripts/run_trial.py --kind A --id A-01 [--start X Y YAW]       # 라인 추종·정지선 정지 (R2)
  python3 scripts/run_trial.py --kind B --id B-01                          # 도킹 자세에서 경로점 적재 (R3)
  python3 scripts/run_trial.py --kind I --id I-01 [--start X Y YAW]       # 통합 미션 1~5단계 (R6)

미리 띄울 것: sim/run_sim.sh, ros2 launch logistics_mission bringup.launch.py auto_start:=false
이 스크립트는 시험 진행만 맡는다 (/sim/reset, /eval/trial, 시작 신호). 주행·적재 판단에는 관여하지 않는다.
"""
import argparse
import json
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger

DOCK_AXLE = (1.30, 1.29, 90.0)   # 적재함 중심이 도킹 목표 (1.30, 1.25)에 오는 Duckiebot 자세 (바퀴 축 = 적재함 + 0.04 m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['A', 'B', 'I'], required=True)
    ap.add_argument('--id', required=True)
    import yaml
    root0 = os.environ.get('LOGISTICS_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    st0 = yaml.safe_load(open(os.path.join(root0, 'config', 'layout.yaml'), encoding='utf-8'))['duckiebot']['start']
    ap.add_argument('--start', nargs=3, type=float, default=[st0['x'], st0['y'], st0['yaw_deg']],
                    help='바퀴 축 중심 x, y, 방향 deg (기본: layout.yaml duckiebot.start)')
    ap.add_argument('--bed-offset', nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=('ALONG', 'ACROSS', 'YAW_DEG'),
                    help='B 시험: 도킹 목표에서 일부러 어긋나게 세움 (허용 오차 확인용, m·m·deg)')
    ap.add_argument('--inject', action='store_true',
                    help='I 시험: 중복·상태 불일치 신호를 일부러 주입 (주행 중 loaded, 적재 중 arrived, 완료 후 loaded)')
    ap.add_argument('--timeout', type=float, default=120.0, help='시뮬 시간 [s]')
    ap.add_argument('--root', default=os.environ.get('LOGISTICS_ROOT', '.'))
    args = ap.parse_args()

    rclpy.init()
    n = Node('trial_runner', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=True)])
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    reset_pub = n.create_publisher(Float64MultiArray, '/sim/reset', 10)
    trial_pub = n.create_publisher(String, '/eval/trial', latched)
    enable_pub = n.create_publisher(Bool, '/duckie/drive_enable', latched)
    st = {'follower': '', 'mission': '', 'segment': '', 'bed': None, 'left_arrived': False}
    def on_follower(m):
        st['follower'] = m.data
        if m.data != 'ARRIVED':
            st['left_arrived'] = True
    n.create_subscription(String, '/duckie/follower_state', on_follower, latched)
    from geometry_msgs.msg import PoseStamped
    n.create_subscription(PoseStamped, '/sim/ground_truth/duckie_bed',
                          lambda m: st.__setitem__('bed', (m.pose.position.x, m.pose.position.y)), 10)
    n.create_subscription(String, '/mission/state', lambda m: st.__setitem__('mission', m.data), latched)
    n.create_subscription(String, '/so101/waypoint_segment', lambda m: st.__setitem__('segment', m.data), 10)
    pnp = n.create_client(Trigger, '/so101/run_pick_place')
    start_cli = n.create_client(Trigger, '/mission/start')

    def now():
        return n.get_clock().now().nanoseconds * 1e-9

    def spin_for(d):
        t_end = now() + d
        while now() < t_end:
            rclpy.spin_once(n, timeout_sec=0.05)

    def call(cli):
        cli.wait_for_service(timeout_sec=10)
        fut = cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(n, fut, timeout_sec=5)
        r = fut.result()
        print(f'  {cli.srv_name}: {r.success} {r.message}', flush=True)
        return r

    # 새로 만든 퍼블리셔는 DDS 연결이 끝나기 전에 보내면 메시지가 사라진다 → 구독자 연결을 기다린다
    t_wait = time.time()
    while (reset_pub.get_subscription_count() == 0 or enable_pub.get_subscription_count() == 0) and time.time() - t_wait < 10:
        rclpy.spin_once(n, timeout_sec=0.1)
    spin_for(0.5)
    enable_pub.publish(Bool(data=False))
    spin_for(0.3)
    import math
    if args.kind == 'B':
        al, ac, dy = args.bed_offset            # 적재함 중심 기준 진행·횡(왼쪽 +) 어긋남
        yaw = math.radians(DOCK_AXLE[2] + dy)
        bx = 1.30 + al * math.cos(math.radians(90)) - ac * math.sin(math.radians(90))
        by = 1.25 + al * math.sin(math.radians(90)) + ac * math.cos(math.radians(90))
        start = [bx + 0.04 * math.cos(yaw), by + 0.04 * math.sin(yaw), DOCK_AXLE[2] + dy]
    else:
        start = args.start
    expect = (start[0] - 0.04 * math.cos(math.radians(start[2])), start[1] - 0.04 * math.sin(math.radians(start[2])))
    for attempt in range(3):            # 초기화가 실제로 됐는지 적재함 위치로 확인
        reset_pub.publish(Float64MultiArray(data=[float(v) for v in start]))
        spin_for(2.0)                   # 장면이 가라앉을 때까지
        if st['bed'] and math.dist(st['bed'], expect) < 0.02:
            break
        print(f'  초기화 확인 실패 (적재함 {st["bed"]}, 기대 {expect}) → 다시 보냄', flush=True)
    else:
        raise SystemExit('초기화 실패')
    print(f'[{args.id}] 초기화: Duckiebot {start}', flush=True)
    st['left_arrived'] = st['follower'] != 'ARRIVED'
    trial_pub.publish(String(data=args.id))
    spin_for(0.5)
    t0 = now()
    if args.kind == 'A':
        enable_pub.publish(Bool(data=True))
        done = lambda: st['left_arrived'] and st['follower'] == 'ARRIVED'      # noqa: E731
    elif args.kind == 'B':
        call(pnp)
        done = lambda: st['segment'] == 'done'          # noqa: E731
    else:
        call(start_cli)
        done = lambda: st['mission'] in ('DONE', 'STOP')  # noqa: E731
    inj_arr = n.create_publisher(Bool, '/mission/arrived', 10)
    inj_load = n.create_publisher(Bool, '/mission/loaded', 10)
    injected = set()

    def inject():
        if not args.inject:
            return
        if 'loaded_while_driving' not in injected and st['mission'] == 'FOLLOW' and now() - t0 > 3.0:
            injected.add('loaded_while_driving')
            print('  [주입] 주행 중 /mission/loaded', flush=True)
            inj_load.publish(Bool(data=True))
        if 'arrived_dup' not in injected and st['mission'] == 'LOADING':
            injected.add('arrived_dup')
            print('  [주입] 적재 중 /mission/arrived 중복', flush=True)
            inj_arr.publish(Bool(data=True))

    while not done() and now() - t0 < args.timeout:
        rclpy.spin_once(n, timeout_sec=0.05)
        inject()
    if args.inject and st['mission'] == 'DONE':
        print('  [주입] 완료 후 /mission/loaded 중복', flush=True)
        inj_load.publish(Bool(data=True))
    print(f'[{args.id}] 종료 조건: follower={st["follower"]} mission={st["mission"]} segment={st["segment"]}, '
          f'시뮬 {now() - t0:.1f} s', flush=True)
    spin_for(4.0)                       # 판정(정지 0.5 s 뒤 도킹, 적재 3 s 뒤 큐브)이 끝나도록
    enable_pub.publish(Bool(data=False))
    trial_pub.publish(String(data=''))  # 시험 닫기 → summary.json
    spin_for(1.0)
    path = os.path.join(args.root, 'logs', 'trials', args.id, 'summary.json')
    for _ in range(20):
        if os.path.exists(path):
            break
        time.sleep(0.2)
    if os.path.exists(path):
        s = json.load(open(path, encoding='utf-8'))
        print(json.dumps({k: s[k] for k in ('times', 'dock', 'cube', 'dock_ok', 'cube_ok', 'line_lost_frames',
                                             'max_abs_error_px', 'final_mission_state')}, ensure_ascii=False, indent=1))
    else:
        print('summary.json 없음', flush=True)


if __name__ == '__main__':
    main()
