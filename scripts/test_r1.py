#!/usr/bin/env python3
"""R1 시험: LED 3색, 저수준(바퀴 각속도) 제어, 고수준(cmd_vel) 제어, 카메라 토픽.

미리 띄울 것: sim/run_sim.sh, ros2 launch logistics_mission bringup.launch.py mission:=false
이동량은 평가 전용 ground truth(/sim/ground_truth/duckie_bed)로 잰다. 결과는 logs/r1_test.txt에도 저장.
"""
import math
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from logistics_interfaces.srv import SetLED
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray

import os
import yaml
_ROOT = os.environ.get('LOGISTICS_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_D = yaml.safe_load(open(os.path.join(_ROOT, 'config', 'layout.yaml'), encoding='utf-8'))['duckiebot']
R, L = _D['wheel_radius'], _D['wheel_base']
BED_X = _D['bed_center_x']   # 적재함 중심은 바퀴 축 뒤 0.04 m → 바퀴 축 위치로 바꿔서 잰다


class T(Node):
    def __init__(self):
        super().__init__('test_r1', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.pose = None
        self.wheel = None
        self.images = 0
        self.create_subscription(PoseStamped, '/sim/ground_truth/duckie_bed', self.on_pose, 10)
        self.create_subscription(JointState, '/duckie/wheel_states', lambda m: setattr(self, 'wheel', list(m.velocity)), 10)
        self.create_subscription(Image, '/duckie/camera/image_raw', self.on_img, 2)
        self.wheel_pub = self.create_publisher(Float64MultiArray, '/duckie/wheel_cmd', 10)
        self.twist_pub = self.create_publisher(Twist, '/duckie/cmd_vel', 10)
        self.led = self.create_client(SetLED, '/duckie_led_control')
        self.img_shape = None

    def on_img(self, m):
        self.images += 1
        self.img_shape = (m.width, m.height, m.encoding)

    def on_pose(self, m):
        q = m.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        x = m.pose.position.x - BED_X * math.cos(yaw)
        y = m.pose.position.y - BED_X * math.sin(yaw)
        self.pose = (x, y, yaw)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_for(self, dur, fn=None):
        t_end = self.now() + dur
        while self.now() < t_end:
            if fn:
                fn()
            rclpy.spin_once(self, timeout_sec=0.05)


def main():
    rclpy.init()
    n = T()
    out = []

    def log(s):
        print(s, flush=True)
        out.append(s)

    # 넓은 출발 위치에서 시작한다 (도킹 위치에서 돌리면 작업대에 부딪힌다). /sim/reset 빈 배열 = 출발 위치
    reset_pub = n.create_publisher(Float64MultiArray, '/sim/reset', 10)
    t_wait = time.time()
    while reset_pub.get_subscription_count() == 0 and time.time() - t_wait < 10:
        rclpy.spin_once(n, timeout_sec=0.1)
    n.spin_for(0.5)
    reset_pub.publish(Float64MultiArray(data=[]))
    n.spin_for(2.0)
    while n.pose is None:
        rclpy.spin_once(n, timeout_sec=0.1)
    log(f'출발 위치 (바퀴 축): ({n.pose[0]:.3f}, {n.pose[1]:.3f}, {math.degrees(n.pose[2]):.1f}°), r = {R} m, L = {L} m')
    log('== R1-1 LED 서비스 ==')
    n.led.wait_for_service(timeout_sec=5)
    for c in ('red', 'green', 'blue', 'purple', 'off'):
        fut = n.led.call_async(SetLED.Request(color=c))
        rclpy.spin_until_future_complete(n, fut, timeout_sec=3)
        r = fut.result()
        log(f'  color={c:6s} → success={r.success} message="{r.message}"')
        n.spin_for(0.5)

    log('== R1-2 카메라 토픽 ==')
    k0 = n.images
    n.spin_for(2.0)
    log(f'  /duckie/camera/image_raw {n.img_shape}, 시뮬 2 s 동안 {n.images - k0}장 → {(n.images - k0) / 2:.1f} Hz')

    def run_wheels(wl, wr, dur):
        p0 = n.pose
        n.spin_for(dur, lambda: n.wheel_pub.publish(Float64MultiArray(data=[wl, wr])))
        meas = list(n.wheel)
        n.spin_for(1.0, lambda: n.wheel_pub.publish(Float64MultiArray(data=[0.0, 0.0])))
        return p0, n.pose, meas

    def report(name, p0, p1, exp_d, exp_dyaw, meas=None):
        d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        dyaw = math.degrees(math.atan2(math.sin(p1[2] - p0[2]), math.cos(p1[2] - p0[2])))
        log(f'  {name}: 이동 {d:.3f} m (기대 {exp_d:.3f}), 회전 {dyaw:+.1f}° (기대 {exp_dyaw:+.1f})'
            + (f', 바퀴 실측 ω = [{meas[0]:.2f}, {meas[1]:.2f}] rad/s' if meas else ''))

    log('== R1-3 저수준: 좌우 바퀴 각속도 따로 명령 (/duckie/wheel_cmd) ==')
    p0, p1, m = run_wheels(4.0, 4.0, 2.0)
    report('ω_L = ω_R = 4 rad/s, 2 s (직진)', p0, p1, 4.0 * R * 2.0, 0.0, m)
    p0, p1, m = run_wheels(-2.0, 2.0, 2.0)
    report('ω_L = −2, ω_R = +2 rad/s, 2 s (제자리 좌회전)', p0, p1, 0.0, math.degrees(2 * 2.0 * R / L * 2.0), m)
    p0, p1, m = run_wheels(0.0, 3.0, 1.0)
    report('ω_L = 0, ω_R = 3 rad/s, 1 s (왼쪽 바퀴 고정)', p0, p1, 2 * (L / 2) * math.sin(3.0 * R / L / 2), math.degrees(3.0 * R / L), m)

    def run_twist(v, w, dur):
        p0 = n.pose
        t = Twist()
        t.linear.x, t.angular.z = v, w
        n.spin_for(dur, lambda: n.twist_pub.publish(t))
        n.spin_for(1.0, lambda: n.twist_pub.publish(Twist()))
        return p0, n.pose

    log('== R1-4 고수준: cmd_vel (v [m/s], ω [rad/s]) → diff_drive ==')
    p0, p1 = run_twist(0.10, 0.0, 3.0)
    report('v = 0.10, ω = 0, 3 s (전진)', p0, p1, 0.30, 0.0)
    p0, p1 = run_twist(0.0, 1.0, math.pi / 2)
    report('v = 0, ω = +1.0, π/2 s (반시계 90°)', p0, p1, 0.0, 90.0)
    p0, p1 = run_twist(0.0, -1.0, math.pi / 2)
    report('v = 0, ω = −1.0, π/2 s (시계 90°)', p0, p1, 0.0, -90.0)
    p0, p1 = run_twist(0.0, 0.0, 2.0)
    report('v = 0, ω = 0, 2 s (정지)', p0, p1, 0.0, 0.0)
    with open(sys.argv[1] if len(sys.argv) > 1 else 'logs/r1_test.txt', 'w', encoding='utf-8') as f:
        f.write(time.strftime('# %Y-%m-%d %H:%M:%S\n') + '\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
