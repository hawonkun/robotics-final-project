"""영상처리 라인 추종 + 정지선 도킹 정지 노드 (R2, 통합 미션 1~3단계).

상태
  IDLE      주행 허용 전 (/duckie/drive_enable = false). 정지.
  SEARCH    라인 없음 → 전진하지 않고 제자리 회전 (마지막으로 본 쪽으로)
  FOLLOW    ω = −Kp·e − Kd·de/dt,  v = v_follow·max(v_min_frac, 1 − |e|/(W/2))   (e > 0: 라인이 화면 오른쪽)
  APPROACH  정지선 검출 → 정지선 행이 approach_row에서 stop_row_target으로 내려오는 동안 v를 v_approach까지 선형 감속
  ARRIVED   정지선 행 ≥ stop_row_target → 정지, /mission/arrived 1회 발행. 다시 허용될 때까지 정지 유지.

입력은 카메라 영상뿐 (ground truth 위치를 쓰지 않는다).
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32MultiArray, String

from duckie_control.vision import VisionParams, detect, draw_debug


class LineFollower(Node):
    def __init__(self):
        super().__init__('line_follower')
        dp = self.declare_parameter
        self.vp = VisionParams(
            roi_top_frac=dp('roi_top_frac', 0.5).value,
            black_v_max=dp('black_v_max', 130).value,
            black_s_max=dp('black_s_max', 80).value,
            min_line_pixels=dp('min_line_pixels', 150).value,
            red_h_low=dp('red_h_low', 10).value,
            red_h_high=dp('red_h_high', 170).value,
            red_s_min=dp('red_s_min', 90).value,
            red_v_min=dp('red_v_min', 70).value,
            red_min_width_frac=dp('red_min_width_frac', 0.25).value,
            red_min_rows=dp('red_min_rows', 3).value,
        )
        self.kp = dp('kp', 0.008).value                 # rad/s per px (조정 실험 docs/파라미터_조정실험.md)
        self.kd = dp('kd', 0.0008).value                # rad/s per (px/s)
        self.v_follow = dp('v_follow', 0.20).value      # m/s (kp/v = 0.04: 급커브 이탈 17.7 mm)
        self.v_min_frac = dp('v_min_frac', 0.4).value   # 오차가 클 때 v_follow의 최저 비율
        self.v_approach = dp('v_approach', 0.04).value  # m/s
        self.w_max = dp('w_max', 2.0).value             # rad/s
        self.w_search = dp('w_search', 0.8).value       # rad/s
        self.approach_row = dp('approach_row', 60.0).value
        # 정지 기준 행: 도킹 자세 영상의 정지선 행은 112 (카메라 기하 계산값과 같음). 그런데 영상→명령 지연(약 3프레임) 동안
        # 더 나가서 평균 +10.3 mm 지나쳤다 (1차 시험). 105로 바꾸자 평균 −7.5 mm (2차 시험).
        # 두 측정으로 선형 보정: 2.54 mm/행 → 오차 0인 기준 행 = 105 + 7.5/2.54 ≈ 108.
        self.stop_row_target = dp('stop_row_target', 108.0).value
        self.enabled = dp('auto_enable', False).value
        self.debug_every = dp('debug_every', 2).value
        # 조향·속도 값은 실행 중에도 바꿀 수 있다 (파라미터 조정 실험: ros2 param set /line_follower kp 0.006)
        self.add_on_set_parameters_callback(self.on_params)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.cmd_pub = self.create_publisher(Twist, '/duckie/cmd_vel', 10)
        self.state_pub = self.create_publisher(String, '/duckie/follower_state', latched)
        self.arrived_pub = self.create_publisher(Bool, '/mission/arrived', 10)
        self.meas_pub = self.create_publisher(Float32MultiArray, '/duckie/line_measure', 10)
        self.dbg_pub = self.create_publisher(Image, '/duckie/line_debug', 2)
        self.create_subscription(Image, '/duckie/camera/image_raw', self.on_image, 2)
        self.create_subscription(Bool, '/duckie/drive_enable', self.on_enable, latched)

        self.state = ''
        self.prev_e, self.prev_t, self.last_e = 0.0, None, 0.0
        self.frame = 0
        self.set_state('SEARCH' if self.enabled else 'IDLE')
        self.get_logger().info(f'라인 추종 시작 (enabled={self.enabled}), kp = {self.kp}, kd = {self.kd}, v = {self.v_follow}, '
                               f'v_min_frac = {self.v_min_frac}, 정지 기준 행 = {self.stop_row_target}')

    TUNABLE = ('kp', 'kd', 'v_follow', 'v_min_frac', 'v_approach', 'w_max', 'w_search', 'approach_row', 'stop_row_target')

    def on_params(self, params):
        for prm in params:
            if prm.name in self.TUNABLE:
                setattr(self, prm.name, float(prm.value))
                self.get_logger().info(f'파라미터 변경: {prm.name} = {prm.value}')
        return SetParametersResult(successful=True)

    def set_state(self, s):
        if s != self.state:
            self.get_logger().info(f'상태 {self.state or "-"} → {s}')
            self.state = s
            self.state_pub.publish(String(data=s))

    def on_enable(self, msg):
        if msg.data and not self.enabled:
            self.enabled = True
            self.prev_t = None
            self.set_state('SEARCH')
        elif not msg.data and self.enabled:
            self.enabled = False
            self.publish_cmd(0.0, 0.0)
            self.set_state('IDLE')

    def publish_cmd(self, v, w):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.cmd_pub.publish(t)

    def on_image(self, msg):
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        res = detect(rgb, self.vp)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        w_img = msg.width
        v = w = 0.0

        if not self.enabled or self.state in ('IDLE', 'ARRIVED'):
            if self.enabled:
                self.publish_cmd(0.0, 0.0)          # 도착 후 정지 유지
        elif not res.line_found:
            # 라인을 놓침: 전진하지 않고 마지막으로 본 쪽으로 제자리 회전
            self.set_state('SEARCH')
            w = -math.copysign(self.w_search, self.last_e) if self.last_e != 0 else self.w_search
            self.prev_t = None
            self.publish_cmd(0.0, w)
        else:
            e = res.error_px
            de = 0.0 if self.prev_t is None or t <= self.prev_t else (e - self.prev_e) / (t - self.prev_t)
            self.prev_e, self.prev_t, self.last_e = e, t, e
            w = float(np.clip(-self.kp * e - self.kd * de, -self.w_max, self.w_max))
            v = self.v_follow * max(self.v_min_frac, 1.0 - abs(e) / (w_img / 2.0))
            if res.stop_found and res.stop_row >= self.approach_row:
                self.set_state('APPROACH')
            elif self.state == 'SEARCH':
                self.set_state('FOLLOW')
            if self.state == 'APPROACH':
                if res.stop_found and res.stop_row >= self.stop_row_target:
                    v, w = 0.0, 0.0
                    self.publish_cmd(0.0, 0.0)
                    self.set_state('ARRIVED')
                    self.arrived_pub.publish(Bool(data=True))
                    self.get_logger().info(f'정지선 도착: 정지선 행 {res.stop_row:.1f} ≥ {self.stop_row_target}')
                else:
                    row = res.stop_row if res.stop_found else self.approach_row
                    k = np.clip((self.stop_row_target - row) / (self.stop_row_target - self.approach_row), 0.0, 1.0)
                    v = min(v, self.v_approach + (self.v_follow - self.v_approach) * k)
            if self.state != 'ARRIVED':
                self.publish_cmd(v, w)

        self.meas_pub.publish(Float32MultiArray(data=[
            float(res.line_found), float(res.error_px), float(res.stop_found), float(res.stop_row),
            float(v), float(w), float(res.n_black)]))
        self.frame += 1
        if self.debug_every and self.frame % self.debug_every == 0 and self.dbg_pub.get_subscription_count() > 0:
            dbg = draw_debug(rgb, res, self.vp, self.state, self.stop_row_target)
            out = Image()
            out.header = msg.header
            out.height, out.width, out.encoding, out.step = msg.height, msg.width, 'rgb8', msg.width * 3
            out.data = dbg.tobytes()
            self.dbg_pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(LineFollower())


if __name__ == '__main__':
    main()
