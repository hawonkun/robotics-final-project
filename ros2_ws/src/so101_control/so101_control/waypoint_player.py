"""경로점 Pick-and-Place 실행 노드 (R3, 통합 미션 4단계).

시작 방법 (둘 중 하나, 실행 중이면 무시)
  - 서비스 /so101/run_pick_place (std_srvs/Trigger)   ← Part B-1 단독 시험
  - 토픽   /mission/load_start  (std_msgs/Bool, true)   ← mission manager의 적재 시작 명령
모드가 waypoint가 아니면 시작하지 않는다 (/so101/mode, 원격조작과 동시에 명령하지 않음).

실행: config/so101_waypoints.yaml의 ①~⑥ + 빠지기·복귀를 3차 다항식으로 보간해
      /so101/joint_command/waypoint (sensor_msgs/JointState, 50 Hz, 시뮬 시간)로 낸다 → command_mux가 /so101/joint_command로 전달.
끝나면 /mission/loaded (std_msgs/Bool, true) 발행. 이 신호는 "경로점 실행이 끝났다"는 뜻일 뿐,
큐브가 실제로 들어갔는지는 평가 노드가 ground truth로 따로 판정한다.
"""
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from so101_control.trajectory import ALL, build_plan, sample


class WaypointPlayer(Node):
    def __init__(self):
        super().__init__('waypoint_player')
        path = self.declare_parameter('waypoint_file', '').value
        self.vel_max = self.declare_parameter('joint_vel_max', 1.5).value   # rad/s
        self.rate = self.declare_parameter('rate_hz', 50.0).value
        with open(path, encoding='utf-8') as f:
            self.wps = yaml.safe_load(f)['waypoints']
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.cmd_pub = self.create_publisher(JointState, '/so101/joint_command/waypoint', 10)
        self.loaded_pub = self.create_publisher(Bool, '/mission/loaded', 10)
        self.busy_pub = self.create_publisher(Bool, '/so101/waypoint_busy', latched)
        self.seg_pub = self.create_publisher(String, '/so101/waypoint_segment', 10)
        self.create_subscription(JointState, '/so101/joint_states', self.on_js, 10)
        self.create_subscription(Bool, '/mission/load_start', self.on_load_start, 10)
        self.create_subscription(String, '/so101/mode', self.on_mode, latched)
        self.create_service(Trigger, '/so101/run_pick_place', self.on_trigger)
        self.q_meas = None
        self.mode = 'waypoint'
        self.plan, self.t0, self.cur_seg = None, None, None
        self.busy_pub.publish(Bool(data=False))
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(f'경로점 {len(self.wps)}개 읽음: {path}')

    def on_js(self, msg):
        if list(msg.name[:6]) == list(ALL):
            self.q_meas = np.array(msg.position[:6])
        else:
            d = dict(zip(msg.name, msg.position))
            if all(n in d for n in ALL):
                self.q_meas = np.array([d[n] for n in ALL])

    def on_mode(self, msg):
        self.mode = msg.data

    def start(self, source):
        if self.plan is not None:
            return False, '이미 실행 중 (무시)'
        if self.mode != 'waypoint':
            return False, f'현재 모드 {self.mode} → waypoint 모드에서만 실행'
        if self.q_meas is None:
            return False, '/so101/joint_states를 아직 못 받음'
        self.plan = build_plan(self.wps, self.q_meas, self.vel_max)
        self.t0 = self.get_clock().now().nanoseconds * 1e-9
        self.cur_seg = None
        self.busy_pub.publish(Bool(data=True))
        total = self.plan[-1].t_end
        self.get_logger().info(f'Pick-and-Place 시작 ({source}), 예정 {total:.1f} s')
        return True, f'시작 (예정 {total:.1f} s)'

    def on_trigger(self, req, res):
        res.success, res.message = self.start('service')
        return res

    def on_load_start(self, msg):
        if msg.data:
            ok, why = self.start('/mission/load_start')
            if not ok:
                self.get_logger().warn(f'적재 시작 명령 무시: {why}')

    def tick(self):
        if self.plan is None:
            return
        t = self.get_clock().now().nanoseconds * 1e-9 - self.t0
        q, seg = sample(self.plan, t)
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(ALL)
        js.position = [float(v) for v in q]
        self.cmd_pub.publish(js)
        if seg is not None and seg is not self.cur_seg:
            self.cur_seg = seg
            self.seg_pub.publish(String(data=seg.name))
            self.get_logger().info(f'{seg.label} ({seg.name}) t = {t:.2f} s, 이동 {seg.move_time:.2f} s + 머무름 {seg.dwell:.2f} s')
        if seg is None:
            self.plan = None
            self.busy_pub.publish(Bool(data=False))
            self.seg_pub.publish(String(data='done'))
            self.loaded_pub.publish(Bool(data=True))
            self.get_logger().info(f'경로점 실행 끝 (t = {t:.2f} s) → /mission/loaded')


def main():
    rclpy.init()
    rclpy.spin(WaypointPlayer())


if __name__ == '__main__':
    main()
