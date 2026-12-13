"""SO-101 명령 선택기: 경로점 모드와 원격조작 모드 분리 (R4).

  /so101/joint_command/waypoint ─┐
                                 ├─(현재 모드 하나만 통과)→ /so101/joint_command → Isaac Sim
  /so101/joint_command/teleop  ──┘

모드 바꾸기: 서비스 /so101/set_mode (logistics_interfaces/SetMode, "waypoint" | "teleop")
  - 경로점 실행 중(/so101/waypoint_busy = true)에는 teleop으로 바꾸지 않는다.
  - 현재 모드는 /so101/mode (std_msgs/String, transient local)로 알린다.
모드를 바꾼 직후 새 소스의 첫 명령이 오기 전까지는 아무것도 내지 않으므로, 두 소스가 섞여 나가는 일이 없다.
전환 직후에는 새 명령이 직전 출력과 크게 다를 수 있다 (R4 시험: leader 자세와 시뮬 자세가 최대 57° 차이 → 팔이 튐).
그래서 전환 뒤 명령이 직전 출력을 따라잡을 때까지 관절 속도를 blend_speed [rad/s]로 제한한다.
"""
import numpy as np
import rclpy
from logistics_interfaces.srv import SetMode
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String

MODES = ('waypoint', 'teleop')


class CommandMux(Node):
    def __init__(self):
        super().__init__('command_mux')
        self.mode = self.declare_parameter('initial_mode', 'waypoint').value
        self.blend_speed = self.declare_parameter('blend_speed', 1.0).value   # rad/s
        self.last_out = None      # 직전에 내보낸 관절 명령 (이름 → 값)
        self.last_t = None
        self.blending = False
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.out = self.create_publisher(JointState, '/so101/joint_command', 10)
        self.mode_pub = self.create_publisher(String, '/so101/mode', latched)
        self.busy = False
        self.forwarded = {m: 0 for m in MODES}
        self.dropped = {m: 0 for m in MODES}
        for m in MODES:
            self.create_subscription(JointState, f'/so101/joint_command/{m}', lambda msg, m=m: self.on_cmd(m, msg), 10)
        self.create_subscription(Bool, '/so101/waypoint_busy', self.on_busy, latched)
        self.create_service(SetMode, '/so101/set_mode', self.on_set_mode)
        self.mode_pub.publish(String(data=self.mode))
        self.get_logger().info(f'명령 선택기 시작: 모드 = {self.mode}')

    def on_busy(self, msg):
        self.busy = msg.data

    def on_cmd(self, source, msg):
        if source == self.mode:
            now = self.get_clock().now().nanoseconds * 1e-9
            if self.blending and self.last_out is not None:
                dt = min(max(now - (self.last_t or now), 1e-3), 0.1)
                step = self.blend_speed * dt
                pos, done = [], True
                for name, target in zip(msg.name, msg.position):
                    prev = self.last_out.get(name, target)
                    d = float(np.clip(target - prev, -step, step))
                    done &= abs(target - prev) <= step
                    pos.append(prev + d)
                msg.position = pos
                if done:
                    self.blending = False
                    self.get_logger().info('모드 전환 후 새 명령을 따라잡음 (속도 제한 해제)')
            self.last_out = dict(zip(msg.name, msg.position))
            self.last_t = now
            self.out.publish(msg)
            self.forwarded[source] += 1
        else:
            self.dropped[source] += 1
            if self.dropped[source] % 100 == 1:
                self.get_logger().warn(f'{source} 명령 무시 (현재 모드 {self.mode}), 누적 {self.dropped[source]}')

    def on_set_mode(self, req, res):
        m = req.mode.strip().lower()
        if m not in MODES:
            res.success, res.message = False, f'모드는 {MODES} 중 하나'
        elif m == 'teleop' and self.busy:
            res.success, res.message = False, '경로점 실행 중에는 teleop으로 바꿀 수 없음'
        else:
            if m != self.mode:
                self.blending = True
            self.mode = m
            self.mode_pub.publish(String(data=m))
            res.success, res.message = True, f'모드 = {m}'
        self.get_logger().info(res.message)
        return res


def main():
    rclpy.init()
    rclpy.spin(CommandMux())


if __name__ == '__main__':
    main()
