"""차동구동 변환 노드 (R1 고수준 제어 → 저수준 제어).

/duckie/cmd_vel (geometry_msgs/Twist: linear.x = v [m/s], angular.z = ω [rad/s], ROS 규약 ω > 0 = 왼쪽 회전)
  → /duckie/wheel_cmd (std_msgs/Float64MultiArray: [ω_L, ω_R] [rad/s])

    ω_L = (v − L·ω/2) / r
    ω_R = (v + L·ω/2) / r          r: 바퀴 반경 [m], L: 윤거(좌우 바퀴 중심 거리) [m]

바퀴 각속도 하나라도 max_wheel_speed를 넘으면 두 바퀴를 같은 비율로 줄인다 → 회전 반경(v/ω)은 그대로.
저수준 시험은 /duckie/wheel_cmd에 직접 [ω_L, ω_R]를 내면 된다 (README 5절).
"""
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


def twist_to_wheels(v, w, r, L, w_max):
    """(v, ω) → (ω_L, ω_R), 포화 시 비율 유지."""
    wl = (v - L * w / 2.0) / r
    wr = (v + L * w / 2.0) / r
    peak = max(abs(wl), abs(wr))
    if peak > w_max > 0:
        wl, wr = wl * w_max / peak, wr * w_max / peak
    return wl, wr


class DiffDrive(Node):
    def __init__(self):
        super().__init__('diff_drive')
        self.r = self.declare_parameter('wheel_radius', 0.0318).value   # launch가 layout.yaml 값을 넘김
        self.L = self.declare_parameter('wheel_base', 0.10).value
        self.w_max = self.declare_parameter('max_wheel_speed', 12.0).value
        self.pub = self.create_publisher(Float64MultiArray, '/duckie/wheel_cmd', 10)
        self.create_subscription(Twist, '/duckie/cmd_vel', self.on_twist, 10)
        self.get_logger().info(f'차동구동: r = {self.r} m, L = {self.L} m, 바퀴 최대 {self.w_max} rad/s')

    def on_twist(self, msg):
        wl, wr = twist_to_wheels(msg.linear.x, msg.angular.z, self.r, self.L, self.w_max)
        self.pub.publish(Float64MultiArray(data=[wl, wr]))


def main():
    rclpy.init()
    rclpy.spin(DiffDrive())


if __name__ == '__main__':
    main()
