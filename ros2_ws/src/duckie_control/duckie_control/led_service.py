"""Duckiebot LED 서비스 노드 (R1).

서비스 /duckie_led_control (logistics_interfaces/SetLED): color = red | green | blue | off
→ /duckie/led_color (std_msgs/ColorRGBA, transient local)로 Isaac 장면의 LED 재질 색을 바꾼다.
Isaac 쪽 Python(3.11)은 사용자 정의 서비스 타입을 못 쓰므로 이 노드가 표준 메시지로 바꿔 준다.
"""
import rclpy
from logistics_interfaces.srv import SetLED
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import ColorRGBA, String

COLORS = {
    'red': (1.0, 0.0, 0.0),
    'green': (0.0, 1.0, 0.0),
    'blue': (0.0, 0.2, 1.0),
    'off': (0.1, 0.1, 0.1),
}


class LedService(Node):
    def __init__(self):
        super().__init__('led_service')
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(ColorRGBA, '/duckie/led_color', latched)
        self.name_pub = self.create_publisher(String, '/duckie/led_state', latched)
        self.create_service(SetLED, '/duckie_led_control', self.on_request)
        self.set_color('off')
        self.get_logger().info('LED 서비스 준비: /duckie_led_control (red|green|blue|off)')

    def set_color(self, name):
        r, g, b = COLORS[name]
        self.pub.publish(ColorRGBA(r=r, g=g, b=b, a=1.0))
        self.name_pub.publish(String(data=name))

    def on_request(self, req, res):
        color = req.color.strip().lower()
        # ros2 service call은 인자를 YAML로 읽어 따옴표 없는 off를 boolean False로 바꾸고, 문자열 필드에 'False'를 넣는다.
        if color == 'false':
            color = 'off'
        if color not in COLORS:
            res.success = False
            res.message = f'알 수 없는 색: {req.color!r} (red|green|blue|off)'
            self.get_logger().warn(res.message)
            return res
        self.set_color(color)
        res.success = True
        res.message = f'LED = {color}'
        self.get_logger().info(res.message)
        return res


def main():
    rclpy.init()
    rclpy.spin(LedService())


if __name__ == '__main__':
    main()
