"""통합 미션 관리자 (R6): 상태 기계로 Duckiebot과 SO-101의 순서를 맞춘다.

  IDLE ─시작─▶ SEARCH ──라인 검출──▶ FOLLOW ──/mission/arrived──▶ ARRIVED ──LED green, 적재 시작──▶ LOADING
                 ▲  │                  │ (APPROACH 포함)                                              │
                 │  └ 라인 놓침 ◀──────┘                                            /mission/loaded │
                 │                                                                                 ▼
  STOP ◀── SEARCH 시간 초과 / 주행 시간 초과 / 적재 시간 초과              DONE (LED blue, 적재 완료 신호 뒤에만)
  (주행 정지, 실패 원인 기록, /mission/start로 재시작 대기)

실패 처리: 주행 중 라인을 놓치면 라인 추종 노드가 자동으로 다시 찾는다(SEARCH, 제자리 회전).
           SEARCH가 search_timeout을 넘거나, 전체 주행이 drive_timeout을 넘거나, 적재가 load_timeout을 넘으면 STOP.

신호 중복 처리 방지: 신호마다 이번 미션에서 처리했는지 기록하고(handled), 현재 상태가 기대 상태가 아니면 무시하고 로그를 남긴다.
  /mission/arrived : 상태가 SEARCH/FOLLOW이고 이번 미션에서 처음일 때만 처리
  /mission/loaded  : 상태가 LOADING이고 이번 미션에서 처음일 때만 처리
"""

import rclpy
from logistics_interfaces.srv import SetLED
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger


class MissionManager(Node):
    def __init__(self):
        super().__init__('mission_manager')
        dp = self.declare_parameter
        self.auto_start = dp('auto_start', True).value
        self.start_delay = dp('start_delay', 3.0).value
        self.search_timeout = dp('search_timeout', 15.0).value
        self.drive_timeout = dp('drive_timeout', 90.0).value
        self.load_timeout = dp('load_timeout', 40.0).value

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.enable_pub = self.create_publisher(Bool, '/duckie/drive_enable', latched)
        self.load_pub = self.create_publisher(Bool, '/mission/load_start', 10)
        self.state_pub = self.create_publisher(String, '/mission/state', latched)
        self.event_pub = self.create_publisher(String, '/mission/event', 50)
        self.led = self.create_client(SetLED, '/duckie_led_control')
        self.create_subscription(String, '/duckie/follower_state', self.on_follower, latched)
        self.create_subscription(Bool, '/mission/arrived', self.on_arrived, 10)
        self.create_subscription(Bool, '/mission/loaded', self.on_loaded, 10)
        self.create_service(Trigger, '/mission/start', self.on_start)

        self.state = ''
        self.mission_id = 0
        self.handled = set()
        self.t_state = self.now()
        self.t_drive = None
        self.boot = self.now()
        self.started_once = False
        self.enable_pub.publish(Bool(data=False))
        self.set_state('IDLE', '노드 시작')
        self.create_timer(0.1, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def event(self, text):
        msg = f'[미션 {self.mission_id}] t={self.now():.2f} {text}'
        self.get_logger().info(msg)
        self.event_pub.publish(String(data=msg))

    def set_state(self, s, why):
        if s != self.state:
            self.event(f'상태 {self.state or "-"} → {s} ({why})')
            self.state = s
            self.t_state = self.now()
            self.state_pub.publish(String(data=s))

    def call_led(self, color):
        if not self.led.service_is_ready():
            self.event(f'LED 서비스 없음 → {color} 요청 실패')
            return
        fut = self.led.call_async(SetLED.Request(color=color))
        fut.add_done_callback(lambda f: self.event(f'LED {color}: {f.result().message if f.result() else "응답 없음"}'))

    def start_mission(self, why):
        self.mission_id += 1
        self.handled = set()
        self.t_drive = self.now()
        self.started_once = True
        self.call_led('red')                       # 주행 중 = red
        self.enable_pub.publish(Bool(data=False))  # 라인 추종 노드를 새로 시작시키려고 끈 뒤 켠다
        self.enable_pub.publish(Bool(data=True))
        self.set_state('SEARCH', why)

    def stop(self, cause):
        self.enable_pub.publish(Bool(data=False))
        self.set_state('STOP', f'실패: {cause}')

    # ---------------- 콜백
    def on_start(self, req, res):
        if self.state in ('SEARCH', 'FOLLOW', 'ARRIVED', 'LOADING'):
            res.success, res.message = False, f'진행 중 ({self.state}) → 무시'
        else:
            self.start_mission('/mission/start 호출')
            res.success, res.message = True, f'미션 {self.mission_id} 시작'
        return res

    def on_follower(self, msg):
        s = msg.data
        if self.state in ('SEARCH', 'FOLLOW'):
            if s in ('FOLLOW', 'APPROACH'):
                self.set_state('FOLLOW', f'라인 추종 노드 {s}')
            elif s == 'SEARCH':
                self.set_state('SEARCH', '라인 놓침 → 다시 찾기')

    def on_arrived(self, msg):
        key = 'arrived'
        if not msg.data:
            return
        if key in self.handled or self.state not in ('SEARCH', 'FOLLOW'):
            self.event(f'/mission/arrived 무시 (상태 {self.state}, 이미 처리 {key in self.handled})')
            return
        self.handled.add(key)
        self.enable_pub.publish(Bool(data=False))     # 정지 유지
        self.set_state('ARRIVED', '정지선에서 정지')
        self.call_led('green')
        self.load_pub.publish(Bool(data=True))        # 적재 시작 명령
        self.set_state('LOADING', '적재 시작 명령 발행')

    def on_loaded(self, msg):
        key = 'loaded'
        if key in self.handled or self.state != 'LOADING':
            self.event(f'/mission/loaded 무시 (상태 {self.state}, 이미 처리 {key in self.handled})')
            return
        self.handled.add(key)
        if msg.data:
            self.call_led('blue')                     # 적재 완료 신호를 받은 뒤에만 blue
            self.set_state('DONE', '적재 완료 신호 수신')
        else:
            self.stop('적재 노드가 실패를 알림')

    def tick(self):
        t = self.now()
        if self.auto_start and not self.started_once and t - self.boot >= self.start_delay and self.led.service_is_ready():
            self.start_mission('자동 시작')
        if self.state == 'SEARCH' and t - self.t_state > self.search_timeout:
            self.stop(f'라인 탐색 시간 초과 ({self.search_timeout:.0f} s)')
        elif self.state in ('SEARCH', 'FOLLOW') and self.t_drive and t - self.t_drive > self.drive_timeout:
            self.stop(f'주행 시간 초과 ({self.drive_timeout:.0f} s)')
        elif self.state == 'LOADING' and t - self.t_state > self.load_timeout:
            self.stop(f'적재 시간 초과 ({self.load_timeout:.0f} s)')


def main():
    rclpy.init()
    rclpy.spin(MissionManager())


if __name__ == '__main__':
    main()
