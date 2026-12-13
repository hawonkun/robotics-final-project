#!/usr/bin/env python3
"""line_follower 파라미터를 한 번에 바꾼다 (파라미터 조정 실험용).

  python3 scripts/set_follower_params.py kp=0.006 kd=0.0008 v_follow=0.15 v_min_frac=0.4
ros2 param set은 응답이 늦게 오면 멈추는 일이 있어 서비스를 직접 부르고, 실패하면 다시 시도한다.
"""
import sys

import rclpy
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters


def main():
    rclpy.init()
    n = rclpy.create_node('set_follower_params')
    cli = n.create_client(SetParameters, '/line_follower/set_parameters')
    if not cli.wait_for_service(timeout_sec=10):
        raise SystemExit('/line_follower/set_parameters 없음')
    req = SetParameters.Request()
    for kv in sys.argv[1:]:
        k, v = kv.split('=')
        req.parameters.append(Parameter(name=k, value=ParameterValue(
            type=ParameterType.PARAMETER_DOUBLE, double_value=float(v))))
    for attempt in range(5):
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(n, fut, timeout_sec=3)
        if fut.done() and fut.result() is not None:
            ok = all(r.successful for r in fut.result().results)
            print(('설정함: ' if ok else '실패: ') + ' '.join(sys.argv[1:]), flush=True)
            break
        print(f'응답 없음 → 다시 ({attempt + 1})', flush=True)
    else:
        raise SystemExit('파라미터 설정 실패')
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
