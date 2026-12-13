#!/usr/bin/env python3
"""Isaac Sim 통합 장면 + ROS 2 브리지 (Duckiebot + SO-101 + 큐브).

실행: sim/run_sim.sh [--headless] [--start X Y YAW_DEG]   (환경변수를 맞춘 뒤 이 스크립트를 띄운다)

Isaac 쪽 인터페이스 (표준 메시지만. 사용자 정의 서비스는 ROS 쪽 노드가 표준 토픽으로 바꿔 준다)
  구독
    /duckie/wheel_cmd        std_msgs/Float64MultiArray  [ω_L, ω_R] rad/s  (저수준 바퀴 각속도. 0.5 s 끊기면 정지)
    /duckie/led_color        std_msgs/ColorRGBA          LED 색 (led_service 노드가 보냄)
    /so101/joint_command     sensor_msgs/JointState      name + position [rad] (관절 위치 목표)
    /sim/reset               std_msgs/Float64MultiArray  [] 또는 [x, y, yaw_deg]: 시험 초기화
  발행
    /clock                           rosgraph_msgs/Clock
    /duckie/camera/image_raw         sensor_msgs/Image (rgb8, 320x240, 15 Hz)
    /duckie/camera/camera_info       sensor_msgs/CameraInfo
    /duckie/wheel_states             sensor_msgs/JointState   바퀴 각속도 [rad/s]
    /so101/joint_states              sensor_msgs/JointState   [rad, rad/s, N·m]
    /sim/ground_truth/duckie_bed     geometry_msgs/PoseStamped  적재함 중심 (평가 전용. 주행 입력으로 쓰지 않음)
    /sim/ground_truth/cube           geometry_msgs/PoseStamped  큐브 중심 (평가 전용)
"""
from __future__ import annotations

import argparse
import array
import math
import sys
import time


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--start', nargs=3, type=float, metavar=('X', 'Y', 'YAW_DEG'),
                    help='Duckiebot 출발 위치·방향 (기본: layout.yaml duckiebot.start)')
    ap.add_argument('--rtf', type=float, default=1.0, help='실시간 배율 상한 (0이면 최대 속도)')
    ap.add_argument('--save-usd', default='', help='장면을 USD로 저장하고 계속 실행 (.usda면 SO-101 참조를 상대 경로로)')
    ap.add_argument('--max-time', type=float, default=0.0, help='시뮬 시간 [s]이 넘으면 종료 (0: 무한)')
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': args.headless, 'width': 1280, 'height': 720})

    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation, SingleXFormPrim
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdShade

    sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
    import scene

    layout, waypoints = scene.load_config()
    duck_cfg = layout['duckiebot']
    cam_cfg = duck_cfg['camera']
    physics_dt, render_dt = 1.0 / 120.0, 1.0 / 30.0
    world = World(physics_dt=physics_dt, rendering_dt=render_dt, stage_units_in_meters=1.0)
    duck_h, wc_h, cube = scene.build_all(world, layout)
    stage = world.stage

    # ---------------- 카메라 (차체에 고정, 아래로 기울임)
    W, H = cam_cfg['resolution']
    pitch = math.radians(cam_cfg['pitch_down_deg'])
    camera = Camera(prim_path=duck_h.camera_path, resolution=(W, H))
    camera.set_local_pose(translation=np.array([cam_cfg['x'], 0.0, cam_cfg['height'] - duck_cfg['wheel_radius']]),
                          orientation=np.array([math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]),
                          camera_axes='world')
    focal = 2.0
    hfov = math.radians(cam_cfg['hfov_deg'])
    camera.set_focal_length(focal)
    camera.set_horizontal_aperture(2 * focal * math.tan(hfov / 2))
    camera.set_vertical_aperture(2 * focal * math.tan(hfov / 2) * H / W)
    camera.set_clipping_range(0.01, 20.0)

    duck = world.scene.add(SingleArticulation(prim_path=scene.CHASSIS, name='duckiebot'))
    arm = world.scene.add(SingleArticulation(prim_path=scene.SO101, name='so101'))
    bed_offset = np.array([duck_cfg['bed_center_x'], 0.0])

    if args.save_usd:
        import os
        stage.GetRootLayer().Export(args.save_usd)
        if args.save_usd.endswith('.usda'):   # 참조를 상대 경로로 바꿔 다른 PC에서도 열리게 한다
            rel = os.path.relpath(scene.SO101_USD, os.path.dirname(os.path.abspath(args.save_usd)))
            txt = open(args.save_usd, encoding='utf-8').read().replace(str(scene.SO101_USD), rel)
            open(args.save_usd, 'w', encoding='utf-8').write(txt)
        print(f'장면 저장: {args.save_usd}', flush=True)

    world.reset()
    camera.initialize()
    fx = (W / 2) / math.tan(hfov / 2)
    print(f'카메라 내부 행렬 (Isaac):\n{camera.get_intrinsics_matrix()}\n설계값 fx = {fx:.1f}', flush=True)

    arm_names = list(arm.dof_names)
    wheel_idx = [duck.get_dof_index(n) for n in duck_h.wheel_joint_names]
    ready = waypoints['waypoints'][0]['joints']
    ready_q = np.array([ready[n] for n in arm_names])
    start = args.start or [duck_cfg['start']['x'], duck_cfg['start']['y'], duck_cfg['start']['yaw_deg']]

    def reset_scene(x, y, yaw_deg):
        duck.set_world_pose(position=np.array([x, y, duck_cfg['wheel_radius'] + 0.001]),
                            orientation=scene.yaw_quat(math.radians(yaw_deg)))
        duck.set_linear_velocity(np.zeros(3))
        duck.set_angular_velocity(np.zeros(3))
        duck.set_joint_velocities(np.zeros(duck.num_dof))
        cube.set_world_pose(position=scene.cube_home(layout), orientation=np.array([1.0, 0, 0, 0]))
        cube.set_linear_velocity(np.zeros(3))
        cube.set_angular_velocity(np.zeros(3))
        arm.set_joint_positions(ready_q)
        arm.set_joint_velocities(np.zeros(len(arm_names)))
        state['arm_target'] = ready_q.copy()
        state['wheel_cmd'] = np.zeros(2)
        print(f'[reset] Duckiebot ({x:.3f}, {y:.3f}, {yaw_deg:.1f}°)', flush=True)

    state = {'wheel_cmd': np.zeros(2), 'wheel_cmd_time': -1.0, 'arm_target': ready_q.copy(),
             'led': (0.1, 0.1, 0.1), 'reset': None}
    reset_scene(*start)

    # ---------------- ROS 2 (브리지 확장을 켜야 내장 rclpy 경로가 잡힌다)
    enable_extension('isaacsim.ros2.bridge')
    app.update()
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from std_msgs.msg import ColorRGBA, Float64MultiArray

    rclpy.init()
    node = rclpy.create_node('isaac_sim_bridge')
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)

    def on_wheel(msg):
        if len(msg.data) == 2:
            lim = duck_cfg['max_wheel_speed']
            state['wheel_cmd'] = np.clip(np.array(msg.data, dtype=float), -lim, lim)
            state['wheel_cmd_time'] = world.current_time

    def on_led(msg):
        state['led'] = (msg.r, msg.g, msg.b)

    def on_arm(msg):
        tgt = state['arm_target']
        for n, p in zip(msg.name, msg.position):
            if n in arm_names:
                tgt[arm_names.index(n)] = p

    def on_reset(msg):
        state['reset'] = list(msg.data) if len(msg.data) == 3 else list(start)

    node.create_subscription(Float64MultiArray, '/duckie/wheel_cmd', on_wheel, 10)
    node.create_subscription(ColorRGBA, '/duckie/led_color', on_led, latched)
    node.create_subscription(JointState, '/so101/joint_command', on_arm, 10)
    node.create_subscription(Float64MultiArray, '/sim/reset', on_reset, 10)
    clock_pub = node.create_publisher(Clock, '/clock', 10)
    img_pub = node.create_publisher(Image, '/duckie/camera/image_raw', 5)
    info_pub = node.create_publisher(CameraInfo, '/duckie/camera/camera_info', 5)
    wheel_pub = node.create_publisher(JointState, '/duckie/wheel_states', 10)
    js_pub = node.create_publisher(JointState, '/so101/joint_states', 10)
    bed_pub = node.create_publisher(PoseStamped, '/sim/ground_truth/duckie_bed', 10)
    cube_pub = node.create_publisher(PoseStamped, '/sim/ground_truth/cube', 10)

    led_shader = UsdShade.Shader(stage.GetPrimAtPath(duck_h.led_shader_path))
    led_diffuse = led_shader.GetInput('diffuseColor')
    led_emissive = led_shader.GetInput('emissiveColor')
    shown_led = None

    def stamp_of(t):
        from builtin_interfaces.msg import Time
        sec = int(t)
        return Time(sec=sec, nanosec=int((t - sec) * 1e9))

    def pose_msg(stamp, pos, quat):
        m = PoseStamped()
        m.header.stamp = stamp
        m.header.frame_id = 'world'
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, pos)
        m.pose.orientation.w, m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z = map(float, quat)
        return m

    cam_period = 1.0 / cam_cfg['rate_hz']
    next_cam = 0.0
    wall0, sim0 = time.time(), world.current_time
    print('Isaac Sim 브리지 준비 완료', flush=True)

    while app.is_running():
        # spin_once는 콜백을 하나만 처리한다. 스텝마다 한 번만 부르면 여러 토픽이 들어올 때 큐가 쌓여
        # 명령이 최대 큐 깊이 × 33 ms(≈ 0.33 s) 늦게 반영됐다 (R4 시험에서 발견). 대기 중인 것을 모두 처리한다.
        for _ in range(50):
            rclpy.spin_once(node, timeout_sec=0.0)
        t = world.current_time
        if state['reset'] is not None:
            reset_scene(*state['reset'])
            state['reset'] = None
        # 저수준 바퀴 명령 (명령이 끊기면 안전 정지)
        wcmd = state['wheel_cmd'] if t - state['wheel_cmd_time'] < 0.5 else np.zeros(2)
        duck.apply_action(ArticulationAction(joint_velocities=wcmd, joint_indices=np.array(wheel_idx)))
        arm.apply_action(ArticulationAction(joint_positions=state['arm_target']))
        if state['led'] != shown_led:
            shown_led = state['led']
            led_diffuse.Set(Gf.Vec3f(*shown_led))
            led_emissive.Set(Gf.Vec3f(*[c * 4.0 for c in shown_led]))
            print(f'[LED] t={world.current_time:.2f} rgb={tuple(round(c, 2) for c in shown_led)}', flush=True)

        world.step(render=True)
        t = world.current_time
        stamp = stamp_of(t)
        clock_pub.publish(Clock(clock=stamp))

        js = JointState()
        js.header.stamp = stamp
        js.name = arm_names
        js.position = arm.get_joint_positions().tolist()
        js.velocity = arm.get_joint_velocities().tolist()
        js.effort = arm.get_measured_joint_efforts().tolist()
        js_pub.publish(js)

        ws = JointState()
        ws.header.stamp = stamp
        ws.name = list(duck_h.wheel_joint_names)
        vel = duck.get_joint_velocities()
        ws.velocity = [float(vel[i]) for i in wheel_idx]
        wheel_pub.publish(ws)

        pos, quat = duck.get_world_pose()
        yaw = 2 * math.atan2(quat[3], quat[0])
        bed_xy = pos[:2] + np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]) @ bed_offset
        bed_pub.publish(pose_msg(stamp, [bed_xy[0], bed_xy[1], duck_cfg['bed_floor_z']], quat))
        cpos, cquat = cube.get_world_pose()
        cube_pub.publish(pose_msg(stamp, cpos, cquat))

        if t + 1e-6 >= next_cam:
            next_cam = t + cam_period
            rgba = camera.get_rgba()
            if rgba is not None and rgba.size == W * H * 4:
                img = Image()
                img.header.stamp = stamp
                img.header.frame_id = 'duckie_camera'
                img.height, img.width, img.encoding, img.step = H, W, 'rgb8', W * 3
                img.data = array.array('B', np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8).tobytes())
                img_pub.publish(img)
                info = CameraInfo()
                info.header = img.header
                info.height, info.width = H, W
                k = camera.get_intrinsics_matrix()
                info.k = [float(v) for v in np.asarray(k).flatten()]
                info.p = [info.k[0], 0.0, info.k[2], 0.0, 0.0, info.k[4], info.k[5], 0.0, 0.0, 0.0, 1.0, 0.0]
                info.distortion_model = 'plumb_bob'
                info.d = [0.0] * 5
                info_pub.publish(info)

        if args.max_time and t >= args.max_time:
            break
        if args.rtf > 0:   # 실시간보다 빠르면 기다린다 (시연 화면이 실제 속도로 보이게)
            ahead = (t - sim0) / args.rtf - (time.time() - wall0)
            if ahead > 0:
                time.sleep(ahead)

    node.destroy_node()
    rclpy.shutdown()
    app.close()


if __name__ == '__main__':
    main()
