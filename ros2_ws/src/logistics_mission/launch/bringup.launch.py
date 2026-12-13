"""ROS 2 쪽 노드 전체 실행 (Isaac Sim은 sim/run_sim.sh로 따로 띄운다).

  ros2 launch logistics_mission bringup.launch.py                 # 통합 미션 (자동 시작)
  ros2 launch logistics_mission bringup.launch.py mission:=false drive:=true   # Part A 단독: 라인 추종 바로 시작
  ros2 launch logistics_mission bringup.launch.py mission:=false              # Part B-1 단독: /so101/run_pick_place 로 실행
  ros2 launch logistics_mission bringup.launch.py mission:=false teleop:=true teleop_source:=lerobot \
       calibration_file:=~/.cache/huggingface/lerobot/calibration/teleoperators/so101_leader/leader.json   # R4

모든 노드는 use_sim_time = true (Isaac이 /clock 발행).
"""
import os
import pathlib

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def find_root() -> pathlib.Path:
    env = os.environ.get('LOGISTICS_ROOT')
    if env:
        return pathlib.Path(env)
    for p in pathlib.Path(os.path.realpath(__file__)).parents:   # --symlink-install이면 src 쪽 실제 경로
        if (p / 'config' / 'layout.yaml').exists():
            return p
    raise RuntimeError('config/layout.yaml을 찾지 못함: LOGISTICS_ROOT 환경변수를 저장소 경로로 지정하세요')


def truthy(ctx, name):
    return LaunchConfiguration(name).perform(ctx).lower() in ('1', 'true', 'yes')


def setup(ctx):
    root = find_root()
    cfg = root / 'config'
    layout = yaml.safe_load((cfg / 'layout.yaml').read_text(encoding='utf-8'))
    d, dock = layout['duckiebot'], layout['dock']
    sim = {'use_sim_time': True}
    nodes = [
        Node(package='duckie_control', executable='led_service', parameters=[sim]),
        Node(package='duckie_control', executable='diff_drive', parameters=[sim, {
            'wheel_radius': d['wheel_radius'], 'wheel_base': d['wheel_base'], 'max_wheel_speed': d['max_wheel_speed']}]),
        Node(package='duckie_control', executable='line_follower', parameters=[sim, {
            'auto_enable': truthy(ctx, 'drive')}]),
        Node(package='so101_control', executable='command_mux', parameters=[sim]),
        Node(package='so101_control', executable='waypoint_player', parameters=[sim, {
            'waypoint_file': str(cfg / 'so101_waypoints.yaml')}]),
        Node(package='logistics_mission', executable='evaluator', parameters=[sim, {
            'out_dir': str(root / 'logs' / 'trials'),
            'dock_bed_center': [float(v) for v in dock['bed_center']], 'dock_yaw_deg': float(dock['yaw_deg']),
            'tol_along': dock['tol_along'], 'tol_across': dock['tol_across'], 'tol_yaw_deg': dock['tol_yaw_deg'],
            'bed_inner': d['bed_inner'], 'bed_floor_z': d['bed_floor_z']}]),
    ]
    if truthy(ctx, 'mission'):
        nodes.append(Node(package='logistics_mission', executable='mission_manager', parameters=[sim, {
            'auto_start': truthy(ctx, 'auto_start')}]))
    if truthy(ctx, 'teleop'):
        nodes.append(Node(package='so101_control', executable='leader_teleop', parameters=[sim, {
            'source': LaunchConfiguration('teleop_source').perform(ctx),
            'port': LaunchConfiguration('port').perform(ctx),
            'calibration_file': os.path.expanduser(LaunchConfiguration('calibration_file').perform(ctx)),
            'mapping_file': str(cfg / 'leader_mapping.yaml'),
            'limits_file': str(cfg / 'so101_limits.yaml')}]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mission', default_value='true', description='mission manager 실행'),
        DeclareLaunchArgument('auto_start', default_value='true', description='미션 자동 시작'),
        DeclareLaunchArgument('drive', default_value='false', description='라인 추종을 바로 허용 (Part A 단독)'),
        DeclareLaunchArgument('teleop', default_value='false', description='leader arm 원격조작 노드 실행'),
        DeclareLaunchArgument('teleop_source', default_value='fake', description='fake | lerobot'),
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0'),
        DeclareLaunchArgument('calibration_file', default_value=''),
        OpaqueFunction(function=setup),
    ])
