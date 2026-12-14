# Isaac Sim 자율주행 로봇 + 관절로봇 통합 물류 시스템

Isaac Sim에서 Duckiebot이 카메라 영상만으로 검은 라인을 따라가 빨간 정지선에서 도킹 정지하면,
SO-101이 경로점 방식으로 큐브를 Duckiebot 적재함에 싣는다 (Part A · Part B-1 · 통합 미션).

- 시연 영상: (링크 추가 예정)
- 시험 기록: [docs/시험기록표.md](docs/시험기록표.md) · 개발·AI 활용 과정: [docs/작업과정_기록.md](docs/작업과정_기록.md)

## 1. 시스템 구성

| 항목 | 값 |
|---|---|
| Isaac Sim | 5.1.0 (pip 설치, conda env `env_isaac51`, Python 3.11) — ROS 2 브리지 확장의 내장 Humble 라이브러리 사용 |
| ROS 2 | Humble (Ubuntu 22.04, 시스템 Python 3.10), `ROS_DOMAIN_ID=1` |
| PC | AMD Ryzen 5 7500F, RAM 32 GB, NVIDIA RTX 4060 8 GB (드라이버 570) |
| 실물 장비 | SO-101 leader arm (R4 원격조작, USB) |
| SO-101 모델 | TheRobotStudio/SO-ARM100 `Simulation/SO101/so101_new_calib.urdf` @ `141aea7` |

구조 (Isaac 쪽은 표준 메시지만 쓴다. Isaac의 Python 3.11은 사용자 정의 메시지를 import할 수 없기 때문)

```
 Isaac Sim (sim/world.py)                          ROS 2 Humble 노드 (ros2_ws)
 ┌───────────────────────────┐  /duckie/camera/image_raw  ┌──────────────┐ /duckie/cmd_vel ┌───────────┐
 │ Duckiebot (차동구동)       │ ─────────────────────────▶ │ line_follower │ ──────────────▶ │ diff_drive │
 │   카메라·LED·적재함        │ ◀───────────────────────────────────────────── /duckie/wheel_cmd ──┘
 │                           │ ◀── /duckie/led_color ── led_service ◀── /duckie_led_control (srv) ──┐
 │ SO-101 (경로점)            │ ◀── /so101/joint_command ── command_mux ◀─ waypoint_player / leader_teleop
 │ 큐브, 작업대, 트랙         │ ── /so101/joint_states ──▶                                           │
 │                           │ ── /sim/ground_truth/* ──▶ evaluator (평가 전용)        mission_manager ┘
 └───────────────────────────┘                     /mission/arrived, /mission/load_start, /mission/loaded
```

## 2. 인터페이스 표

| 토픽·서비스 | 타입 | 발행자(서버) | 구독자(클라이언트) | 단위·의미 |
|---|---|---|---|---|
| `/duckie/camera/image_raw` | sensor_msgs/Image | Isaac | line_follower | rgb8 320×240, 15 Hz, HFOV 80°, 아래로 40° |
| `/duckie/camera/camera_info` | sensor_msgs/CameraInfo | Isaac | — | fx = fy = 190.7, cx = 160, cy = 120 |
| `/duckie/cmd_vel` | geometry_msgs/Twist | line_follower | diff_drive | linear.x = v [m/s], angular.z = ω [rad/s] (+ = 왼쪽) |
| `/duckie/wheel_cmd` | std_msgs/Float64MultiArray | diff_drive (또는 수동) | Isaac | [ω_L, ω_R] [rad/s], 0.5 s 끊기면 정지 |
| `/duckie/wheel_states` | sensor_msgs/JointState | Isaac | — | 바퀴 각속도 [rad/s] |
| `/duckie_led_control` | logistics_interfaces/srv/SetLED | led_service | mission_manager, 수동 | color = red / green / blue / off |
| `/duckie/led_color` | std_msgs/ColorRGBA (latched) | led_service | Isaac | LED 재질 색 |
| `/duckie/drive_enable` | std_msgs/Bool (latched) | mission_manager | line_follower | 주행 허용 |
| `/duckie/follower_state` | std_msgs/String (latched) | line_follower | mission_manager | IDLE / SEARCH / FOLLOW / APPROACH / ARRIVED |
| `/duckie/line_measure` | std_msgs/Float32MultiArray | line_follower | evaluator | [라인검출, e px, 정지선검출, 정지선 행, v, ω, 검은 픽셀 수] |
| `/duckie/line_debug` | sensor_msgs/Image | line_follower | (rqt) | ROI·라인 중심·정지선 표시 영상 |
| `/so101/joint_command` | sensor_msgs/JointState | command_mux | Isaac | name + position [rad] |
| `/so101/joint_command/waypoint` | sensor_msgs/JointState | waypoint_player | command_mux | 50 Hz, 3차 보간 |
| `/so101/joint_command/teleop` | sensor_msgs/JointState | leader_teleop | command_mux | 30 Hz |
| `/so101/joint_states` | sensor_msgs/JointState | Isaac | waypoint_player, evaluator | [rad, rad/s, N·m] |
| `/so101/set_mode` | logistics_interfaces/srv/SetMode | command_mux | 수동 | waypoint / teleop |
| `/so101/mode` | std_msgs/String (latched) | command_mux | waypoint_player | 현재 모드 |
| `/so101/run_pick_place` | std_srvs/Trigger | waypoint_player | 수동, 시험 | Part B-1 단독 실행 |
| `/mission/arrived` | std_msgs/Bool | line_follower | mission_manager | 도킹 허용 범위 안에 정지함 |
| `/mission/load_start` | std_msgs/Bool | mission_manager | waypoint_player | 적재 시작 명령 |
| `/mission/loaded` | std_msgs/Bool | waypoint_player | mission_manager | 경로점 실행이 끝남 (큐브 적재 여부는 시험 기록으로 판정) |
| `/mission/state`, `/mission/event` | std_msgs/String | mission_manager | evaluator | 상태, 이벤트 로그 |
| `/mission/start` | std_srvs/Trigger | mission_manager | 수동, 시험 | 미션 (재)시작 |
| `/sim/ground_truth/duckie_bed`, `/cube` | geometry_msgs/PoseStamped | Isaac | **evaluator만** | 평가 전용. 주행·적재 입력으로 쓰지 않음 |
| `/sim/reset` | std_msgs/Float64MultiArray | 시험 스크립트 | Isaac | [x, y, yaw_deg] 초기화 |

**미션 신호 중복 수신 방지**: mission_manager는 신호마다 "이번 미션에서 처리함" 표시를 남기고, 현재 상태가 기대 상태가 아니면 무시하고 이벤트 로그에 적는다.
`/mission/arrived`는 SEARCH·FOLLOW 상태에서 처음 온 것만, `/mission/loaded`는 LOADING 상태에서 처음 온 것만 처리한다. `/mission/start`로 새 미션을 시작하면 표시를 지운다 (시험 I-D1).

## 3. 디렉터리 구조

```
robotics-final-project/
├── assets/so101/            SO-101 URDF·메시(공식 저장소), so101.usd (변환 결과)
├── assets/scene/            logistics_scene.usda (장면 저장본)
├── config/layout.yaml       장면 배치·로봇 치수·drive 게인 (Isaac과 ROS가 함께 읽음)
├── config/so101_waypoints.yaml  경로점 6개 (design_waypoints.py가 IK로 생성)
├── config/leader_mapping.yaml, so101_limits.yaml   원격조작 방향·영점, 관절 제한
├── sim/                     run_sim.sh, world.py(장면+ROS 브리지), scene.py, track_geom.py(트랙 계산), make_so101_usd.py, tools/
├── ros2_ws/src/             logistics_interfaces, duckie_control, so101_control, logistics_mission
├── scripts/                 ros_env.sh, run_trial.py, analyze_trials.py, test_r1.py, test_r4_modes.py, bg.sh
├── logs/trials/<시험 ID>/   timeline.csv, joints.csv, events.txt, summary.json
├── logs/trials_track1/      트랙 변경 전 시험 원자료
└── docs/                    시험기록표.md(+ 트랙 변경 전 _트랙1.md), 작업과정_기록.md, 시연_방법.md, 시연_발표스크립트.md, 파라미터_조정실험.md
```

## 4. Isaac Sim 장면 준비

```bash
# (처음 한 번) SO-101 URDF → USD
OMNI_KIT_ACCEPT_EULA=YES ~/miniconda3/envs/env_isaac51/bin/python sim/make_so101_usd.py
# ROS 패키지 빌드 (conda를 끈 셸에서). --symlink-install이어야 launch가 config/ 경로를 찾는다
cd ros2_ws && source /opt/ros/humble/setup.bash && colcon build --symlink-install && cd ..
# 경로점 생성 (config/so101_waypoints.yaml) — layout.yaml을 바꿨을 때도 다시 실행
source scripts/ros_env.sh && ros2 run so101_control design_waypoints
```

장면 실행 (터미널 1, **/opt/ros를 source 하지 않은** 셸):
```bash
sim/run_sim.sh                     # GUI
sim/run_sim.sh --headless          # 화면 없이
sim/run_sim.sh --start 1.79 -1.08 105           # Duckiebot 출발 위치·방향 지정 (바퀴 축 x, y, deg)
sim/run_sim.sh --save-usd assets/scene/logistics_scene.usda   # 장면 저장
```
장면은 실행할 때마다 `config/layout.yaml`로 새로 만든다. `assets/scene/logistics_scene.usda`는 Isaac Sim GUI에서 열어 볼 수 있는 저장본이다.

트랙 (`config/layout.yaml`의 `track.path`, 계산은 `sim/track_geom.py`): 폭 3 cm 검은 라인, 전체 4.3 m.

| 순서 | 구간 | 끝점 (x, y) [m] | 진행 방향 |
|---|---|---|---|
| 출발 | 시작점 (1.75, −1.15) | | +y |
| 1 | 직진 0.40 m | (1.75, −0.75) | +y |
| 2 | 좌회전 90°, 반지름 0.40 m | (1.35, −0.35) | −x |
| 3 | 직진 0.40 m | (0.95, −0.35) | −x |
| 4 | 우회전 90°, 반지름 0.40 m | (0.55, 0.05) | +y |
| 5 | 직진 0.40 m | (0.55, 0.45) | +y |
| 6 | 우회전 급커브 90°, 반지름 0.20 m | (0.75, 0.65) | +x |
| 7 | 직진 0.35 m | (1.10, 0.65) | +x |
| 8 | 좌회전 급커브 90°, 반지름 0.20 m | (1.30, 0.85) | +y |
| 9 | 직진 0.90 m (정지선 y = 1.50, 도킹 목표 y = 1.25) | (1.30, 1.75) | +y |

도킹 위치(작업대 옆)에서 거꾸로 설계했고, 평행한 구간끼리는 0.4 m 이상 떨어져 있어 카메라에 다른 구간이 같이 보이지 않는다.
Duckiebot 출발 위치(바퀴 축): (1.75, −1.05), +y 방향.

ROS 쪽 터미널(터미널 2 이상)은 항상 `source scripts/ros_env.sh`로 시작한다.

## 5. Part A 실행

```bash
ros2 launch logistics_mission bringup.launch.py mission:=false drive:=true    # 라인 추종 바로 시작
```
LED·모터 시험 명령:
```bash
ros2 service call /duckie_led_control logistics_interfaces/srv/SetLED "{color: red}"     # green, blue, 'off' (off는 따옴표: YAML에서 false로 읽힘)
ros2 topic pub -r 10 /duckie/wheel_cmd std_msgs/msg/Float64MultiArray "{data: [4.0, 4.0]}"   # 저수준: [ω_L, ω_R] rad/s
ros2 topic pub -r 10 /duckie/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.1}, angular: {z: 0.5}}"  # 고수준
ros2 topic hz /duckie/camera/image_raw
python3 scripts/test_r1.py          # 위 항목을 자동으로 시험하고 logs/r1_test.txt에 저장
```

차동구동 (r = 0.0318 m 바퀴 반경, L = 0.10 m 윤거 — Duckietown 기본 kinematics 설정값과 같음): `ω_L = (v − L·ω/2)/r`, `ω_R = (v + L·ω/2)/r`. 한 바퀴라도 12 rad/s를 넘으면 두 바퀴를 같은 비율로 줄인다.

영상처리 파라미터 (`duckie_control/line_follower.py`)

| 파라미터 | 값 | 근거 |
|---|---|---|
| ROI | 화면 아래 절반 (120~239행) | 바퀴 축 앞 약 0.1~0.2 m 바닥 |
| 검은 라인 | V ≤ 130, S ≤ 80 | 측정: 라인 V ≈ 90, 바닥 V ≈ 239 |
| 빨간 정지선 | H ≤ 10 또는 H ≥ 170, S ≥ 90, V ≥ 70, 화면 폭 25% 이상인 행 3개 이상 | 측정: 정지선 (0, 130, 239), 작업대 H = 16 |
| 조향 | ω = −0.008·e − 0.0008·ė [rad/s], v = 0.20·max(0.4, 1 − \|e\|/160) m/s | 17회 조정 실험으로 선택 ([docs/파라미터_조정실험.md](docs/파라미터_조정실험.md)): 이탈은 카메라가 앞을 봐서 커브를 질러가는 것이고 kp/v가 결정 → kp/v = 0.04에서 급커브 이탈 25 → 18 mm |
| 감속 | 정지선 행 60 → 108에서 v를 0.04 m/s까지 선형 감속 | |
| 정지 기준 | 정지선 행 ≥ 108 | 기하 계산 112 → 지연 보정 (작업과정_기록 7절) |
| 라인 없음 | 전진 0, 마지막으로 본 쪽으로 0.8 rad/s 제자리 회전 | |

도킹 허용 범위: 적재함 중심 진행·횡 ±25 mm, 방향 ±10°. 적재함 안쪽 102 mm − 큐브 30 mm → 큐브 중심 여유 ±36 mm에서 경로점 놓기 오차 여유를 뺀 값이며, 경계 시험 B-T1~T6으로 확인했다.

## 6. Part B-1 실행

```bash
ros2 launch logistics_mission bringup.launch.py mission:=false
ros2 service call /so101/run_pick_place std_srvs/srv/Trigger         # 경로점 Pick-and-Place
ros2 service call /so101/set_mode logistics_interfaces/srv/SetMode "{mode: teleop}"   # 모드 전환 (waypoint | teleop)
```

관절 표 (so101_new_calib.urdf, 0 rad = 각 관절 범위의 가운데)

| 관절 | 범위 [rad] | 범위 [deg] | + 방향 (Isaac에서 확인) |
|---|---|---|---|
| shoulder_pan | −1.920 ~ +1.920 | −110 ~ +110 | 위에서 볼 때 시계 방향 |
| shoulder_lift | −1.745 ~ +1.745 | −100 ~ +100 | 팔이 내려감 |
| elbow_flex | −1.690 ~ +1.690 | −96.8 ~ +96.8 | 아래팔이 내려감 |
| wrist_flex | −1.658 ~ +1.658 | −95 ~ +95 | 손목이 아래로 |
| wrist_roll | −2.744 ~ +2.841 | −157.2 ~ +162.8 | |
| gripper | −0.175 ~ +1.745 | −10 ~ +100 | 0 = 닫힘, + = 벌어짐 |

drive: 팔 K = 200 N·m/rad, D = 3 N·m·s/rad, 최대 2.9 N·m (STS3215 정격), 그리퍼 K = 20, D = 0.3, 최대 0.3 N·m. 경로점 표는 `config/so101_waypoints.yaml` (IK 오차 ≤ 0.1 mm), 보간은 관절 공간 3차 다항식 (경로점에서 속도 0).

**R4 원격조작** (실물 leader arm)
```bash
# 처음 한 번: leader arm 읽기용 Feetech SDK, USB 장치 권한 (dialout은 다시 로그인해야 적용)
pip install --user feetech-servo-sdk
sudo usermod -aG dialout $USER
#   보정 파일은 실습실 leader arm 것을 저장소에 넣어 두었다: config/calibration/leader_g7.json
#   (모터에 기록된 Homing_Offset과 일치 확인, 노드가 시작할 때 다시 검사. 새로 보정하면 이 파일도 바꿔야 한다:
#    lerobot-calibrate --teleop.type=so101_leader --teleop.port=/dev/ttyACM0 --teleop.id=leader_g7)
source scripts/ros_env.sh
ros2 launch logistics_mission bringup.launch.py mission:=false teleop:=true teleop_source:=feetech port:=/dev/ttyACM0 \
     calibration_file:=config/calibration/leader_g7.json
ros2 service call /so101/set_mode logistics_interfaces/srv/SetMode "{mode: teleop}"
```
LeRobot을 쓰려면 `teleop_source:=lerobot` (LeRobot이 설치된 Python 3.10 셸에서. ROS 2 Humble이 Python 3.10이라 LeRobot은 0.4.x까지만 설치되고, 0.5.0부터는 Python 3.12 이상이 필요하다). 두 방식 모두 같은 레지스터(Present_Position)의 원시값을 읽는다.
변환식: `q = sign·(raw − (range_min + range_max)/2)·2π/4096 + offset` [rad], 그리퍼는 행정 비율로 0~1.2 rad.
**방향·영점 확인 절차**: 관절 하나씩 움직여 시뮬레이션이 같은 방향으로 도는지 보고, 반대면 `config/leader_mapping.yaml`의 `sign`을 −1로, 같은 자세에서 각도가 다르면 `offset`에 차이를 넣는다.
장비 없이 시험: `teleop_source:=fake` (관절마다 다른 주기의 사인파), `python3 scripts/test_r4_modes.py`.

## 7. Part B-2 실행

(B-2 담당 쪽 내용: 보정·녹화·학습·실행 명령, 데이터셋·모델 링크)

## 8. 통합 미션 실행

```bash
# 터미널 1
sim/run_sim.sh
# 터미널 2
source scripts/ros_env.sh
ros2 launch logistics_mission bringup.launch.py          # 3 s 뒤 자동 시작, 이후 사람 개입 없음
# 다시 하려면
ros2 topic pub --once /sim/reset std_msgs/msg/Float64MultiArray "{data: []}"   # 빈 배열 = 출발 위치, [x, y, deg]로 지정 가능
ros2 service call /mission/start std_srvs/srv/Trigger
```

상태 전이: `IDLE → SEARCH ⇄ FOLLOW → ARRIVED(LED green, 적재 시작) → LOADING → DONE(LED blue)`.
실패 처리: 주행 중 라인을 놓치면 **자동으로 다시 찾는다**(SEARCH, 제자리 회전). SEARCH 15 s, 주행 90 s, 적재 40 s를 넘으면 **STOP**(주행 정지, 원인 기록, `/mission/start` 대기).

## 9. 시험 방법

시험 한 번 = 초기화 → 기록 시작 → 실행 → 판정 (`logs/trials/<ID>/summary.json`):
```bash
ros2 launch logistics_mission bringup.launch.py auto_start:=false     # 시험 때는 자동 시작 끔
python3 scripts/run_trial.py --kind A --id A-01 [--start X Y YAW]   # 기본 = layout.yaml 출발 위치
python3 scripts/run_trial.py --kind B --id B-01 [--bed-offset 0.025 0 0]
python3 scripts/run_trial.py --kind I --id I-01 [--start X Y YAW] [--inject]
python3 scripts/analyze_trials.py A- B- I- > 표.md
```

| 시험 ID | 초기 조건 | 기대 동작 |
|---|---|---|
| A-01~05 | 바퀴 축 출발 (x, y, yaw) = (1.75, −1.05, 90°), (1.79, −1.08, 105°), (1.70, −1.05, 70°), (1.95, −0.95, 0° 라인 안 보임), (1.73, −1.12, 80°) | 라인 이탈 없이 주행, 도킹 허용 범위 안 정지 |
| B-01~03 | Duckiebot을 도킹 목표에 정확히, 큐브 고정 위치 | 큐브가 적재함 안에 놓이고 그리퍼를 연 뒤에도 그대로 |
| B-T1~T7 | 적재함을 ±25 mm, ±10°, (35, 35) mm 어긋나게 | 허용 범위 안에서는 적재 성공 |
| I-01~05 | A와 같은 출발 조건 | 출발부터 LED blue까지 자동 |
| I-F1 | 라인이 안 보이는 (0.10, 1.20, 180°) | 15 s 뒤 STOP |
| I-D1 | I-01 + 중복·상태 불일치 신호 주입 | 주입 신호 무시, 미션 정상 완료 |

판정: 도킹 = 적재함 중심 오차 (평가 노드가 ground truth로 측정), 라인 이탈 = 바퀴 축 중심이 라인 중심선에서 35 mm 넘게 벗어남, 적재 = 큐브 중심이 적재함 안 + 1 s 동안 1 cm 넘게 움직이지 않음.
결과: [docs/시험기록표.md](docs/시험기록표.md). 트랙을 바꾸기 전(직선 → 반지름 0.5 m 곡선 → 직선) 기록은 [docs/시험기록표_트랙1.md](docs/시험기록표_트랙1.md).

## 10. 팀원 및 역할

| 이름 | 역할 (산출물) | 기여도 |
|---|---|---|
| | | % |
