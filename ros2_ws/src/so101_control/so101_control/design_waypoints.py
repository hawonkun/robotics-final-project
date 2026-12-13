#!/usr/bin/env python3
"""경로점 6개를 역기구학으로 설계해 config/so101_waypoints.yaml로 저장한다.

  ① 준비 → ② 접근(큐브 위) → ③ 파지(내려가서 닫기) → ④ 들어올리기 → ⑤ 이동(shoulder_pan 회전, 적재함 위) → ⑥ 놓기(내려가서 열기)

설계 순서
1. layout.yaml의 큐브·도킹 적재함 위치(월드)를 SO-101 base_link 좌표로 바꾼다.
2. 그리퍼가 수직으로 아래를 보고(TCP z축 = 월드 −z), 집게가 반경 바깥으로 벌어지도록 wrist_roll = 0으로 고정한다.
3. 집게가 무는 중심은 TCP에서 반경 방향 GRASP_OFFSET_R 바깥 (Isaac에서 집게 AABB로 확인, 작업과정_기록 3절).
4. 각 목표 TCP 위치에 대해 DLS 역기구학을 풀고, FK로 위치 오차를 다시 계산해 함께 저장한다.

사용법:  python3 -m so101_control.design_waypoints  [--layout config/layout.yaml] [--out config/so101_waypoints.yaml]
"""
from __future__ import annotations

import argparse
import math
import pathlib

import numpy as np
import yaml

from so101_control.kinematics import ARM_JOINTS, SO101Kinematics

ROOT = pathlib.Path(__file__).resolve().parents[4]

PAN_AXIS_IN_BASE = np.array([0.0388353, 0.0])   # URDF shoulder_pan origin xy (base_link 기준)
GRASP_OFFSET_R = 0.033   # m, TCP → 집게 무는 중심 (반경 바깥 방향)
GRASP_DZ = -0.003        # m, TCP 높이 = 큐브 중심 높이 + GRASP_DZ
APPROACH_DZ = 0.07       # m, 큐브 위 접근 높이
LIFT_DZ = 0.075          # m, 들어올리는 높이 (큐브 밑면이 적재함 벽 윗면보다 높게)
PLACE_CLEAR = 0.008      # m, 놓을 때 큐브 밑면과 적재함 바닥 사이 간격
PLACE_ABOVE_DZ = 0.025   # m, 적재함 위 이동 높이 (큐브 밑면이 벽 윗면 +1 cm; 더 높으면 수직 자세로 안 닿음)
# 준비 자세: IK 대신 관절값으로 정함. 팔을 접어 pan 축에서 0.13 m 안, TCP는 작업대 위 0.12 m
# (격자 탐색: 모든 관절이 작업대 4 cm 위, 그리퍼 아래쪽 30° 안, 가장 덜 뻗은 자세). pan은 큐브 방향.
READY_JOINTS = {'shoulder_lift': -1.08, 'elbow_flex': 0.56, 'wrist_flex': 1.58, 'wrist_roll': 0.0}
GRIPPER_READY = 0.0
# 놓기 보정 (적재함 틀: x = Duckiebot 진행 방향, y = 왼쪽) [m]
# 보정 전 B-01~B-03에서 큐브가 3회 모두 적재함 중심 기준 (−6, −17) mm에 놓였다 (집게가 닫히며 큐브를 1.6 cm 밀기 때문).
# 같은 양만큼 반대로 옮겨 큐브가 적재함 가운데 오게 한다.
PLACE_CORRECTION_BED = (0.006, 0.017)
GRIPPER_OPEN = 1.0       # rad, 접근할 때 집게 벌림
GRIPPER_RELEASE = 0.6    # rad, 적재함 안에서 놓을 때 (벽에 닿지 않게 조금만 벌림)
GRIPPER_CLOSED = -0.17   # rad, 큐브에 닿은 뒤에도 더 닫으라는 명령 → drive 토크 상한으로 일정하게 쥔다


def world_to_base(p_xy, pan_axis_w, yaw_deg):
    """월드 xy → SO-101 base_link xy."""
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    base_origin = np.asarray(pan_axis_w) - rot @ PAN_AXIS_IN_BASE
    return rot.T @ (np.asarray(p_xy) - base_origin)


def base_pose_world(pan_axis_w, yaw_deg):
    """base_link 원점의 월드 xy (Isaac 장면 배치에 씀)."""
    yaw = math.radians(yaw_deg)
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    return np.asarray(pan_axis_w) - rot @ PAN_AXIS_IN_BASE


def design(layout: dict, kin: SO101Kinematics) -> dict:
    wc = layout['workcell']
    table_h = wc['table']['height']
    pan_w, yaw = wc['so101']['pan_axis'], wc['so101']['yaw_deg']
    cube = wc['cube']
    duck = layout['duckiebot']

    cube_b = world_to_base(cube['position'], pan_w, yaw)
    dyaw = math.radians(layout['dock']['yaw_deg'])
    corr_w = (PLACE_CORRECTION_BED[0] * np.array([math.cos(dyaw), math.sin(dyaw)])
              + PLACE_CORRECTION_BED[1] * np.array([-math.sin(dyaw), math.cos(dyaw)]))
    bed_b = world_to_base(np.array(layout['dock']['bed_center']) + corr_w, pan_w, yaw)
    cube_z = cube['size'] / 2                                   # 작업대 윗면 기준
    place_cube_z = duck['bed_floor_z'] - table_h + cube['size'] / 2 + PLACE_CLEAR

    def tcp_for(center_b, center_z):
        u = center_b - PAN_AXIS_IN_BASE
        u = u / np.linalg.norm(u)
        xy = center_b - GRASP_OFFSET_R * u
        return np.array([xy[0], xy[1], center_z + GRASP_DZ])

    grasp = tcp_for(cube_b, cube_z)
    place = tcp_for(bed_b, place_cube_z)
    cube_dir = cube_b - PAN_AXIS_IN_BASE
    # 이 URDF에서 shoulder_pan +는 위에서 볼 때 시계 방향 (2절 FK 확인) → pan = −atan2(y, x)
    ready_q = np.array([-math.atan2(cube_dir[1], cube_dir[0]), READY_JOINTS['shoulder_lift'],
                        READY_JOINTS['elbow_flex'], READY_JOINTS['wrist_flex'], READY_JOINTS['wrist_roll']])
    ready = kin.fk(ready_q)[:3, 3]

    targets = [
        ('ready',    '① 준비',        ready,                               GRIPPER_READY,   2.0, 0.0),
        ('approach', '② 접근',        grasp + [0, 0, APPROACH_DZ],          GRIPPER_OPEN,    2.0, 0.0),
        ('grasp',    '③ 파지',        grasp,                               GRIPPER_CLOSED,  1.5, 1.0),
        ('lift',     '④ 들어올리기',  grasp + [0, 0, LIFT_DZ],              GRIPPER_CLOSED,  1.5, 0.0),
        ('move',     '⑤ 이동',        place + [0, 0, PLACE_ABOVE_DZ],       GRIPPER_CLOSED,  2.5, 0.0),
        ('place',    '⑥ 놓기',        place,                               GRIPPER_RELEASE, 1.5, 1.0),
    ]
    out = []
    q_prev = np.array([0.0, -0.3, 0.3, 1.5, 0.0])
    for key, label, tcp, grip, dur, dwell in targets:
        if key == 'ready':
            q, err = ready_q, 0.0
        else:
            q, err = kin.ik(tcp, q0=q_prev, wrist_roll=0.0, down_weight=0.5, iters=500)
        t = kin.fk(q)
        tool = t[:3, :3] @ kin.tool_axis
        tilt = math.degrees(math.acos(np.clip(-tool[2], -1, 1)))
        out.append({
            'name': key, 'label': label,
            'joints': {n: round(float(v), 4) for n, v in zip(ARM_JOINTS, q)} | {'gripper': grip},
            'move_time': dur,           # s, 이전 경로점에서 이 경로점까지 3차 다항식 보간 시간
            'dwell': dwell,             # s, 도착 후 그대로 머무는 시간 (③ 닫기, ⑥ 열기에 씀)
            'tcp_target_base': [round(float(v), 4) for v in tcp],
            'ik_pos_err_mm': round(err * 1000, 2),
            'tool_tilt_deg': round(tilt, 2),
        })
        q_prev = q
    return {
        'frame': 'so101 base_link (작업대 윗면 높이가 z = 0)',
        'cube_center_base': [round(float(v), 4) for v in [*cube_b, cube_z]],
        'bed_center_base': [round(float(v), 4) for v in [*bed_b, duck['bed_floor_z'] - table_h]],
        'gripper': {'open': GRIPPER_OPEN, 'release': GRIPPER_RELEASE, 'closed_cmd': GRIPPER_CLOSED},
        'interpolation': 'cubic',   # 경로점에서 속도 0인 3차 다항식 (관절 공간)
        'waypoints': out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', default=str(ROOT / 'config' / 'layout.yaml'))
    ap.add_argument('--urdf', default=str(ROOT / 'assets' / 'so101' / 'so101_new_calib.urdf'))
    ap.add_argument('--out', default=str(ROOT / 'config' / 'so101_waypoints.yaml'))
    args = ap.parse_args()
    layout = yaml.safe_load(open(args.layout, encoding='utf-8'))
    kin = SO101Kinematics(args.urdf)
    result = design(layout, kin)
    base_xy = base_pose_world(layout['workcell']['so101']['pan_axis'], layout['workcell']['so101']['yaw_deg'])
    print(f"base_link 월드 위치: ({base_xy[0]:.4f}, {base_xy[1]:.4f}), yaw {layout['workcell']['so101']['yaw_deg']}°")
    print(f"큐브 중심(base): {result['cube_center_base']}, 적재함 중심(base): {result['bed_center_base']}")
    print(f"{'경로점':10s} " + ' '.join(f'{n:>13s}' for n in ARM_JOINTS + ('gripper',)) + '  IK오차mm  기울기°')
    for w in result['waypoints']:
        js = w['joints']
        print(f"{w['label']:10s} " + ' '.join(f"{js[n]:+8.3f}({math.degrees(js[n]):+5.0f})" for n in ARM_JOINTS + ('gripper',))
              + f"  {w['ik_pos_err_mm']:7.2f}  {w['tool_tilt_deg']:6.2f}")
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write('# design_waypoints.py가 생성 (손으로 고치면 다음 생성 때 덮어씀). 관절 단위 rad.\n')
        yaml.safe_dump(result, f, allow_unicode=True, sort_keys=False)
    print(f'저장: {args.out}')


if __name__ == '__main__':
    main()
