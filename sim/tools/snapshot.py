#!/usr/bin/env python3
"""장면 확인용 스냅샷: 위에서 본 전체 화면 + Duckiebot 카메라 화면을 PNG로 저장한다.

    ~/miniconda3/envs/env_isaac51/bin/python sim/tools/snapshot.py --pose X Y YAW_DEG [--pose ...] --out logs/snap
    (OMNI_KIT_ACCEPT_EULA=YES 필요)
"""
import argparse
import math
import pathlib
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--pose', nargs=3, type=float, action='append', metavar=('X', 'Y', 'YAW_DEG'))
ap.add_argument('--out', default='logs/snap')
ap.add_argument('--arm', default='', help='SO-101 경로점 이름 (예: grasp)')
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({'headless': True, 'width': 1280, 'height': 720})

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import scene  # noqa: E402

layout, wps = scene.load_config()
d = layout['duckiebot']
cam_cfg = d['camera']
world = World(physics_dt=1 / 120, rendering_dt=1 / 30, stage_units_in_meters=1.0)
duck_h, wc_h, cube = scene.build_all(world, layout)
W, H = cam_cfg['resolution']
pitch = math.radians(cam_cfg['pitch_down_deg'])
cam = Camera(prim_path=duck_h.camera_path, resolution=(W, H))
cam.set_local_pose(translation=np.array([cam_cfg['x'], 0, cam_cfg['height'] - d['wheel_radius']]),
                   orientation=np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0]), camera_axes='world')
f = 2.0
hf = math.radians(cam_cfg['hfov_deg'])
cam.set_focal_length(f)
cam.set_horizontal_aperture(2 * f * math.tan(hf / 2))
cam.set_vertical_aperture(2 * f * math.tan(hf / 2) * H / W)
cam.set_clipping_range(0.01, 20)
# 위에서 내려다보는 카메라 (트랙 전체)
top = Camera(prim_path='/World/overview_cam', resolution=(1000, 1000),
             position=np.array([0.65, 0.65, 3.2]), orientation=np.array([0.7071, 0, 0.7071, 0]))
top.set_focal_length(2.0)
top.set_horizontal_aperture(2 * 2.0 * math.tan(math.radians(30)))
top.set_vertical_aperture(2 * 2.0 * math.tan(math.radians(30)))
# 작업 구역 비스듬한 카메라
near = Camera(prim_path='/World/workcell_cam', resolution=(960, 720), position=np.array([1.05, 0.75, 0.55]))
duck = world.scene.add(SingleArticulation(prim_path=scene.CHASSIS, name='duckiebot'))
arm = world.scene.add(SingleArticulation(prim_path=scene.SO101, name='so101'))
world.reset()
for c in (cam, top, near):
    c.initialize()
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
set_camera_view(eye=np.array([1.05, 0.80, 0.50]), target=np.array([1.42, 1.30, 0.05]), camera_prim_path='/World/workcell_cam')
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
names = list(arm.dof_names)
if args.arm:
    wp = {w['name']: w for w in wps['waypoints']}[args.arm]['joints']
    q = np.array([wp[n] for n in names])
else:
    q = np.array([wps['waypoints'][0]['joints'][n] for n in names])
for i, (x, y, yaw) in enumerate(args.pose or [[d['start']['x'], d['start']['y'], d['start']['yaw_deg']]]):
    duck.set_world_pose(position=np.array([x, y, d['wheel_radius'] + 0.001]), orientation=scene.yaw_quat(math.radians(yaw)))
    arm.set_joint_positions(q)
    from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
    for _ in range(20):
        arm.apply_action(ArticulationAction(joint_positions=q))
        world.step(render=True)
    for name, c in (('cam', cam), ('top', top), ('workcell', near)):
        rgba = c.get_rgba()
        if rgba is not None and rgba.size:
            Image.fromarray(np.asarray(rgba[:, :, :3], dtype=np.uint8)).save(out / f'{i:02d}_{name}.png')
    print(f'saved pose {i}: ({x}, {y}, {yaw})', flush=True)
app.close()
