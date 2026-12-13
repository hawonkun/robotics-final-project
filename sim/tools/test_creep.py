#!/usr/bin/env python3
"""정지한 Duckiebot이 바퀴는 안 도는데 조금씩 밀리는 현상(접촉 creep) 원인 실험.

  python sim/tools/test_creep.py VARIANT    (VARIANT: base | friction | dt240 | cylinder | nocaster)
명령 0으로 20 s 둔 뒤 바퀴 축 위치 변화와 바퀴 관절 속도를 출력한다.
"""
import math
import pathlib
import sys

variant = sys.argv[1] if len(sys.argv) > 1 else 'base'
from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({'headless': True})
import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from pxr import PhysxSchema, UsdGeom, UsdPhysics  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import scene  # noqa: E402

layout, _ = scene.load_config()
dt = 1 / 240 if variant == 'dt240' else 1 / 120
world = World(physics_dt=dt, rendering_dt=1 / 30, stage_units_in_meters=1.0)
stage = world.stage
UsdGeom.Xform.Define(stage, '/World/Looks')
scene.build_environment(stage, layout)
h = scene.build_duckiebot(stage, layout)
if variant == 'friction':
    for p in ('/World/PhysicsMaterials/wheel', '/World/PhysicsMaterials/floor'):
        PhysxSchema.PhysxMaterialAPI(stage.GetPrimAtPath(p)).GetFrictionCombineModeAttr().Set('max')
        UsdPhysics.MaterialAPI(stage.GetPrimAtPath(p)).GetStaticFrictionAttr().Set(1.5)
        UsdPhysics.MaterialAPI(stage.GetPrimAtPath(p)).GetDynamicFrictionAttr().Set(1.5)
if variant == 'cylinder':
    d = layout['duckiebot']
    for side in ('left', 'right'):
        stage.RemovePrim(f'{scene.DUCKIE}/{side}_wheel/collision')
        UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(f'{scene.DUCKIE}/{side}_wheel/visual'))
        scene._bind_physics(stage.GetPrimAtPath(f'{scene.DUCKIE}/{side}_wheel/visual'),
                            UsdShadeMat := __import__('pxr').UsdShade.Material(stage.GetPrimAtPath('/World/PhysicsMaterials/wheel')))
if variant == 'nocaster':
    UsdPhysics.CollisionAPI(stage.GetPrimAtPath(f'{scene.CHASSIS}/caster')).GetCollisionEnabledAttr().Set(False)
    # 캐스터 대신 바퀴 축 바로 아래 앞뒤 균형: 무게중심을 축 위로
    UsdPhysics.MassAPI(stage.GetPrimAtPath(scene.CHASSIS)).GetCenterOfMassAttr().Set((0.0, 0.0, -0.02))
duck = world.scene.add(SingleArticulation(prim_path=scene.CHASSIS, name='duck'))
world.reset()
duck.set_world_pose(position=np.array([0.0, 0.0, 0.034]), orientation=scene.yaw_quat(0.0))
idx = [duck.get_dof_index(n) for n in h.wheel_joint_names]
for _ in range(60):   # 2 s 가라앉힘
    duck.apply_action(ArticulationAction(joint_velocities=np.zeros(2), joint_indices=np.array(idx)))
    world.step(render=False)
p0, q0 = duck.get_world_pose()
for _ in range(600):  # 20 s
    duck.apply_action(ArticulationAction(joint_velocities=np.zeros(2), joint_indices=np.array(idx)))
    world.step(render=False)
p1, q1 = duck.get_world_pose()
yaw = lambda q: math.degrees(2 * math.atan2(q[3], q[0]))  # noqa: E731
print(f'RESULT {variant}: 20 s 동안 이동 dx={1000*(p1[0]-p0[0]):+.2f} mm dy={1000*(p1[1]-p0[1]):+.2f} mm '
      f'dyaw={yaw(q1)-yaw(q0):+.3f}°, 바퀴 ω={np.round(duck.get_joint_velocities()[idx], 5)}, z={p1[2]:.4f}', flush=True)
app.close()
