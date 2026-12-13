"""Isaac Sim 장면 구성: 바닥, 라인 트랙, 정지선, Duckiebot, 작업대, SO-101, 큐브.

SimulationApp을 띄운 뒤에 import 해야 한다 (isaacsim·pxr 모듈이 그때 생긴다).
배치값은 모두 config/layout.yaml에서 읽는다.
"""
from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass, field

import numpy as np
import yaml
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

import track_geom

ROOT = pathlib.Path(__file__).resolve().parents[1]
LAYOUT_FILE = ROOT / 'config' / 'layout.yaml'
WAYPOINT_FILE = ROOT / 'config' / 'so101_waypoints.yaml'
SO101_USD = ROOT / 'assets' / 'so101' / 'so101.usd'

DUCKIE = '/World/Duckiebot'
CHASSIS = f'{DUCKIE}/chassis'
SO101 = '/World/so101'
CUBE = '/World/cube'
PAN_AXIS_IN_BASE = np.array([0.0388353, 0.0])


def load_config() -> tuple[dict, dict]:
    layout = yaml.safe_load(LAYOUT_FILE.read_text(encoding='utf-8'))
    waypoints = yaml.safe_load(WAYPOINT_FILE.read_text(encoding='utf-8'))
    return layout, waypoints


def yaw_quat(yaw_rad: float) -> np.ndarray:
    """z축 회전 쿼터니언 (w, x, y, z)."""
    return np.array([math.cos(yaw_rad / 2), 0.0, 0.0, math.sin(yaw_rad / 2)])


# ---------------------------------------------------------------- USD 도우미
def _material(stage, path: str, color, emissive=None) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f'{path}/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8)
    if emissive is not None:
        shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def _bind(prim, mat) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def physics_material(stage, path: str, static: float, dynamic: float, combine: str = 'average',
                     restitution: float = 0.0) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static)
    api.CreateDynamicFrictionAttr(dynamic)
    api.CreateRestitutionAttr(restitution)
    px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    px.CreateFrictionCombineModeAttr(combine)
    return mat


def _bind_physics(prim, mat) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        mat, UsdShade.Tokens.weakerThanDescendants, 'physics')


def box(stage, path, size, pos, color=None, collision=True, yaw=0.0, mat=None):
    """크기 size(x, y, z)의 상자. 위치 pos는 부모 기준."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if yaw:
        xf.AddRotateZOp().Set(math.degrees(yaw))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    if color is not None:
        _bind(cube.GetPrim(), mat or _material(stage, f'/World/Looks/{path.strip("/").replace("/", "_")}', color))
    if collision:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def sphere(stage, path, radius, pos, color=None, collision=True):
    sp = UsdGeom.Sphere.Define(stage, path)
    sp.CreateRadiusAttr(radius)
    UsdGeom.Xformable(sp).AddTranslateOp().Set(Gf.Vec3d(*pos))
    if color is not None:
        _bind(sp.GetPrim(), _material(stage, f'/World/Looks/{path.strip("/").replace("/", "_")}', color))
    if collision:
        UsdPhysics.CollisionAPI.Apply(sp.GetPrim())
    return sp


# ---------------------------------------------------------------- 장면 요소
def build_environment(stage, layout) -> None:
    UsdLux.DomeLight.Define(stage, '/World/Lights/dome').CreateIntensityAttr(800.0)
    sun = UsdLux.DistantLight.Define(stage, '/World/Lights/sun')
    sun.CreateIntensityAttr(1500.0)
    sun.CreateAngleAttr(1.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 20.0, 0.0))

    fl = layout['floor']
    floor = box(stage, '/World/floor', [*fl['size'], 0.02], [*fl['center'], -0.01], fl['color'])
    _bind_physics(floor.GetPrim(), physics_material(stage, '/World/PhysicsMaterials/floor',
                                                     fl['friction'], fl['friction']))


def track_segments(layout) -> list[tuple[np.ndarray, np.ndarray]]:
    """라인 중심선을 선분 목록으로 (곡선은 2.5°마다 나눈다). 계산은 track_geom.py."""
    return track_geom.segments(layout['track'])


def build_track(stage, layout) -> None:
    """검은 라인과 빨간 정지선: 얇은 평판, collision 없음 (바퀴가 걸리지 않게)."""
    tr = layout['track']
    w = tr['line_width']
    line_mat = _material(stage, '/World/Looks/line', tr['line_color'])
    UsdGeom.Xform.Define(stage, '/World/Track')
    for i, (a, b) in enumerate(track_segments(layout)):
        d = b - a
        length = float(np.linalg.norm(d)) + w * 0.5   # 곡선 이음매 틈 방지로 살짝 겹침
        mid = (a + b) / 2
        box(stage, f'/World/Track/line_{i:02d}', [length, w, 0.001], [mid[0], mid[1], 0.0006],
            tr['line_color'], collision=False, yaw=math.atan2(d[1], d[0]), mat=line_mat)
    sl = tr['stop_line']
    # 정지선은 마지막 직선을 가로지른다 → 진행 방향으로 얇고(size_along) 가로로 길다(size_across)
    end_yaw = math.radians(track_geom.end_pose(tr)[2])
    box(stage, '/World/Track/stop_line', [sl['size_along'], sl['size_across'], 0.001],
        [sl['center'][0], sl['center'][1], 0.0012], sl['color'], collision=False, yaw=end_yaw)


@dataclass
class DuckieHandles:
    led_shader_path: str
    camera_path: str
    wheel_joint_names: tuple = ('left_wheel_joint', 'right_wheel_joint')


def build_duckiebot(stage, layout) -> DuckieHandles:
    """차동구동 Duckiebot Articulation.

    구조: chassis(본체·적재함·캐스터·마스트·LED·카메라) + 좌우 바퀴 강체 2개 + 회전 관절 2개(속도 drive).
    chassis 틀 원점 = 두 바퀴 축의 가운데 (지면 위 r), +x = 전진 방향.
    바퀴 collision은 구(sphere)로 둔다: 평지에서 원기둥과 접점이 같고 PhysX에서 가장 안정적이다.
    """
    d = layout['duckiebot']
    r, L = d['wheel_radius'], d['wheel_base']
    UsdGeom.Xform.Define(stage, DUCKIE)
    ch = UsdGeom.Xform.Define(stage, CHASSIS)
    ch.AddTranslateOp().Set(Gf.Vec3d(0, 0, r))
    ch.AddOrientOp().Set(Gf.Quatf(1, 0, 0, 0))
    prim = ch.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(d['chassis_mass'])
    mass.CreateCenterOfMassAttr(Gf.Vec3f(-0.02, 0.0, 0.0))   # 바퀴 축과 캐스터 사이 → 앞뒤로 넘어지지 않음
    UsdPhysics.ArticulationRootAPI.Apply(prim)
    art = PhysxSchema.PhysxArticulationAPI.Apply(prim)
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(16)
    art.CreateSolverVelocityIterationCountAttr(4)

    body_col = (0.20, 0.20, 0.22)
    sx, sy, sz = d['chassis_size']
    bottom = 0.02 - r                       # 차체 밑면 지면 2 cm
    box(stage, f'{CHASSIS}/body', [sx, sy, sz], [d['chassis_center_x'], 0, bottom + sz / 2], body_col)
    top = bottom + sz
    # 적재함: 바닥판(지면 bed_floor_z) + 벽 4개. 받침 기둥이 차체 윗면과 잇는다.
    bed_col = (0.95, 0.80, 0.10)
    floor_top = d['bed_floor_z'] - r
    inner, wall_t, wall_h, bx = d['bed_inner'], 0.004, d['bed_wall_h'], d['bed_center_x']
    outer = inner + 2 * wall_t
    box(stage, f'{CHASSIS}/bed_riser', [0.06, 0.05, floor_top - 0.005 - top], [bx, 0, (top + floor_top - 0.005) / 2], body_col)
    box(stage, f'{CHASSIS}/bed_floor', [outer, outer, 0.005], [bx, 0, floor_top - 0.0025], bed_col)
    for name, size, pos in [
        ('bed_wall_front', [wall_t, outer, wall_h], [bx + outer / 2 - wall_t / 2, 0, floor_top + wall_h / 2]),
        ('bed_wall_back', [wall_t, outer, wall_h], [bx - outer / 2 + wall_t / 2, 0, floor_top + wall_h / 2]),
        ('bed_wall_left', [outer, wall_t, wall_h], [bx, outer / 2 - wall_t / 2, floor_top + wall_h / 2]),
        ('bed_wall_right', [outer, wall_t, wall_h], [bx, -outer / 2 + wall_t / 2, floor_top + wall_h / 2]),
    ]:
        box(stage, f'{CHASSIS}/{name}', size, pos, bed_col)
    # 캐스터(뒤)·스키드(앞): 마찰이 작은 구 (layout caster_friction, 결합 min). 앞 스키드는 3 mm 띄워 급정거 때만 닿는다.
    cf = d['caster_friction']
    slick = physics_material(stage, '/World/PhysicsMaterials/caster', cf, cf, combine='min')
    cr = d['caster_radius']
    for name, x, lift in [('caster', d['caster_x'], 0.0), ('front_skid', 0.065, 0.003)]:
        sp = sphere(stage, f'{CHASSIS}/{name}', cr, [x, 0, cr - r + lift], (0.6, 0.6, 0.6))
        _bind_physics(sp.GetPrim(), slick)
    # 카메라 마스트(보이기만), LED(보이기만), 카메라
    cam = d['camera']
    cam_z = cam['height'] - r
    box(stage, f'{CHASSIS}/mast', [0.012, 0.03, cam_z - top + 0.01], [cam['x'] - 0.012, 0, (top + cam_z + 0.01) / 2],
        body_col, collision=False)
    led_mat_path = '/World/Looks/duckie_led'
    led_mat = _material(stage, led_mat_path, (0.1, 0.1, 0.1), emissive=(0.0, 0.0, 0.0))
    led = sphere(stage, f'{CHASSIS}/led', 0.011, [cam['x'] - 0.012, 0, cam_z + 0.025], collision=False)
    _bind(led.GetPrim(), led_mat)

    # 바퀴
    # 바퀴 마찰 1.5, 결합 max: 평균 결합(0.85)에서는 정지 중에도 접촉점이 0.18 mm/s씩 미끄러졌다 (sim/tools/test_creep.py)
    wheel_mat = physics_material(stage, '/World/PhysicsMaterials/wheel', 1.5, 1.5, combine='max')
    for side, sign in (('left', 1.0), ('right', -1.0)):
        wpath = f'{DUCKIE}/{side}_wheel'
        wx = UsdGeom.Xform.Define(stage, wpath)
        wx.AddTranslateOp().Set(Gf.Vec3d(0, sign * L / 2, r))
        wx.AddOrientOp().Set(Gf.Quatf(1, 0, 0, 0))
        UsdPhysics.RigidBodyAPI.Apply(wx.GetPrim())
        UsdPhysics.MassAPI.Apply(wx.GetPrim()).CreateMassAttr(d['wheel_mass'])
        vis = UsdGeom.Cylinder.Define(stage, f'{wpath}/visual')
        vis.CreateAxisAttr('Y')
        vis.CreateRadiusAttr(r)
        vis.CreateHeightAttr(d['wheel_width'])
        _bind(vis.GetPrim(), _material(stage, f'/World/Looks/{side}_wheel', (0.05, 0.05, 0.05)))
        col = sphere(stage, f'{wpath}/collision', r, [0, 0, 0])
        UsdGeom.Imageable(col).MakeInvisible()
        _bind_physics(col.GetPrim(), wheel_mat)
        j = UsdPhysics.RevoluteJoint.Define(stage, f'{DUCKIE}/{side}_wheel_joint')
        j.CreateAxisAttr('Y')
        j.CreateBody0Rel().SetTargets([CHASSIS])
        j.CreateBody1Rel().SetTargets([wpath])
        j.CreateLocalPos0Attr(Gf.Vec3f(0, sign * L / 2, 0))
        j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        drv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), 'angular')
        drv.CreateTypeAttr('force')
        drv.CreateStiffnessAttr(0.0)          # 속도 제어: 위치 이득 0
        drv.CreateDampingAttr(math.radians(d['wheel_drive']['damping']))   # USD 회전 drive는 도 단위 → ×π/180
        drv.CreateMaxForceAttr(d['wheel_drive']['max_torque'])
        drv.CreateTargetVelocityAttr(0.0)
    return DuckieHandles(led_shader_path=f'{led_mat_path}/Shader', camera_path=f'{CHASSIS}/camera')


@dataclass
class WorkcellHandles:
    so101_base_xy: np.ndarray
    so101_yaw: float
    joint_paths: dict = field(default_factory=dict)


def build_workcell(stage, layout) -> WorkcellHandles:
    """작업대, SO-101(URDF→USD 참조), drive 게인·마찰 설정."""
    from isaacsim.core.utils.stage import add_reference_to_stage
    wc = layout['workcell']
    t = wc['table']
    tmin, tmax = np.array(t['min']), np.array(t['max'])
    box(stage, '/World/table', [*(tmax - tmin), t['height']], [*((tmin + tmax) / 2), t['height'] / 2], t['color'])
    _bind_physics(stage.GetPrimAtPath('/World/table'),
                  physics_material(stage, '/World/PhysicsMaterials/table', 0.8, 0.7))

    yaw = math.radians(wc['so101']['yaw_deg'])
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    base_xy = np.array(wc['so101']['pan_axis']) - rot @ PAN_AXIS_IN_BASE
    add_reference_to_stage(str(SO101_USD), SO101)
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(SO101))
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(base_xy[0], base_xy[1], t['height']))
    xf.AddRotateZOp().Set(math.degrees(yaw))

    drv_cfg = layout['so101_drive']
    grip_mat = physics_material(stage, '/World/PhysicsMaterials/gripper', drv_cfg['jaw_friction'],
                                drv_cfg['jaw_friction'], combine='max')
    joint_paths = {}
    for prim in stage.Traverse():
        p = str(prim.GetPath())
        if not p.startswith(SO101):
            continue
        if prim.GetTypeName() == 'PhysicsRevoluteJoint':
            name = prim.GetName()
            joint_paths[name] = p
            g = drv_cfg['gripper'] if name == 'gripper' else drv_cfg['arm']
            drv = UsdPhysics.DriveAPI.Get(prim, 'angular')
            drv.GetTypeAttr().Set('force')
            drv.GetStiffnessAttr().Set(math.radians(g['stiffness']))   # 설정은 N·m/rad, USD는 N·m/deg
            drv.GetDampingAttr().Set(math.radians(g['damping']))
            drv.GetMaxForceAttr().Set(g['max_torque'])
        if prim.GetName() in ('gripper_link', 'moving_jaw_so101_v1_link'):
            _bind_physics(prim, grip_mat)
    return WorkcellHandles(so101_base_xy=base_xy, so101_yaw=yaw, joint_paths=joint_paths)


def build_cube(world, layout):
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.api.objects import DynamicCuboid
    c = layout['workcell']['cube']
    th = layout['workcell']['table']['height']
    cube = world.scene.add(DynamicCuboid(
        prim_path=CUBE, name='cube', position=np.array([*c['position'], th + c['size'] / 2]),
        size=c['size'], mass=c['mass'], color=np.array(c['color'])))
    cube.apply_physics_material(PhysicsMaterial(
        prim_path='/World/PhysicsMaterials/cube', static_friction=c['friction'],
        dynamic_friction=c['friction'], restitution=0.0))
    return cube


def cube_home(layout) -> np.ndarray:
    c = layout['workcell']['cube']
    return np.array([*c['position'], layout['workcell']['table']['height'] + c['size'] / 2])


def build_all(world, layout):
    stage = world.stage
    UsdGeom.Xform.Define(stage, '/World/Looks')
    build_environment(stage, layout)
    build_track(stage, layout)
    duck = build_duckiebot(stage, layout)
    wc = build_workcell(stage, layout)
    cube = build_cube(world, layout)
    return duck, wc, cube
