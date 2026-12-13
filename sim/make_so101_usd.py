#!/usr/bin/env python3
"""SO-101 URDF(TheRobotStudio 공식 저장소)를 Isaac Sim USD로 변환한다.

입력: assets/so101/so101_new_calib.urdf  (관절 0점 = 각 관절 범위의 가운데, LeRobot 새 보정과 같은 규약)
출력: assets/so101/so101.usd

변환 설정과 이유
- fix_base=True        : 팔 받침대를 바닥에 고정한다 (실물도 책상에 클램프로 고정).
- merge_fixed_joints=False : gripper_frame_link(그리퍼 끝 틀)를 남겨 순기구학 확인에 쓴다.
- convex_decomp=True   : 그리퍼 몸체를 볼록 껍질 하나로 만들면 두 집게 사이 빈 공간까지 막혀 큐브를 못 잡는다.
                         볼록 분해로 집게 모양을 살린다.
- 관절 drive 게인은 여기서 정하지 않고 장면 스크립트(world.py)에서 덮어쓴다 (조정 기록을 한 곳에 둔다).

사용법:
    conda activate env_isaac51
    python sim/make_so101_usd.py
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
URDF = ROOT / 'assets' / 'so101' / 'so101_new_calib.urdf'
OUT = ROOT / 'assets' / 'so101' / 'so101.usd'


def main() -> None:
    # SimulationApp을 먼저 띄워야 isaacsim 모듈을 import 할 수 있다.
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True})

    from isaacsim.core.utils.extensions import enable_extension
    enable_extension('isaacsim.asset.importer.urdf')
    import omni.kit.commands
    from isaacsim.asset.importer.urdf._urdf import UrdfJointTargetType

    _, cfg = omni.kit.commands.execute('URDFCreateImportConfig')
    cfg.fix_base = True
    cfg.merge_fixed_joints = False
    cfg.convex_decomp = True
    cfg.import_inertia_tensor = True
    cfg.self_collision = False
    cfg.distance_scale = 1.0
    cfg.make_default_prim = True
    cfg.create_physics_scene = False
    cfg.default_drive_type = UrdfJointTargetType.JOINT_DRIVE_POSITION  # 열거형으로 줘야 한다
    ok, prim_path = omni.kit.commands.execute(
        'URDFParseAndImportFile',
        urdf_path=str(URDF),
        import_config=cfg,
        dest_path=str(OUT),
        get_articulation_root=True,
    )
    print(f'import ok={ok} articulation_root={prim_path}', flush=True)
    print(f'USD: {OUT} exists={OUT.exists()}', flush=True)
    sys.stdout.flush()
    app.close()


if __name__ == '__main__':
    main()
