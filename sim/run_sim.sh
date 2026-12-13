#!/usr/bin/env bash
# Isaac Sim 장면 + ROS 2 브리지 실행.
# Isaac 내장 ROS 2(Humble, Python 3.11) 라이브러리를 쓰므로 이 터미널에서는 /opt/ros/humble을 source 하지 않는다.
#   사용 예: sim/run_sim.sh                 (GUI)
#            sim/run_sim.sh --headless --start -0.2 0.05 10
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_PY="${ISAAC_PY:-$HOME/miniconda3/envs/env_isaac51/bin/python}"
export OMNI_KIT_ACCEPT_EULA=YES
# import isaacsim 은 Kit을 부팅하므로 쓰지 않고 site-packages 경로로 찾는다
SITE="$("$ISAAC_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
BRIDGE="$SITE/isaacsim/exts/isaacsim.ros2.bridge"
[ -d "$BRIDGE/humble/lib" ] || { echo "ROS 2 브리지 확장을 찾지 못함: $BRIDGE" >&2; exit 1; }

# 시스템 ROS 환경이 섞이면 Python 3.10용 모듈을 잘못 불러온다 → 지운다
unset PYTHONPATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
export ROS_DISTRO=humble
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-1}"       # ~/.bashrc의 humble 별칭과 같은 도메인
export LD_LIBRARY_PATH="$BRIDGE/humble/lib:${LD_LIBRARY_PATH:-}"

exec "$ISAAC_PY" "$HERE/world.py" "$@"
