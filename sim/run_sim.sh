#!/usr/bin/env bash
# Isaac Sim 장면 + ROS 2 브리지 실행.
# Isaac 내장 ROS 2(Humble, Python 3.11) 라이브러리를 쓰므로 이 터미널에서는 /opt/ros/humble을 source 하지 않는다.
#   사용 예: sim/run_sim.sh                 (GUI)
#            sim/run_sim.sh --headless --start -0.2 0.05 10
#
# Isaac Sim Python 찾는 순서 (PC마다 설치 위치가 달라도 같은 명령으로 실행되게)
#   1) 환경변수 ISAAC_PY
#   2) 지금 활성화된 conda/venv (CONDA_PREFIX, VIRTUAL_ENV)
#   3) ~/miniconda3, ~/anaconda3, ~/miniforge3, /opt/conda 아래 conda 환경 (env_isaac51 먼저)
#   4) 모두 없고 ISAAC_DOCKER_IMAGE가 지정되어 있으면 그 Docker 이미지 안에서 실행
#      (이미지 안에 ISAAC_PY 환경변수가 있어야 함. 추가 docker run 인자는 ISAAC_DOCKER_ARGS)
#   PC별 설정(ISAAC_PY, ISAAC_DOCKER_IMAGE 등)은 sim/local.env에 적어 두면 읽는다 (git에 올리지 않음, local.env.example 참고)
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
# shellcheck disable=SC1091
[ -f "$HERE/local.env" ] && [ -z "${ISAAC_IN_DOCKER:-}" ] && source "$HERE/local.env"

has_isaac() {   # $1 = python 경로. import isaacsim 은 Kit을 부팅하므로 쓰지 않고 패키지 위치만 확인한다
  [ -x "$1" ] && "$1" -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("isaacsim") is None)' 2>/dev/null
}

find_isaac_py() {
  if [ -n "${ISAAC_PY:-}" ]; then echo "$ISAAC_PY"; return; fi
  local c
  for c in "${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}"; do
    [ -n "$c" ] && has_isaac "$c" && { echo "$c"; return; }
  done
  for base in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "/opt/conda"; do
    [ -d "$base/envs" ] || continue
    for c in "$base/envs/env_isaac51/bin/python" "$base"/envs/*/bin/python; do
      has_isaac "$c" && { echo "$c"; return; }
    done
  done
}

ISAAC_PY="$(find_isaac_py)"

if [ -z "$ISAAC_PY" ]; then
  if [ -n "${ISAAC_DOCKER_IMAGE:-}" ] && [ -z "${ISAAC_IN_DOCKER:-}" ]; then
    # 저장소를 같은 절대 경로로 붙여 로그·설정 경로가 호스트와 같게 한다. 네트워크·IPC를 호스트와 공유해야
    # 호스트의 ROS 2 노드와 DDS(공유 메모리 포함)로 통신된다.
    echo "[run_sim] 로컬 Isaac Sim이 없어 Docker 이미지 $ISAAC_DOCKER_IMAGE 에서 실행" >&2
    TTY=(); [ -t 0 ] && TTY=(-it)
    # shellcheck disable=SC2086
    exec docker run --rm "${TTY[@]}" --gpus all --network host --ipc host \
      -e DISPLAY="${DISPLAY:-:0}" -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-1}" -e ISAAC_IN_DOCKER=1 \
      -v /tmp/.X11-unix:/tmp/.X11-unix:rw -v "$ROOT:$ROOT" -w "$ROOT" \
      ${ISAAC_DOCKER_ARGS:-} "$ISAAC_DOCKER_IMAGE" \
      bash -lc 'exec "$0" "$@"' "$HERE/run_sim.sh" "$@"
  fi
  cat >&2 <<EOF
Isaac Sim Python을 찾지 못함. 다음 중 하나로 알려 주세요.
  - Isaac Sim이 설치된 conda 환경을 활성화한 뒤 실행 (conda activate env_isaac51)
  - ISAAC_PY=/경로/bin/python sim/run_sim.sh
  - Docker로 실행: ISAAC_DOCKER_IMAGE=<이미지> sim/run_sim.sh  (이미지 안에 ISAAC_PY 환경변수 필요)
EOF
  exit 1
fi
echo "[run_sim] Isaac Sim Python: $ISAAC_PY" >&2

export OMNI_KIT_ACCEPT_EULA=YES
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
