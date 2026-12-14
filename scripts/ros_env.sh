# ROS 2 쪽 터미널 환경: source scripts/ros_env.sh
# conda의 python이 PATH 앞에 있으면 ros2 실행 파일이 다른 Python을 잡을 수 있어 뺀다.
_LOGI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
command -v conda >/dev/null 2>&1 && conda deactivate >/dev/null 2>&1 || true
export PATH="$(echo "$PATH" | tr ':' '\n' | grep -v miniconda | paste -sd:)"
source /opt/ros/humble/setup.bash
source "$_LOGI_ROOT/ros2_ws/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-1}"
export LOGISTICS_ROOT="$_LOGI_ROOT"
echo "ROS 2 Humble + robotics-final-project (ROS_DOMAIN_ID=$ROS_DOMAIN_ID)"
