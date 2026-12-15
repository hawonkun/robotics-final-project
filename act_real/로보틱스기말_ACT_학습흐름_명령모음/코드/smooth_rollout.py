"""후처리: lerobot-rollout 을 감싸, 정책이 낸 관절 명령을 모터에 보내기 직전에 다듬고 매 틱을 기록한다.

설치된 LeRobot 코드는 고치지 않는다. 실행기가 모터 명령을 보내는 한 곳(ThreadSafeRobot.send_action)과
관절값을 읽는 곳(get_observation)을 실행할 때만 감싼다. 정책·추론 방식은 그대로다.

다듬기 (팔 5관절, 틱마다)
1. 저역통과(EMA): y = y_prev + alpha·(정책 명령 − y_prev). alpha 0.5 는 25 Hz 에서 약 1틱(40 ms) 지연.
2. 이동 제한: 한 틱 변화가 관절별 한도를 넘으면 한도로 자른다. 청크가 바뀌는 순간 튀는 명령을 잡는다.
   기본 한도는 v2 시연 24개에서 잰 한 틱 최대 변화(pan 1.4, lift 5.0, elbow 4.8, wrist_flex 3.5,
   wrist_roll 3.4 도)의 약 1.3배라, 시연 속도의 동작은 자르지 않는다. 25 fps 기준 값이다.
그리퍼는 기본으로 다듬지 않는다 (--gripper-alpha 1). 닫는 순간이 늦어지면 파지를 놓치기 때문이다.
0.3 s 이상 명령이 끊겼다가 다시 오면 (에피소드 사이 등) 필터를 처음 상태로 되돌린다.

기록 (CSV, 틱마다): t, raw_<관절> (정책 명령), cmd_<관절> (실제로 보낸 명령), obs_<관절> (읽은 관절값)
-> /usr/bin/python3 tools/jitter_report.py --csv <파일> 로 시연 데이터와 같은 그래프를 그린다.

사용 (Jetson lerobot 컨테이너 안, lerobot-rollout 인자는 그대로 뒤에 붙임)
  /opt/venv/bin/python smooth_rollout.py --smooth on --log /root/so101_lab/outputs/eval/act_s1.csv \
      --robot.type=so101_follower ... --policy.path=... --fps=25 --duration=30 ...
  필터 없이 기록만: --smooth off
"""
import argparse
import atexit
import csv
import os
import sys
import time

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--smooth", choices=["on", "off"], default="on")
ap.add_argument("--alpha", type=float, default=0.5, help="팔 저역통과 계수 (1 = 다듬지 않음)")
ap.add_argument("--max-step", default="2.0,6.5,6.5,4.5,4.5", help="팔 5관절 한 틱 최대 변화 [도]")
ap.add_argument("--gripper-alpha", type=float, default=1.0, help="그리퍼 저역통과 계수 (1 = 다듬지 않음)")
ap.add_argument("--log", default=time.strftime("/root/so101_lab/outputs/eval/rollout_%Y%m%d_%H%M%S.csv"))
args, rest = ap.parse_known_args()
MAX_STEP = [float(v) for v in args.max_step.split(",")]
assert len(MAX_STEP) == 5, "--max-step 는 팔 5관절 값 5개"
sys.argv = ["lerobot-rollout"] + rest

os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
_f = open(args.log, "w", newline="")
_w = csv.writer(_f)
_w.writerow(["t"] + [f"{p}_{j}" for p in ("raw", "cmd", "obs") for j in JOINTS])
atexit.register(_f.close)
S = {"prev": None, "t": None, "t0": None, "obs": {}, "n": 0, "clipped": 0}

try:
    from lerobot.rollout.robot_wrapper import ThreadSafeRobot as Target
except ImportError:  # 실행기 구조가 다른 버전이면 로봇 클래스를 직접 감싼다
    from lerobot.robots.so_follower.so_follower import SOFollower as Target

_orig_obs, _orig_send = Target.get_observation, Target.send_action


def get_observation(self):
    obs = _orig_obs(self)
    S["obs"] = {j: float(obs[f"{j}.pos"]) for j in JOINTS if f"{j}.pos" in obs}
    return obs


def smooth(raw, now):
    prev = S["prev"]
    if prev is None or now - S["t"] > 0.3:
        return dict(raw)
    out = {}
    for i, j in enumerate(JOINTS):
        a = args.gripper_alpha if j == "gripper" else args.alpha
        y = prev[j] + a * (raw[j] - prev[j])
        if j != "gripper":
            d = y - prev[j]
            if abs(d) > MAX_STEP[i]:
                S["clipped"] += 1
                y = prev[j] + (MAX_STEP[i] if d > 0 else -MAX_STEP[i])
        out[j] = y
    return out


def send_action(self, action):
    if not isinstance(action, dict) or any(f"{j}.pos" not in action for j in JOINTS):
        return _orig_send(self, action)
    now = time.perf_counter()
    raw = {j: float(action[f"{j}.pos"]) for j in JOINTS}
    cmd = smooth(raw, now) if args.smooth == "on" else raw
    S["prev"], S["t"] = cmd, now
    if S["t0"] is None:
        S["t0"] = now
    sent = dict(action)
    sent.update({f"{j}.pos": v for j, v in cmd.items()})
    _w.writerow([f"{now - S['t0']:.4f}"] + [f"{d.get(j, float('nan')):.4f}" for d in (raw, cmd, S["obs"]) for j in JOINTS])
    S["n"] += 1
    if S["n"] % 25 == 0:
        _f.flush()
    return _orig_send(self, sent)


Target.get_observation = get_observation
Target.send_action = send_action
print(f"[smooth_rollout] 필터 {args.smooth} (팔 alpha {args.alpha}, 한 틱 한도 {MAX_STEP}, "
      f"그리퍼 alpha {args.gripper_alpha}) · 감싼 곳 {Target.__module__}.{Target.__name__} · 기록 {args.log}",
      flush=True)


def _report():
    print(f"[smooth_rollout] {S['n']}틱 기록, 이동 제한에 걸린 관절 명령 {S['clipped']}번 -> {args.log}", flush=True)


atexit.register(_report)

from lerobot.scripts.lerobot_rollout import main  # noqa: E402

main()
