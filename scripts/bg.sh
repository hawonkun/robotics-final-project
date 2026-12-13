#!/usr/bin/env bash
# 백그라운드 실행 도우미 (시험 자동화용): 프로세스 그룹째 띄우고 끈다.
#   scripts/bg.sh start NAME LOGFILE CMD...   → logs/NAME.pgid 에 그룹 ID 저장
#   scripts/bg.sh stop NAME                    → 그 그룹 전체에 SIGTERM, 5 s 뒤에도 남으면 SIGKILL
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$1" in
  start) name=$2; log=$3; shift 3
         setsid "$@" > "$log" 2>&1 < /dev/null &
         echo $! > "$ROOT/logs/$name.pgid"; echo "$name started (pgid $(cat "$ROOT/logs/$name.pgid"))" ;;
  stop)  f="$ROOT/logs/$2.pgid"; [ -f "$f" ] || { echo "no $2"; exit 0; }
         pg=$(cat "$f"); kill -TERM -- "-$pg" 2>/dev/null
         for i in 1 2 3 4 5; do sleep 1; kill -0 -- "-$pg" 2>/dev/null || break; done
         kill -KILL -- "-$pg" 2>/dev/null; rm -f "$f"; echo "$2 stopped" ;;
esac
