#!/usr/bin/env bash
# End-to-end check of a running Gannet stack through the web proxy: a replay mission (the first one
# after a model change runs live and builds the cache, about 40 s per 4K frame with a tiled model),
# a second replay that must come from the cache, and a one-frame live mission.
#   bash scripts/smoke_test.sh [base_url]     (default http://localhost:8080)
set -euo pipefail
BASE=${1:-http://localhost:8080}
curl -fsS "$BASE/" | grep -q "<title>Gannet</title>" && echo "web: page served"
curl -fsS "$BASE/api/health" && echo
curl -fsS "$BASE/api/model" | python3 -c "import json,sys; m=json.load(sys.stdin); print('model:', m['model_version'], m['sha256'][:12], 'threshold', m['operating_threshold'])"

# run_mission <json body> <max wait seconds>: prints progress, leaves the mission id in $ID
run_mission() {
  ID=$(curl -fsS -X POST -H 'Content-Type: application/json' -d "$1" "$BASE/api/missions" | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")
  echo "mission $1: $ID"
  local waited=0 last=""
  while [ "$waited" -le "$2" ]; do
    STATUS=$(curl -fsS "$BASE/api/missions/$ID" | python3 -c "import json,sys; m=json.load(sys.stdin); print(m['status'], m['frames_done'], m['frames_total'], 'from_cache=' + str(m['from_cache']))")
    [ "$STATUS" != "$last" ] && echo "  $STATUS" && last=$STATUS
    case $STATUS in completed*) return 0 ;; failed*) echo "mission failed"; exit 1 ;; esac
    sleep 5; waited=$((waited + 5))
  done
  echo "timed out after $2 s"; exit 1
}

# check_frames: every frame processed, detections stored; prints inference timing
check_frames() {
  curl -fsS "$BASE/api/missions/$ID/frames" | python3 -c "
import json, sys, statistics
f = json.load(sys.stdin)
ms = sorted(x['inference_ms'] for x in f if x['inference_ms'])
n = sum(len(x['detections']) for x in f)
p95 = ms[min(len(ms) - 1, round(0.95 * (len(ms) - 1)))]
print(f'  frames processed: {sum(x[\"processed\"] for x in f)}/{len(f)}, detections stored: {n}, '
      f'inference p50 {statistics.median(ms):.0f} ms, p95 {p95:.0f} ms')
assert all(x['processed'] for x in f) and n > 0
"
}

run_mission '{}' 1500 && check_frames
run_mission '{}' 120
curl -fsS "$BASE/api/missions/$ID" | python3 -c "import json,sys; assert json.load(sys.stdin)['from_cache'] is True, 'second replay did not use the cache'" && echo "  replayed from cache"
check_frames
run_mission '{"mode": "live", "frame": 0}' 300 && check_frames

FRAME=$(curl -fsS "$BASE/api/missions/$ID/frames" | python3 -c "import json,sys; print(json.load(sys.stdin)[0]['id'])")
curl -fsS -o /dev/null -w "frame image: HTTP %{http_code}, %{size_download} bytes\n" "$BASE/api/frames/$FRAME/image"
echo "SMOKE TEST PASSED"
