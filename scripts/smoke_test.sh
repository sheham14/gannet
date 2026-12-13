#!/usr/bin/env bash
# End-to-end check of a running Gannet stack: start a mission through the web proxy, wait for it,
# and confirm frames were processed and detections stored.
#   bash scripts/smoke_test.sh [base_url]     (default http://localhost:8080)
set -euo pipefail
BASE=${1:-http://localhost:8080}
curl -fsS "$BASE/" | grep -q "<title>Gannet</title>" && echo "web: page served"
curl -fsS "$BASE/api/health" && echo
curl -fsS "$BASE/api/model" | python3 -c "import json,sys; m=json.load(sys.stdin); print('model:', m['model_version'], m['sha256'][:12])"
ID=$(curl -fsS -X POST -H 'Content-Type: application/json' -d '{}' "$BASE/api/missions" | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")
echo "mission: $ID"
for i in $(seq 1 120); do
  STATUS=$(curl -fsS "$BASE/api/missions/$ID" | python3 -c "import json,sys; m=json.load(sys.stdin); print(m['status'], m['frames_done'], m['frames_total'])")
  echo "  $STATUS"
  case $STATUS in completed*|failed*) break ;; esac
  sleep 5
done
curl -fsS "$BASE/api/missions/$ID/frames" | python3 -c "
import json, sys, statistics
f = json.load(sys.stdin)
ms = [x['inference_ms'] for x in f if x['inference_ms']]
n = sum(len(x['detections']) for x in f)
hi = sum(1 for x in f for d in x['detections'] if d['score'] >= 0.5)
print(f'frames processed: {sum(x[\"processed\"] for x in f)}/{len(f)}, detections stored: {n} (>= 0.5: {hi}), '
      f'inference median {statistics.median(ms):.0f} ms')
assert all(x['processed'] for x in f) and n > 0
"
FRAME=$(curl -fsS "$BASE/api/missions/$ID/frames" | python3 -c "import json,sys; print(json.load(sys.stdin)[0]['id'])")
curl -fsS -o /dev/null -w "frame image: HTTP %{http_code}, %{size_download} bytes\n" "$BASE/api/frames/$FRAME/image"
echo "SMOKE TEST PASSED"
