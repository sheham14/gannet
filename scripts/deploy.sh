#!/usr/bin/env bash
# Deploy the committed code and a model to the Gannet server, then run the smoke test.
#
#   bash scripts/deploy.sh [model_version]      (default: frcnn-r50-cocostock)
#
# Ships `git archive HEAD` (so only committed code goes out; the repo is private, so the server
# doesn't clone), copies the model file only if its checksum differs, creates the server's .env on
# first deploy (random database password), rebuilds and restarts the stack behind Caddy (ports 80 and 443).
# Server and key: GANNET_HOST (default azureuser@20.221.209.185), GANNET_KEY (default ~/.ssh/gannet_azure).
# HTTPS: GANNET_DOMAIN (default gannet-sheham.northcentralus.cloudapp.azure.com) is served by Caddy.
set -euo pipefail
cd "$(dirname "$0")/.."

HOST=${GANNET_HOST:-azureuser@20.221.209.185}
KEY=${GANNET_KEY:-$HOME/.ssh/gannet_azure}
MODEL=${1:-frcnn-r50-cocostock}
DOMAIN=${GANNET_DOMAIN:-gannet-sheham.northcentralus.cloudapp.azure.com}
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes "$HOST")

[ -z "$(git status --porcelain -- gannet contracts serving web docker-compose.yml)" ] \
  || { echo "deploy.sh: uncommitted changes in deployed paths; commit first"; exit 1; }
[ -f "models/$MODEL/model.onnx" ] || { echo "deploy.sh: models/$MODEL/model.onnx not found"; exit 1; }
want=$(python3 -c "import json; print(json.load(open('models/$MODEL/manifest.json'))['sha256'])")

echo "== code $(git rev-parse --short HEAD) -> $HOST"
git archive --format=tar HEAD -- gannet contracts serving web docker-compose.yml .dockerignore .env.example \
    "models/$MODEL/manifest.json" | "${SSH[@]}" 'mkdir -p ~/gannet && tar -x -C ~/gannet'

have=$("${SSH[@]}" "sha256sum ~/gannet/models/$MODEL/model.onnx 2>/dev/null | cut -c1-64" || true)
if [ "$have" != "$want" ]; then
  echo "== model $MODEL ($(du -h "models/$MODEL/model.onnx" | cut -f1))"
  scp -q -i "$KEY" -o IdentitiesOnly=yes "models/$MODEL/model.onnx" "$HOST:gannet/models/$MODEL/model.onnx"
  have=$("${SSH[@]}" "sha256sum ~/gannet/models/$MODEL/model.onnx | cut -c1-64")
  [ "$have" = "$want" ] || { echo "deploy.sh: model checksum mismatch after copy"; exit 1; }
fi
echo "== model checksum OK"

"${SSH[@]}" "cd ~/gannet && { test -f .env || { cp .env.example .env && chmod 600 .env &&
  sed -i \"s/^POSTGRES_PASSWORD=.*/POSTGRES_PASSWORD=\$(openssl rand -hex 24)/; s/^GANNET_ORT_THREADS=.*/GANNET_ORT_THREADS=4/\" .env; }; } &&
  sed -i 's/^GANNET_MODEL=.*/GANNET_MODEL=$MODEL/; s/^WEB_PORT=.*/WEB_PORT=8080/; /^#* *GANNET_DOMAIN=/d' .env && echo 'GANNET_DOMAIN=$DOMAIN' >> .env &&
  sudo docker compose --profile https up -d --build --remove-orphans 2>&1 | grep -iE 'error|built|started' ;
  for i in \$(seq 1 40); do sudo docker compose --profile https ps --format '{{.Service}} {{.Status}}' | grep -q 'api.*(healthy)' && break; sleep 3; done;
  sudo docker compose --profile https ps --format 'table {{.Service}}\t{{.Status}}'"

echo "== smoke test"
bash scripts/smoke_test.sh "https://$DOMAIN"
