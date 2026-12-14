# Hosting and profile

Live at https://gannet-sheham.northcentralus.cloudapp.azure.com. Measured 2026-12-14 on the running server with model `frcnn-r50-tiled-20261213`.

## What runs where

One Azure VM, always on: **D4ds_v6**, 4 vCPU, 16 GB RAM, 29 GB disk, North Central US, about $6 a day on free credit. Docker Compose runs five containers:

| Container | Job | Image |
|---|---|---|
| caddy | HTTPS (Let's Encrypt) and the public entry, ports 80 and 443 | caddy:2 |
| web | nginx serving the React build, proxying `/api` | gannet-web, 103 MB |
| api | FastAPI: missions, frames, crops, reviews, model card | gannet-serving, 560 MB |
| worker | One process, one mission at a time: ONNX Runtime on CPU, tiled | gannet-serving (same image) |
| db | PostgreSQL 17: missions, frames, detections, review events, model versions | postgres:17 |

No PyTorch on the server: the ONNX graph is the only link to training. Deploys ship committed code with `git archive` and the model with `scp` plus a checksum check (`scripts/deploy.sh`), then run `scripts/smoke_test.sh` against the live site. CI (GitHub Actions) runs the tests against a real PostgreSQL and builds both images on every push.

## Memory

`docker stats`, idle and during a live run:

| Container | Idle | During a live run |
|---|---|---|
| worker (model loaded) | 808 MB | **879 MB peak**, about 390% CPU (all 4 cores) |
| api | 73 MB | |
| db | 47 MB | |
| caddy + web | 17 MB | |

The whole VM uses 1.8 GB of 16 GB at idle, and the containers peak at about 1 GB together, inside the handbook's 2 GB floor. Inference is limited by CPU, not memory.

## Latency

**Inference** (worker, ONNX Runtime, 4 threads, 15 tiles of 1024 px per 3840 × 2160 frame): **p50 18.7 s, p95 18.8 s** per frame over 12 frames, about 1.25 s per tile. A one-frame live run measured 18.8 s while being profiled.

**API on the server** (through nginx, 20 requests each):

| Call | p50 | p95 |
|---|---|---|
| Model card | 1 ms | 1 ms |
| 4K frame image (file) | 3 ms | 3 ms |
| Mission frames with detections | 5 ms | 6 ms |
| Review (confirm or reset, one transaction) | 5 ms | 7 ms |
| Mission list with counts | 17 ms | 18 ms |
| Detection crop (decodes the 4K JPEG) | 38 ms | 43 ms |
| Frame image with heavy fog applied | 218 ms | 231 ms |

**From a client in Newfoundland** (10 requests each): page 271 ms, frames API 332 ms, a 455 KB 4K frame 608 ms (p50). A replay mission shows its first frame after 2.1 s and all 12 frames after 12.8 s.

## Limits

- **One worker.** Missions queue; a live run (about 19 s) waits behind any mission ahead of it. Up to 10 missions can be pending before the API answers 429.
- **CPU only.** 19 s per 4K frame rules out live video. Demo missions replay detections computed once by the same worker code (cached per sequence and model checksum); the live check shows the real cost.
- **Crops and fog decode the full 4K JPEG on each request.** Browsers cache them for a day; a server-side cache would help if many people opened the same alerts.
- **No auth.** Anyone with the link can start missions and review alerts; reviews record no operator name (decisions.md).

## If it had to scale

In order of payoff: a GPU worker (tile inference drops from about 1.25 s to tens of milliseconds), several workers pulling from the same queue (the claim query already uses `SKIP LOCKED`), batching the 15 tiles of a frame into one model call, and caching crops. None of these change the API or the inference contract.
