# Architecture

Gannet has two halves joined by one file: a training side that produces an ONNX model, and a serving side that runs it. The interfaces between components are fixed in [contracts.md](contracts.md); every component follows them.

## Components

| Component | Where | Job |
|---|---|---|
| Data preparation | `scripts/build_coco.py`, `make_splits.py`, `build_tiles.py` | Dataset metadata to COCO files; whole-flight splits; 1024 px training tiles |
| Training | `scripts/train.py`, `configs/` | Detectron2 Faster R-CNN; manifests and metrics per run in `experiments/` |
| Evaluation | `scripts/evaluate.py`, `sweep.py`, `error_analysis.py`, `fog_report.py` | COCO AP, recall and false alerts at a threshold, sweeps, error analysis, fog |
| Export | `scripts/export_onnx.py`, `check_parity.py` | ONNX graph plus manifest; parity against PyTorch on the same inputs |
| Shared library | `gannet/` | Classes, preprocessing, ONNX inference, tiling and merge, fog. Used by evaluation and serving alike |
| Worker | `serving/app/worker.py` | Claims missions, runs the model, stores detections |
| API | `serving/app/main.py` | Missions, frames, crops, reviews, audit log, model card |
| Database | PostgreSQL, `serving/migrations/` | Five tables, below |
| Web app | `web/` | Mission Control, History, Model Intelligence |
| Edge | nginx (in the web image), Caddy | Static files and `/api` proxy; HTTPS |

## The shared contracts

1. **Classes** (`contracts/classes.json`): five ids and names, read by Python and TypeScript alike.
2. **Coordinates:** every box leaving inference is XYXY in original full-frame pixels; nothing outside `gannet/` sees tile or model-input coordinates.
3. **Detection schema:** frame id, class id and name, score, box, model version.
4. **Inference contract:** `detect(image, frame_id) -> list[Detection]`, all detections at score ≥ 0.05, sorted by score.
5. **Model manifest:** input size and preprocessing, output names, class map, `tiling`, `operating_threshold`, and checksums of the model file and of the checkpoint it was exported from. The server refuses a model whose checksum doesn't match.

## From checkpoint to server

```
checkpoint (.pth) --export_onnx.py--> models/<version>/model.onnx + manifest.json
                  --check_parity.py--> parity.json (ONNX vs PyTorch, same inputs)
                  --deploy.sh--------> scp to the server, sha256 verified, stack rebuilt, smoke test
                  worker start ------> model_versions row (manifest stored as JSON)
```

`gannet.tiling.load_detector` builds the detector the manifest describes: a plain `Detector` for whole-frame models, or a `TiledDetector` around it when `tiling` is set. Changing models is a manifest change; no serving code knows which model it runs.

## A frame's journey

1. **Mission created** (`POST /api/missions`): a row in `missions` (status `pending`, mode `replay` or `live`, optional fog level) and one `frames` row per image.
2. **Claimed** by the worker with `SELECT … FOR UPDATE SKIP LOCKED`, so several workers could share the queue; status `running`.
3. **Inference.** For each frame, in order:
   - live: decode the JPEG, apply fog if asked, then `TiledDetector.detect`: cut into tiles with the training rule, resize and pad each exactly as Detectron2 does, run ONNX Runtime, shift boxes to frame pixels, merge across tiles;
   - replay: read the cached detections for this sequence and model checksum (computed once by the live path), released at one frame per second with the measured inference time.
4. **Stored:** every detection ≥ 0.05 in `detections`, the frame's `inference_ms`, and a commit per frame so the app shows progress. On a live tiled run, each tile's progress is also written to the mission so the app can draw the pipeline as it happens.
5. **Shown:** the app polls the mission, draws boxes above the slider's threshold, and asks the API for a full-resolution crop of each alert.
6. **Reviewed:** confirm, dismiss or reset updates `detections.review_status` and inserts a `review_events` row in one transaction, under a row lock. The model's class, score and box are never changed.
7. **Audited:** `GET /api/missions/{id}/events` returns the decisions, newest first.

If the worker restarts mid-mission, that mission is marked `failed` on startup rather than half-resumed.

## Database

| Table | Holds |
|---|---|
| `model_versions` | Each model ever served: version, sha256, full manifest |
| `missions` | Status, sequence, model version, mode and settings (fog, cache use, live progress), counts, timestamps, error |
| `frames` | Source image, size, inference time, processed time |
| `detections` | The model's prediction as made (class, score, box) and the operator's `review_status` |
| `review_events` | Each decision: action, previous and new status, time |

## API

| Route | Purpose |
|---|---|
| `GET /api/health`, `GET /api/model`, `GET /api/model/card` | Liveness; the served model; its evaluation summary |
| `GET /api/sequences` | Demo flights available |
| `POST /api/missions`, `GET /api/missions`, `GET /api/missions/{id}` | Start, list (with alert and review counts), and poll missions |
| `GET /api/missions/{id}/frames` | Frames with their detections |
| `GET /api/frames/{id}/image[?fog=N]` | The frame, optionally with simulated fog |
| `GET /api/detections/{id}/crop` | A 256 px crop around one detection |
| `POST /api/detections/{id}/review`, `GET /api/missions/{id}/events` | Decisions and the audit log |

## Why it's built this way

The reasons are logged with each decision in [decisions.md](decisions.md). The main ones:

- **ONNX on CPU instead of PyTorch on a GPU server:** a 560 MB serving image, no GPU bill, and the same graph that passed parity. The cost is about 19 s per 4K frame, answered with precomputed replays and an honest live check.
- **Tiling at full resolution:** resizing a 4K frame to 800 px shrinks a 30 px swimmer to about 10 px. Tiles keep it at 30 px; the merge removes duplicates from overlaps.
- **Contracts and one shared library:** evaluation runs the same tiling and merge code the server runs, and the ONNX evaluation path its preprocessing too; parity checks tie PyTorch and ONNX together, so the reported numbers describe the served model.
- **Status plus audit row in one transaction:** the log can never disagree with the data, which a test proves by breaking the audit write.
