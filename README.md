# Gannet

**Finds people in the water in drone footage, for a human operator to confirm.**

Live demo (works on a phone): **https://gannet-sheham.northcentralus.cloudapp.azure.com**

![Mission Control alert queue, the live tiling pipeline, and Model Intelligence](docs/img/screens/phone-views.jpg)

A search-and-rescue drone films 4K video over open water. A swimmer is often 20 to 40 pixels wide in that frame: easy to miss for a tired operator watching a screen, and invisible to an off-the-shelf detector. Gannet fine-tunes an object detector on maritime aerial footage, runs it on full-resolution tiles so small people keep their pixels, and puts every detection in front of an operator, swimmers first, with a zoomed crop to confirm or dismiss. Every decision goes into an audit log; the model's prediction is never changed.

## Results

On **flights the model never saw** (the locked split: 1,222 frames from 5 held-out videos and 4 blocks of stills), scored once, swimmer and boat:

| Model | AP50 | Swimmers found | False swimmer alerts per frame |
|---|---|---|---|
| Faster R-CNN, COCO weights, no fine-tuning | 48.5 | 18.8% | 1.42 |
| Fine-tuned on whole frames resized to 800 px | 79.0 | 73.4% | 1.51 |
| **Fine-tuned on 1024 px tiles (served)** | **83.4** | **80.1%** | 1.74 |

Each model at its own threshold (stock 0.50; fine-tuned 0.40, chosen on dev before locked was scored). A hit is a box overlapping the label by IoU ≥ 0.5. At an equal false-alert budget the tiled model finds the most swimmers (73.2% vs 66.1% vs 13.9% at one false alert per frame).

- **Serving:** 18.7 s per 4K frame (p50; p95 18.8 s) on a 4-core CPU with no GPU, 15 tiles of about 1.25 s each. The exported ONNX graph matches PyTorch on 195 of 195 detections.
- **Fog:** under heavy synthetic fog the model finds 53% of swimmers instead of 80%; boats barely change. [docs/fog_experiment.md](docs/fog_experiment.md)
- **Where it fails:** most "errors" at IoU 0.5 are boxes on the right swimmer whose edges disagree with the label; with the box only required to be on the swimmer (IoU ≥ 0.3), recall is 91%. That analysis is post hoc and the headline stays at IoU 0.5. [docs/error_analysis.md](docs/error_analysis.md)

All numbers trace to files in `experiments/` and are collected in [docs/results.md](docs/results.md) and [docs/results.json](docs/results.json).

## What the app does

- **Mission Control.** Replays a drone flight; alerts appear frame by frame, sorted by priority (swimmer high, life-saving appliance elevated, boats, jet skis and buoys informational). Each alert has a full-resolution crop and confirm, dismiss and undo. The threshold slider shows the precision and recall measured on held-out flights at each position.
- **Live check.** Replays are precomputed because CPU inference takes about 19 s per frame. "Run live" sends the current frame through the model on the server and draws the real pipeline as it happens: the tile grid, each tile's boxes as it finishes, duplicates from overlapping tiles fusing into one box, then the alert threshold. It ends by checking the live result against the replay. "Simulate fog" runs the same check on a fogged frame.
- **History.** Every mission with its timestamped audit log.
- **Model Intelligence.** The results above, the threshold sweep, per-class recall, the IoU analysis, error categories with examples, recall by box size and altitude, the fog experiment, and the served model's provenance.

## How it works

```mermaid
flowchart LR
  subgraph Training["Training (laptop, RTX 4060)"]
    D[SeaDronesSee frames] --> S[Whole-flight splits]
    S --> T[1024 px tiles]
    T --> F[Fine-tune Faster R-CNN<br/>Detectron2]
    F --> E[Export ONNX<br/>+ parity check]
  end
  subgraph Server["Azure VM, Docker Compose"]
    E -->|model + manifest<br/>sha256 checked| W[Worker<br/>ONNX Runtime, CPU<br/>tile, detect, merge]
    W --> P[(PostgreSQL<br/>missions, detections,<br/>review events)]
    A[FastAPI] --> P
    N[nginx + React] --> A
    C[Caddy HTTPS] --> N
  end
  U[Operator's phone] --> C
```

- **Training:** Detectron2 Faster R-CNN R50-FPN from COCO weights, 15,000 iterations at batch 4 with mixed precision on a laptop GPU (about 2 hours per run). Run 2 trains on 1024 px tiles cut at full resolution with 20% overlap. The checkpoint (iteration 9,000) and the threshold were chosen on dev.
- **Export:** ONNX with normalisation and NMS inside the graph; the server needs no PyTorch. Each model ships with a manifest (input size, classes, tiling, threshold, checksums of the file and the checkpoint it came from).
- **Inference:** a frame is cut into the same tiles as training, each tile is resized and padded exactly as Detectron2 does, and boxes are shifted back and merged across tiles (IoU for objects in an overlap, intersection over the smaller box for objects cut by a tile edge).
- **Serving:** one worker claims missions from PostgreSQL (`FOR UPDATE SKIP LOCKED`), stores every detection above 0.05, and commits frame by frame. Reviews change the status and write the audit row in one transaction.

Details: [docs/architecture.md](docs/architecture.md), [docs/contracts.md](docs/contracts.md) (the interfaces every component follows), [docs/hosting.md](docs/hosting.md) (memory and latency on the server).

## Data and evaluation

[SeaDronesSee](https://seadronessee.cs.uni-tuebingen.de/dataset) Object Detection v2 (Hugging Face copy, 10,477 labelled images, classes swimmer, boat, jet ski, life-saving appliance, buoy). The official test set is withheld by the organisers.

- **The official train/val split leaks:** its val frames come from the same videos as training frames, half a second apart. Gannet holds out whole videos instead: train 7,067 images, dev 948 (model choices), locked 1,222 (scored once per model). The leak is real: the served model scores AP50 88.2 on the official val frames and 74.4 on locked.
- **Correlated frames:** held-out sets contain whole videos, so their frames are not independent; locked has 5 videos and 4 blocks of stills, and confidence intervals by flight would be wide.
- **Dataset label errors:** 19 locked frames have every label shifted 26 to 76 px off its person (present in the raw files). They stay in the score; removing them changes recall by under 2 points for every model.

[docs/data_profile.md](docs/data_profile.md) has the split details and class counts; [docs/decisions.md](docs/decisions.md) logs each design decision and why.

## Limitations

- **Life-saving appliances are never detected** (0% recall on dev): a rare class, under 100 boxes in dev and in locked.
- **CPU only:** about 19 s per 4K frame, so no live video; demo missions replay detections computed once by the same code.
- **Duplicates:** over a quarter of false swimmer alerts are second boxes on a swimmer already found, often nested boxes from one tile that the model's NMS keeps (a lead in the error analysis).
- **Synthetic fog only:** the fog experiment ranks sensitivity to poor visibility; it doesn't predict performance in real fog.
- **No authentication:** anyone with the link can start missions and review alerts, and reviews record no operator name.
- **A search aid, not a lookout:** it is meant to direct a human's attention, never to replace human watch-keeping.

## Running it

**Serving stack** (Docker): model files are not in the repo (158 MB each). Export the stock COCO model, or a trained one, into `models/<version>/`, then:

```bash
cp .env.example .env                      # set POSTGRES_PASSWORD; GANNET_MODEL picks models/<version>
docker compose up -d --build              # http://localhost:8080
bash scripts/smoke_test.sh                # replay, cached replay and a live frame end to end
```

**Training environment** (Linux, CUDA 12.4, Python 3.11, [uv](https://docs.astral.sh/uv/)): `bash scripts/setup_env.sh` builds PyTorch and Detectron2 and runs the environment checks ([docs/environment.md](docs/environment.md)). The pipeline, in order:

```bash
uv run python scripts/build_coco.py         # dataset metadata -> COCO files
uv run python scripts/make_splits.py        # whole-flight train / dev / locked
uv run python scripts/build_tiles.py        # 1024 px training tiles
uv run python scripts/train.py configs/run2.yaml --run run-002-tiled
uv run python scripts/evaluate.py --backend torch --run-dir experiments/run-002-tiled --split dev --tiled \
    --checkpoint model_0008999.pth
uv run python scripts/export_onnx.py --config experiments/run-002-tiled/config.yaml \
    --weights experiments/run-002-tiled/checkpoints/model_0008999.pth --version <name> --tiled --threshold 0.40 \
    --height 1024 --width 1024
uv run python scripts/check_parity.py --version <name> \
    --weights experiments/run-002-tiled/checkpoints/model_0008999.pth --tile 1024   # ONNX vs PyTorch
```

**Tests:** `uv run pytest` (tiling, fog, inference contract; API tests run against PostgreSQL when `TEST_DATABASE_URL` is set). CI runs them on every push, with the React build and both Docker images.

## Repository

| Path | What's there |
|---|---|
| `gannet/` | Shared library: classes, preprocessing, ONNX inference, tiling and merge, fog |
| `scripts/` | Data preparation, training, evaluation, sweeps, export, parity, reports, deploy |
| `configs/` | Training configs for the overfit test and runs 1 and 2 |
| `serving/` | FastAPI app, worker, database migrations, model card data |
| `web/` | React app (Vite, TypeScript, no UI or chart library) |
| `contracts/`, `docs/contracts.md` | Class mapping and the interfaces between components |
| `experiments/` | Run manifests, metrics and every evaluation result as JSON |
| `docs/` | Results, error analysis, fog experiment, model card, architecture, hosting, decisions |
| `tests/` | Tiling, fog, inference contract and API tests |
