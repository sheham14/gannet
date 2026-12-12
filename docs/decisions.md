# Gannet decision log

One entry per design decision or caught mistake.

| Date | Decision or catch | Why | Evidence |
| --- | --- | --- | --- |
| 2026-12-12 | Convert `metadata.jsonl` to COCO JSON in Step 4, keeping drone, altitude, pitch and frame metadata on each image entry | The Hugging Face copy has no COCO JSON; Detectron2's loaders and COCO evaluator expect it; the metadata drives slices and the sequence-aware split | `data.yaml`, shard `metadata.jsonl`, handbook Appendix D |
| 2026-12-12 | Model, API and UI use class IDs 0–4; COCO JSON uses category IDs 1–5; one mapping file | Some tools treat category 0 as background; one file prevents off-by-one errors between training and serving | `contracts/classes.json`, contracts §1 |
| 2026-12-12 | API boxes are XYXY in full-frame pixels; tile and resize coordinates are mapped back inside inference | Keeps tiling and preprocessing invisible to the backend and UI, so swapping in the tiled model changes nothing downstream | contracts §2 |
| 2026-12-12 | Inference returns every detection at score ≥ 0.05; the operating threshold is applied by the API and UI | AP needs low-score detections to trace the precision-recall curve; evaluation and serving share one code path; the threshold can change without re-exporting | contracts §4 |
| 2026-12-12 | GitHub repo private until Step 20; handbook removed from the repo and its history before going public | It holds private planning notes | kept locally, outside git |
| 2026-12-12 | Training environment uses PyTorch 2.5.1 + torchvision 0.20.1 built for CUDA 12.4, not the newest 2.14.1 (CUDA 12.6) | Exact match with the installed nvcc 12.4 for compiling detectron2; the legacy TorchScript ONNX exporter (`TracingAdapter`, `dynamo=False`) that Step 6 relies on is the mature default there, while newer releases deprecate it in favour of the dynamo exporter | `pyproject.toml`, `uv.lock`, `docs/environment.md` |
| 2026-12-12 | Build detectron2 with gcc-13 as the host compiler | nvcc 12.4 accepts gcc up to 13; Ubuntu 26.04's default is gcc 15, and gcc-13 was already installed, so no sudo needed | `scripts/setup_env.sh` |
| 2026-12-12 | Compile detectron2's CUDA ops for sm_89 only (`TORCH_CUDA_ARCH_LIST=8.9`) | The RTX 4060 is the only training GPU; one architecture builds several times faster. A Colab fallback would need a rebuild for its GPU | `scripts/setup_env.sh` |
