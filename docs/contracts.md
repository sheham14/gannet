# Gannet contracts

These are the joins between components. Every module follows them. To change one, agree it with Sheham first, bump the version where there is one, and log the change in `docs/decisions.md`.

Items marked **Verify** are assumptions that a named step will confirm.

## 1. Class mapping

`contracts/classes.json` is the only definition of the classes. Python and the frontend both read that file; never hard-code class names or IDs anywhere else.

| id | coco_category_id | name |
| --- | --- | --- |
| 0 | 1 | swimmer |
| 1 | 2 | boat |
| 2 | 3 | jetski |
| 3 | 4 | life_saving_appliances |
| 4 | 5 | buoy |

- `id` (0–4) is used by the model output, the API, the database and the UI. It matches the order in the dataset's `data.yaml`.
- `coco_category_id` (1–5) is used only inside the COCO JSON files built in Step 4. Detectron2 maps it to the contiguous `id` when it registers the dataset.
- `name` is written exactly as shown (lowercase snake_case) wherever a class name appears.
- The dataset copy has no `ignored` category. **Verify** in Step 4 whether those boxes were dropped or relabelled.

## 2. Coordinate convention

| Where | Format |
| --- | --- |
| API, database, UI, inference output | `XYXY`: `[x1, y1, x2, y2]`, absolute pixels of the original full frame, origin top-left, x to the right, y down |
| COCO JSON files | `XYWH`: `[x, y, width, height]`, absolute pixels (the COCO standard) |
| Source `metadata.jsonl` | `XYWH`, absolute pixels |

Rules:

- Boxes are floats, clipped to the frame: `0 <= x1 < x2 <= width`, `0 <= y1 < y2 <= height`.
- "Original full frame" means the image as uploaded, before any resize, padding or tiling. Inference maps resized, padded and tiled predictions back to full-frame coordinates *before* returning them. No other component ever sees tile or model-input coordinates.
- A conversion between XYWH and XYXY happens in exactly one helper function per language, with a unit test.

## 3. Detection schema

One detection, as the inference function returns it and as the API and database store it:

```json
{
  "frame_id": "string",
  "class_id": 0,
  "class_name": "swimmer",
  "score": 0.87,
  "box_xyxy": [1204.5, 388.0, 1231.0, 420.5],
  "model_version": "frcnn-r50-resized-20261212"
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `frame_id` | string | ID of the source image. For dataset images it is the file name without the extension; for uploads, the ID the API assigns |
| `class_id` | int, 0–4 | From `contracts/classes.json` |
| `class_name` | string | Must match `class_id` in `contracts/classes.json` |
| `score` | float, 0–1 | Model confidence |
| `box_xyxy` | 4 floats | Section 2 |
| `model_version` | string | Equals `model_version` in the manifest of the model that produced it |

Database-only fields (detection ID, mission ID, review status) belong to the backend and are added there, not in this schema.

## 4. Inference contract

```python
def detect(image: Path | bytes, frame_id: str) -> list[Detection]: ...
```

- **Input:** a JPEG or PNG file path or its bytes. It is decoded to a BGR `uint8` array of shape `(H, W, 3)`; an image with an alpha channel has the alpha dropped.
- **Output:** a list of detections in the Section 3 schema, sorted by `score` descending, containing every detection with `score >= 0.05` (`MIN_SCORE`).
- **Empty case:** an image with no detections returns `[]`. That is a normal result, not an error.
- **Bad input:** an image that cannot be decoded raises `InvalidImageError`, which the API returns as HTTP 422.
- **Thresholds:** inference never applies the operating threshold. The API and UI filter by the threshold in the manifest (or the user's slider). Evaluation calls the same `detect` and uses everything at or above `MIN_SCORE`.
- **Determinism:** the same image and the same model give the same detections.
- Preprocessing (how frames are resized or padded to the fixed model input) is defined by the manifest's `input` block. **Verify** the details at Step 6.

## 5. Model manifest

Every exported model ships with a `manifest.json` next to its file. The server refuses to load a model whose checksum doesn't match.

```json
{
  "model_version": "frcnn-r50-resized-20261212",
  "file": "model.onnx",
  "format": "onnx",
  "sha256": "hex string of the model file",
  "input": {
    "height": 0,
    "width": 0,
    "color_order": "BGR",
    "dtype": "float32",
    "value_range": [0, 255],
    "layout": "CHW",
    "resize": "described at Step 6",
    "normalization_in_graph": null
  },
  "classes_version": 1,
  "min_score": 0.05,
  "operating_threshold": null,
  "training": {
    "run_id": "string",
    "config": "path to the config in the repo",
    "git_commit": "string",
    "dataset": "SeaDronesSee ODv2 (Hugging Face dronefreak/SeaDronesSee)",
    "split_files": ["paths to the split files used"]
  },
  "created_at": "ISO 8601 timestamp"
}
```

- `model_version` format: `<arch>-<backbone>-<variant>-<YYYYMMDD>`, for example `frcnn-r50-tiled-20261213`. The stock COCO model is `frcnn-r50-cocostock`.
- `input.height` and `input.width` are the fixed ONNX input size, set at Step 6.
- `normalization_in_graph` records whether mean and std normalization is inside the ONNX graph (`true`) or done by the server (`false`). **Verify** at Step 6.
- `operating_threshold` stays `null` until Step 12 chooses it.

## 6. Stock-model mapping (Steps 5 and 10)

The COCO-pretrained model predicts 80 COCO classes. For comparison with Gannet:

| COCO class | Detectron2 contiguous index | Gannet class |
| --- | --- | --- |
| person | 0 | swimmer (0) |
| boat | 8 | boat (1) |

All other COCO classes are discarded. The stock model is scored only on swimmer and boat; it has no AP for jetski, life_saving_appliances or buoy. Indices confirmed at Step 5 against Detectron2's `coco_2017_val` metadata; the mapping lives in `gannet/stock.py`.

Label-definition caveat (seen at Step 5): COCO `person` means any human, but SeaDronesSee `swimmer` means a person in the water. People aboard boats and jetski riders are part of the `boat` and `jetski` boxes, so the stock model's person detections on them count as false swimmer alerts.
