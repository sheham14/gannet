# Model card: frcnn-r50-tiled-20261213

The model served at https://gannet-sheham.northcentralus.cloudapp.azure.com. Numbers come from `experiments/` and are collected in [results.md](results.md); the served copy of this summary is `serving/model_cards/frcnn-r50-tiled-20261213.json`.

## What it is

- **Task:** detect five classes in aerial maritime images: swimmer, boat, jet ski, life-saving appliance, buoy (`contracts/classes.json`).
- **Architecture:** Faster R-CNN, ResNet-50 FPN backbone (Detectron2), fine-tuned from COCO weights.
- **Input:** 1024 × 1024 tiles cut from the full-resolution frame with 20% overlap; boxes are mapped back to the frame and merged across tiles (`gannet/tiling.py`).
- **Training:** run `run-002-tiled`, checkpoint at iteration 9,000 of 15,000 (chosen by dev AP50), batch 4, mixed precision, anchors 16 to 256 px. Config `experiments/run-002-tiled/config.yaml`.
- **Format:** ONNX (opset 17) with normalisation and NMS in the graph, sha256 `1cf2e8b2daa5…`, exported from checkpoint sha256 `2944ce5f6c00…`. Matches PyTorch on 195 of 195 detections (max box difference 0.0001 px).
- **Operating threshold:** 0.40, the maximum of swimmer F2 on dev (recall weighted twice precision).

## Intended use

A search aid for a human operator reviewing drone footage of open water: it proposes where people and objects may be, and the operator confirms or dismisses each alert. It is not meant to decide anything on its own, to replace human lookouts, or to be trusted where it hasn't been evaluated (night, thermal, real fog, other drones or altitudes outside the data).

## Data

SeaDronesSee Object Detection v2 (10,477 labelled RGB images from several drones over open water; altitude 5 to 259 m where recorded, most frames between 9 and 96 m). Split by whole video so that no evaluated flight appears in training: train 7,067 images, dev 948 (all model choices), locked 1,222 (scored once). Swimmers are two thirds of all boxes; life-saving appliances are rare (800 training boxes, under 100 in dev and in locked). Details: [data_profile.md](data_profile.md).

## Performance (locked: flights never seen in training or selection)

| Measure | Value |
|---|---|
| AP50, swimmer + boat | 83.4 (COCO weights without fine-tuning: 48.5) |
| AP50, all five classes | 74.4 |
| Swimmer recall at 0.40 | 80.1% (no fine-tuning: 18.8%) |
| False swimmer alerts per frame at 0.40 | 1.74 |
| Recall by class at 0.40 (dev) | swimmer 78%, boat 97%, jet ski 96%, buoy 85%, life-saving appliance 0% |
| Swimmer recall in heavy synthetic fog | 53.2% |
| Latency on the server | 18.7 s per 3840 × 2160 frame, 4 vCPU, no GPU |

A hit is a box overlapping its label at IoU ≥ 0.5. Locked holds 5 videos and 4 blocks of stills, so frames are correlated and the effective sample is much smaller than 1,222.

## Known limitations

- **Life-saving appliances are not detected.**
- **Box edges:** for small swimmers many errors are boxes on the right person whose edges differ from the label; at IoU ≥ 0.3 recall is 91.3% (post hoc, [error_analysis.md](error_analysis.md)).
- **Duplicates:** nested boxes on one swimmer from the same tile can raise two alerts.
- **Altitude and angle:** recall falls to 52% on the one held-out video flown at 50 m or higher with an oblique camera.
- **Visibility:** heavy synthetic fog costs a third of swimmers found; real fog, glare at low sun, night and rough seas were not tested separately.
- **Labels:** the dataset has frames whose labels are shifted off their objects; scores include them.

## Ethical considerations

The images show people in the water, recorded and published by the dataset's authors for research; the model outputs boxes and classes and does not identify anyone. The main risk is over-trust: a missed swimmer is far more costly than a false alert, which is why the threshold favours recall, every alert goes to a person, and the app shows measured recall and false alerts next to the threshold instead of a single confidence number.
