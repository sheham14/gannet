# Error analysis: run 2 on the locked split

Model `frcnn-r50-tiled-20261213` (run 2, iteration 9,000, tiled inference) at the operating threshold 0.40, swimmers only. Generated with `scripts/error_analysis.py --run run-002-tiled --split locked --threshold 0.40` from the saved locked detections (no new inference). All numbers are in `experiments/run-002-tiled/errors_locked.json`.

At the standard rule (a hit is IoU >= 0.5 with an unmatched label), the model finds 5,383 of 6,724 swimmers (80.1%) and makes 2,129 false swimmer alerts (174.2 per 100 frames).

## Error table

A fixed-seed sample of 25 missed swimmers and 25 false swimmer alerts, sorted by hand from context crops (`outputs/errors/run-002-tiled_locked/sheet_*.jpg`; the numbers in the crops match `sample.json`). Indicative only: with 25 items, 18 of 25 has a 95% interval of roughly 52–86%.

| Category | Misses (of 25) | False alerts (of 25) | What it looks like | Crops (miss / false alert) |
|---|---|---|---|---|
| Right swimmer, box disagrees with the label | 18 | 15 | Model boxes the person; the label is larger (splash, body under water), smaller, or a few pixels off. IoU lands between 0.1 and 0.5, so one detection counts as a miss *and* a false alert | #1, #2, #3, #4, #5, #6, #7, #8, #9, #11, #13, #14, #16, #17, #20, #22, #24, #25 / #1, #2, #3, #5, #6, #8, #9, #11, #12, #13, #15, #16, #20, #22, #25 |
| Whole frame of labels shifted (dataset error) | 3 | 2 | Every label in the frame sits about 50 px from its person; the model is on the people | #10, #18, #23 / #7, #18 |
| Two swimmers in one box, or crowded group | 3 | 5 | Close pairs (often one holding a ring) get one box covering both | #12, #19, #21 / #4, #14, #17, #21, #23 |
| Duplicate box on a swimmer already found | 0 | 1 | | – / #24 |
| Another class called swimmer | 0 | 2 | A red buoy; a distant sailboat | – / #10, #19 |
| Glare, waves or wake (pure background) | 0 | 0 | | – / – |
| Swimmer genuinely not detected | 1 | 0 | Faint swimmer, legs only, scored under 0.40 | #15 / – |

Automatic tags over **all** errors agree: 1,020 of 1,341 misses and 1,055 of 2,129 false alerts have a swimmer box or label nearby at IoU 0.1 to 0.5; 552 misses have a box at IoU >= 0.5 that scored under 0.40; only 215 misses have no box near them at all, and 265 false alerts have nothing near them.

## What the categories add up to

Everything in this section is **post hoc**: computed after locked was scored, from the same saved detections, and not used for any choice. The reported results stay at IoU 0.5. Numbers: `experiments/compare_locked.json` (`scripts/error_analysis.py --compare stock:0.5,run-001-resized:0.4,run-002-tiled:0.4`).

**Much of the IoU-0.5 error is box-edge disagreement, not missed people.** A box that lands on the right swimmer at IoU below 0.5 is counted twice, as a miss and as a false alert. Going from IoU 0.5 to 0.3 removes 756 misses and 758 false alerts for run 2, so about 750 detections, roughly 1,500 error events, are of this kind. The same detections under looser hit rules, each model at its own threshold, swimmers only:

| Hit rule | Stock (0.50) recall | false / 100 | Run 1 (0.40) recall | false / 100 | Run 2 (0.40) recall | false / 100 |
|---|---|---|---|---|---|---|
| IoU >= 0.5 (reported) | 18.8% | 141.5 | 73.4% | 151.2 | 80.1% | 174.2 |
| IoU >= 0.4 | 22.1% | 123.2 | 83.2% | 97.5 | 87.5% | 133.5 |
| IoU >= 0.3 | 24.3% | 111.0 | 88.3% | 69.6 | 91.3% | 112.2 |
| IoU >= 0.2 | 25.3% | 105.7 | 91.0% | 54.7 | 93.6% | 99.5 |
| IoU >= 0.1 | 25.7% | 103.6 | 92.4% | 47.0 | 94.9% | 92.8 |

For an operator, a box on the person is enough, so the looser rows are closer to the experience; the 0.5 row is the standard. The threshold (0.40) was tuned for IoU 0.5 and isn't re-tuned here. Even at IoU 0.3, run 2 shows the operator about **1.1 false swimmer alerts per frame**: that is the real review workload.

**At an equal false-alert budget, run 2 finds the most swimmers.** Comparing models at their own thresholds isn't like-for-like, so here each model's threshold is set (on locked, descriptively) to stay within a budget of false swimmer alerts per 100 frames, at IoU 0.5:

| False-alert budget / 100 frames | Stock | Run 1 | Run 2 |
|---|---|---|---|
| 50 | 6.9% | 43.4% | 53.3% |
| 100 | 13.9% | 66.1% | 73.2% |
| 150 | 19.5% | 73.4% | 79.3% |

**Run 2's extra false alerts are duplicates and missing context, not background.** Even at IoU 0.1 run 2 has twice run 1's false alerts (92.8 vs 47.0 per 100 frames). By automatic tag at IoU 0.5: duplicates on a swimmer already found 589 vs 269; swimmer boxes mostly inside another object's box (people on boats, boat parts) 192 vs 46; pure background 265 vs 236. Only 73 of run 2's duplicates touch a tile seam, so seam fragments aren't the main source; a tile also can't see the boat around a person at its edge.

**The dataset has shifted labels.** 19 locked frames (146 swimmer labels, three videos) have every label offset by the same vector, 26 to 76 px long. The boxes are the same in the raw `metadata.jsonl`, so this isn't our COCO conversion. They stay in the locked score; with them removed for all three models (IoU 0.5): stock 19.2% / 137.5, run 1 75.1% / 141.2, run 2 81.8% / 163.3, a gain of under 2 points of recall each. Frame ids are in `experiments/run-002-tiled/errors_locked.json`.

![Every label in this frame (green) sits about 55 px below its swimmer; the model's boxes (red) are on the people](img/errors/shifted-labels.jpg)

**The model rarely fires on empty water.** None of the 25 sampled false alerts were glare, foam or wake; 2 were other objects (buoy, sailboat). Across all errors, 265 of 2,129 false alerts have no label of any kind near them.

| | | |
|---|---|---|
| ![Box extent](img/errors/box-extent.jpg) | ![Two in one box](img/errors/two-in-one.jpg) | ![Buoy](img/errors/buoy.jpg) |
| Label (green) wider than the model's box | Two swimmers, one box | Red buoy called swimmer |
| ![Sailboat](img/errors/sailboat.jpg) | ![True miss](img/errors/true-miss.jpg) | |
| Distant sailboat called swimmer | The one genuine miss in the sample | |

Yellow marks the error; green is ground truth (all classes); red is the model at score >= 0.40.

## Slices

Swimmer recall by box size (square root of box area, original pixels):

| Size | Swimmers | Recall |
|---|---|---|
| < 16 px | 110 | 71.8% |
| 16–32 px | 2,656 | 82.7% |
| 32–96 px | 3,730 | 78.3% |
| > 96 px | 228 | 81.6% |

Size isn't what drives misses on locked: once tiled, recall is flat from 16 px up.

Swimmer recall by altitude (from flight metadata; 234 still images have none):

| Altitude | Swimmers | Recall (IoU 0.5) | Recall (IoU 0.3) |
|---|---|---|---|
| < 20 m | 1,792 | 75.1% | 87.1% |
| 20–35 m | 1,998 | 85.9% | 93.9% |
| 35–50 m | 1,922 | 82.9% | 93.5% |
| >= 50 m | 392 | 52.0% | 82.1% |
| unknown | 620 | 84.7% | 94.5% |

The >= 50 m band is a single video (`DJI_0006_d3.mov`, M210, camera pitched about 33°): one data point, not a trend, and altitude can't be separated from the oblique angle. Most of its drop is box placement (52% → 82% at IoU 0.3). Low flights (< 20 m) are also weaker; their swimmers are larger (median 53 px vs 31 px at 20–50 m), and the crops suggest more splash and visible body for label and model to disagree on.

## Three next investigations

1. **The cross-tile merge.** Run 2 makes twice run 1's duplicates (589 vs 269) and two-swimmers-in-one boxes appear in the sample; the merge grows the kept box to the union of the pair, which can fuse neighbours and inflate boxes. On dev only: re-run tiled inference with the current merge, plain NMS, and no merge, and compare duplicates, recall and the predicted-to-label size ratio. Lead found later (2026-12-14, live pipeline view on frame 12): a swimmer got three nested boxes from the same tile (68×45, 32×28 and 22×20 px, scores 0.77, 0.81, 0.37). The model's NMS keeps them because nested boxes have low IoU (about 0.29), and the cross-tile merge leaves same-tile boxes alone by design, so one swimmer raised two alerts at 0.40. Within-tile nested boxes may be a larger source of duplicates than the merge; any fix (e.g. suppressing a box mostly inside a stronger one of the same class) must be checked on dev against real nested people, such as an adult holding a child.
2. **Shifted labels in training data.** If 19 of 1,222 locked frames are shifted, train likely has a similar share, teaching the model the wrong offset. Run the shifted-frame check (`shifted_frames()` in `scripts/error_analysis.py`) over train with run 2's predictions, count them, and if there are many, retrain without them and compare on dev.
3. **Context for people on boats.** Swimmer boxes inside other objects rose fourfold with tiling (192 vs 46). Check on dev whether they cluster near tile edges (the boat is cut off) and whether a full-frame pass at low resolution, used to veto swimmer boxes inside a boat, removes them without losing real swimmers beside boats.

Later, for the write-up: confidence intervals by flight (locked has only 5 sources, so they'll be wide), per-class results beyond swimmer, a histogram of IoU for matched pairs, and recall over consecutive frames (is each swimmer caught in at least one of k frames).
