# Fog experiment: run 2 on the locked split

Model `frcnn-r50-tiled-20261213` (run 2, iteration 9,000, tiled) on all 1,222 locked frames with synthetic fog at three strengths, scored the same way as the clear-weather result. Report: `scripts/fog_report.py`, numbers in `experiments/run-002-tiled/fog_locked.json` (from `eval_locked.json` and `eval_locked_fog{1,2,3}.json`, made with `scripts/evaluate.py --fog N`).

## How the fog is made

A simplified atmospheric scattering model with no depth information (`gannet/fog.py`):

    I = J * t + A * (1 - t)

J is the clean frame, A the fog colour (grey, 215 in every channel) and t the transmission, the share of the scene that shows through. t is one constant per level, so the experiment is deterministic: no random seed is involved, and every run gives the same pixels. The boxes don't move, so the ground truth still applies.

| Level | t |
|---|---|
| F0 clear | 1.0 |
| F1 light | 0.8 |
| F2 moderate | 0.6 |
| F3 heavy | 0.4 |

## Drops per level

Locked split, threshold 0.40, a hit is IoU >= 0.5. Changes are against F0, in points.

| Level | AP50 (all classes) | Swimmer AP50 | Boat AP50 | Swimmer recall | False swimmer alerts / 100 frames |
|---|---|---|---|---|---|
| F0 clear | 74.4 | 74.8 | 91.9 | 80.1% | 174.2 |
| F1 light | 74.5 (+0.1) | 73.8 (−1.0) | 91.5 (−0.4) | 79.2% (−0.8) | 175.2 |
| F2 moderate | 72.0 (−2.3) | 68.8 (−6.1) | 91.2 (−0.7) | 72.4% (−7.6) | 165.7 |
| F3 heavy | 60.8 (−13.6) | 54.7 (−20.1) | 88.9 (−3.0) | 53.2% (−26.8) | 130.0 |

- **Light fog costs almost nothing.** Moderate fog costs about 8 points of swimmer recall; heavy fog loses a third of the swimmers found in clear weather.
- **Swimmers degrade far faster than boats** (swimmer AP50 −20.1 vs boat −3.0 at F3). Fog multiplies every contrast in the frame by t: at F3 an edge keeps 40% of its contrast. A swimmer is a few dozen pixels of dark head or wetsuit on dark water with little contrast to begin with; a boat is large, white and has a wake.
- **False alerts fall** (174 → 130 per 100 frames at F3): fog lowers the model's confidence in everything, fake swimmers included. Fewer alerts in fog is not a sign of better precision.

## Examples

Two frames from different videos, picked as the frames where heavy fog loses the most swimmers that clear weather boxes. Boxes are the model at 0.40 (red swimmer, blue boat). "Boxed" counts a swimmer when a box is on it (IoU >= 0.3), so the examples show fog hiding swimmers rather than boxes drifting.

**Frame 10381** (`NorthSea_Sat_DJI_0126`), 7 swimmers in the crop:

| Clear: 7 boxed | Light: 7 boxed | Moderate: 3 boxed | Heavy: 1 boxed |
|---|---|---|---|
| ![F0](img/fog/10381_F0.jpg) | ![F1](img/fog/10381_F1.jpg) | ![F2](img/fog/10381_F2.jpg) | ![F3](img/fog/10381_F3.jpg) |

**Frame 16130** (`DJI_0006_d3`), 7 swimmers in the crop; the boat stays boxed at every level:

| Clear: 7 boxed | Light: 6 boxed | Moderate: 5 boxed | Heavy: 1 boxed |
|---|---|---|---|
| ![F0](img/fog/16130_F0.jpg) | ![F1](img/fog/16130_F1.jpg) | ![F2](img/fog/16130_F2.jpg) | ![F3](img/fog/16130_F3.jpg) |

In the heavy-fog crops the swimmers are still visible to a person looking closely; the model has stopped responding to them.

## What it proves and what it doesn't

It ranks how sensitive the model is to reduced visibility, and shows that the class that matters most degrades first. It does not predict performance in real fog: real fog varies with distance, isn't uniformly grey, and comes with different light. That would need labelled footage from real fog. Under heavy fog some objects may also become genuinely invisible while the label still says they're there.

In the app, "Simulate fog" on Mission Control's live check applies the same function to a frame on the server before the model runs. It's called Simulate fog, not "fog mode", because the model has no special fog ability.

## Next

Fog augmentation in training (random t between 0.4 and 1.0 on training tiles) is the standard response, and the obvious follow-up: retrain, then rerun this table on dev before touching locked.
