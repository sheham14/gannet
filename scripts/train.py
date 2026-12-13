"""Train a Detectron2 Faster R-CNN on Gannet splits.

    uv run python scripts/train.py configs/overfit.yaml [--run run-000-overfit]
    uv run python scripts/train.py configs/run1.yaml --run run-001-resized --resume   # after a crash
    uv run python scripts/train.py configs/run1.yaml --probe 200 [--opts SOLVER.AMP.ENABLED False]

A config file has three parts: `base` (a model zoo config, whose COCO-pretrained weights are
the starting point), `data` (which split to train on, an optional subset, which split to
evaluate on) and `detectron2` (flat cfg overrides, e.g. SOLVER.BASE_LR: 0.005).

Writes experiments/<run>/:
  config.yaml            the full resolved Detectron2 config
  dataset_manifest.json  exact image ids or split files used
  run_manifest.json      git commit, package versions, GPU, seed
  metrics.json           losses, seconds per iteration, peak VRAM, final evaluation
  checkpoints/           Detectron2's own output: weights, logs, events (gitignored)

With TEST.EVAL_PERIOD > 0 the model is scored on the test split during training and the best
checkpoint by dev AP50 is kept as checkpoints/model_best.pth. A probe run trains a few
iterations to measure speed and memory, writes to outputs/probes/ and skips evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import detectron2  # noqa: E402
from detectron2 import model_zoo  # noqa: E402
from detectron2.config import get_cfg  # noqa: E402
from detectron2.engine import DefaultTrainer, hooks  # noqa: E402
from detectron2.evaluation import COCOEvaluator  # noqa: E402
from detectron2.utils.logger import setup_logger  # noqa: E402

from gannet.datasets import TILE_DIR, dataset_name, pick_subset, register_all, register_subset  # noqa: E402

EXPERIMENTS = ROOT / "experiments"


BEST_METRIC = "bbox/AP50"


class Trainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return COCOEvaluator(dataset_name, output_dir=output_folder or str(Path(cfg.OUTPUT_DIR) / "eval"))

    def build_hooks(self):
        hook_list = super().build_hooks()
        if self.cfg.TEST.EVAL_PERIOD > 0:
            # Insert after the EvalHook (which writes the metric) and before the writers
            hook_list.insert(-1, hooks.BestCheckpointer(self.cfg.TEST.EVAL_PERIOD, self.checkpointer,
                                                        BEST_METRIC, mode="max"))
        return hook_list


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("--run", help="run folder name (default: config name + timestamp)")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run from its last checkpoint")
    p.add_argument("--probe", type=int, metavar="ITERS", help="train ITERS iterations to measure speed only")
    p.add_argument("--opts", nargs="*", default=[], help="extra Detectron2 overrides: KEY VALUE ...")
    args = p.parse_args()
    spec = yaml.safe_load(args.config.read_text())
    now = datetime.now(ZoneInfo("America/St_Johns"))
    run = args.run or f"{args.config.stem}-{now:%Y%m%d-%H%M}"
    if args.probe:
        run = f"probe-{run}-{now:%H%M%S}"
    run_dir = (ROOT / "outputs" / "probes" if args.probe else EXPERIMENTS) / run
    if run_dir.exists() and not args.resume:
        sys.exit(f"train.py: {run_dir} already exists; pick another --run or pass --resume")
    if args.resume and not (run_dir / "checkpoints" / "last_checkpoint").exists():
        sys.exit(f"train.py: nothing to resume in {run_dir}")
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    setup_logger(output=str(run_dir / "checkpoints" / "log.txt"))

    # Datasets
    register_all()
    data = spec["data"]
    dataset_info: dict = {"train_split": data["train"], "test": data["test"]}
    train_name = dataset_name(data["train"])
    if "subset" in data:
        ids = pick_subset(data["train"], data["subset"]["n"], data["subset"]["seed"])
        train_name, subset_path = register_subset(f"{run}_train_subset", data["train"], ids)
        dataset_info["train_subset"] = {"image_ids": ids, **data["subset"]}
    elif data["train"].endswith("_tiles"):
        frames = data["train"].removesuffix("_tiles")
        tile_manifest = TILE_DIR / f"{frames}_manifest.json"
        dataset_info["train_split_file"] = {"path": f"splits/{frames}.txt",
                                            "sha256": sha256(ROOT / "splits" / f"{frames}.txt")}
        dataset_info["tiles"] = {"manifest": str(tile_manifest), "sha256": sha256(tile_manifest),
                                 "rules": json.loads(tile_manifest.read_text())["rules"]}
    else:
        split_file = ROOT / "splits" / f"{data['train']}.txt"
        dataset_info["train_split_file"] = {"path": f"splits/{data['train']}.txt", "sha256": sha256(split_file)}
    test_name = train_name if data["test"] == "train_subset" else dataset_name(data["test"])

    # Config
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(spec["base"]))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(spec["base"])
    cfg.merge_from_list([x for kv in spec["detectron2"].items() for x in kv])
    cfg.merge_from_list(args.opts)
    if args.probe:
        cfg.merge_from_list(["SOLVER.MAX_ITER", args.probe, "TEST.EVAL_PERIOD", 0,
                             "SOLVER.CHECKPOINT_PERIOD", 10**9])
    cfg.DATASETS.TRAIN = (train_name,)
    cfg.DATASETS.TEST = (test_name,)
    cfg.OUTPUT_DIR = str(run_dir / "checkpoints")
    cfg.freeze()
    if not args.resume:
        write_manifests(run_dir, run, now, args, spec, cfg, train_name, test_name, dataset_info)

    # Train, then evaluate
    torch.cuda.reset_peak_memory_stats()
    if args.resume:
        # BestCheckpointer re-points last_checkpoint at model_best.pth, which may be older than the
        # newest periodic checkpoint; always resume from the newest one.
        ckpts = sorted((run_dir / "checkpoints").glob("model_[0-9]*.pth"))
        if ckpts:
            (run_dir / "checkpoints" / "last_checkpoint").write_text(ckpts[-1].name)
    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    trainer.train()
    eval_results = {} if args.probe else Trainer.test(cfg, trainer.model)
    summarize(run_dir, run, cfg, test_name, eval_results)


def write_manifests(run_dir, run, now, args, spec, cfg, train_name, test_name, dataset_info) -> None:
    (run_dir / "config.yaml").write_text(cfg.dump())
    (run_dir / "dataset_manifest.json").write_text(json.dumps({
        "train_dataset": train_name, "test_dataset": test_name, **dataset_info,
        "coco_dir": "~/data/gannet/coco", "split_manifest_sha256": sha256(ROOT / "splits" / "split_manifest.json"),
    }, indent=2) + "\n")
    (run_dir / "run_manifest.json").write_text(json.dumps({
        "run": run, "created_at": now.isoformat(timespec="seconds"),
        "config_source": str(args.config), "base": spec["base"], "init_weights": cfg.MODEL.WEIGHTS,
        "git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty": any(not l[3:].startswith(f"experiments/{run}") for l in git("status", "--porcelain").splitlines()),
        "seed": cfg.SEED, "torch": torch.__version__, "cuda": torch.version.cuda,
        "detectron2": detectron2.__version__, "gpu": torch.cuda.get_device_name(0),
    }, indent=2) + "\n")


def summarize(run_dir: Path, run: str, cfg, test_name: str, eval_results: dict) -> None:
    """Summarize Detectron2's metrics log into experiments/<run>/metrics.json."""
    log = [json.loads(l) for l in (run_dir / "checkpoints" / "metrics.json").read_text().splitlines()]
    train_log = [r for r in log if "total_loss" in r]
    loss_keys = ["total_loss", "loss_cls", "loss_box_reg", "loss_rpn_cls", "loss_rpn_loc"]
    times = [r["time"] for r in train_log if "time" in r][2:]  # skip warm-up windows
    data_times = [r["data_time"] for r in train_log if "data_time" in r][2:]
    evals = [{"iter": r["iteration"], **{k: round(v, 2) for k, v in r.items() if k.startswith("bbox/")}}
             for r in log if BEST_METRIC in r]
    metrics = {
        "iterations": cfg.SOLVER.MAX_ITER,
        "images_per_batch": cfg.SOLVER.IMS_PER_BATCH,
        "loss_first": {k: round(train_log[0][k], 4) for k in loss_keys},
        "loss_last": {k: round(train_log[-1][k], 4) for k in loss_keys},
        "loss_curve": [{"iter": r["iteration"], **{k: round(r[k], 4) for k in loss_keys}} for r in train_log],
        "seconds_per_iter": round(statistics.median(times), 3) if times else None,
        "data_seconds_per_iter": round(statistics.median(data_times), 3) if data_times else None,
        "amp": cfg.SOLVER.AMP.ENABLED,
        "eval_history": evals,
        "best": max(evals, key=lambda e: e[BEST_METRIC]) if evals else None,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "eval": {test_name: eval_results.get("bbox", {})},
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n")

    bbox = metrics["eval"][test_name]
    print(f"\nrun {run}: total_loss {metrics['loss_first']['total_loss']} -> {metrics['loss_last']['total_loss']}, "
          f"{metrics['seconds_per_iter']} s/iter (data {metrics['data_seconds_per_iter']}), "
          f"peak VRAM {metrics['peak_vram_gb']} GB, AMP {metrics['amp']}")
    print("eval on", test_name, {k: round(v, 1) for k, v in bbox.items() if k in ("AP", "AP50", "APs")},
          {k: round(v, 1) for k, v in bbox.items() if k.startswith("AP-")})


if __name__ == "__main__":
    main()
