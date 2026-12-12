#!/usr/bin/env bash
# Build the Gannet training environment (.venv) from pyproject.toml and uv.lock.
#
#   bash scripts/setup_env.sh
#
# Phase 1 installs torch and the build tools; phase 2 compiles detectron2 against
# that torch. Then scripts/check_env.py runs the Step 3 done checks.
set -euo pipefail
cd "$(dirname "$0")/.."

# nvcc 12.4 accepts gcc up to 13; Ubuntu 26.04's default gcc is 15.
export CC=gcc-13
export CXX=g++-13
# Compile CUDA ops for the RTX 4060 (compute capability 8.9) only.
export TORCH_CUDA_ARCH_LIST="8.9"
export FORCE_CUDA=1
# Parallel compile jobs; keeps the build inside WSL's ~10 GB of RAM.
export MAX_JOBS=4

echo "== Phase 1: torch and build tools"
uv sync --no-install-package detectron2

echo "== Phase 2: build detectron2"
uv sync

echo "== Checks"
uv run python scripts/check_env.py
