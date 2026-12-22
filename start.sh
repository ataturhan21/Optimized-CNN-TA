#!/usr/bin/env bash
# 1-command start: runs the project's own data, strategy and risk functions on made-up prices.
# Needs uv (https://docs.astral.sh/uv/), which fetches Python and the pinned packages itself.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
exec uv run --no-project --python 3.12 --with numpy==2.3.5 --with pandas==2.2.3 --with scikit-learn==1.8.0 --with h5py==3.15.1 python demo.py
