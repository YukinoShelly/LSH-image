#!/usr/bin/env bash
# Start the tested local service from the project root or any other directory.
set -eu
cd "$(dirname "$0")/.."
if [ -d data/torch ]; then export TORCH_HOME="${TORCH_HOME:-$PWD/data/torch}"; fi
if [ -d data/models/dinov2-main ]; then
  export DINOV2_REPO="${DINOV2_REPO:-$PWD/data/models/dinov2-main}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
python_bin="${PYTHON:-.venv/bin/python}"
if [ ! -x "$python_bin" ]; then python_bin="${PYTHON:-python3}"; fi
index_dir="${LSH_DEMO_INDEX:-data/full/index}"
if [ ! -f "$index_dir/index.sqlite3" ] || [ ! -f "$index_dir/index.npz" ]; then
  echo "缺少真实索引 $index_dir。请先执行 README 中的 demo.export_gallery。" >&2
  exit 1
fi
args=(--host 127.0.0.1 --port "${PORT:-5056}" --provider lsh --index-dir "$index_dir" --results-dir results --measure-recall)
if [ -f data/copydays/demo/pairs.json ]; then args+=(--duplicates-dir data/copydays/demo); fi
exec "$python_bin" -m demo.app "${args[@]}"
