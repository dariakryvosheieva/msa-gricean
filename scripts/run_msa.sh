#!/bin/bash

set -euo pipefail

cd "${MSA_REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"

export PATH="$PWD/.tools/node/bin:$PATH"

export HF_HUB_CACHE="${HF_HUB_CACHE:-/orcd/scratch/orcd/001/daria_k/hf_cache/hub}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-/home/daria_k/.cache/huggingface/token}"
unset HF_HOME

PY="${MSA_PYTHON:-$PWD/.venv/bin/python}"
MODEL="${MSA_MODEL:-Qwen/Qwen3-Coder-Next-FP8}"

ITEMS_TO_RUN_ARGS=()
if [ -n "${MSA_ITEMS_TO_RUN:-}" ]; then
  ITEMS_TO_RUN_ARGS=(--items-to-run "$MSA_ITEMS_TO_RUN")
fi

echo "model=$MODEL python=$PY items_to_run=${MSA_ITEMS_TO_RUN:-all}"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'CUDA is not available'; print('gpus', torch.cuda.device_count());
[print('gpu', i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"

"$PY" -m msa run \
  --backend transformers \
  --model "$MODEL" \
  --k-informal "${MSA_K_INFORMAL:-8}" \
  --k-program "${MSA_K_PROGRAM:-4}" \
  --samples "${MSA_SAMPLES:-500}" \
  --seed "${MSA_SEED:-0}" \
  "${ITEMS_TO_RUN_ARGS[@]}"
