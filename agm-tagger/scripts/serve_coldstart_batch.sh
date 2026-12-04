#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: AGM_COLDSTART_ROOT=/path/to/batch AGM_MODEL_PATH=/path/to/weights \
       AGM_VLM_ENV=/path/to/vllm-env bash scripts/serve_coldstart_batch.sh draft|review [options]

The batch contains inputs.json and input/. Run draft, then build ground/routes.json,
then run review. Forwarded options include --numbers, --seed and (review only)
--deletion-spans FILE. AGM_PYTHON optionally selects the client Python interpreter.
USAGE
}
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  draft|review) mode="$1"; shift ;;
  *) usage >&2; exit 2 ;;
esac

: "${AGM_COLDSTART_ROOT:?set AGM_COLDSTART_ROOT to this batch directory}"
: "${AGM_MODEL_PATH:?set AGM_MODEL_PATH to the local Qwen3.5-9B weights}"
root="$(cd -- "$AGM_COLDSTART_ROOT" && pwd)"
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
env_dir="${AGM_VLM_ENV:-$root/vlm/env}"
python="${AGM_PYTHON:-$env_dir/bin/python}"
model_name="${AGM_MODEL_NAME:-Qwen/Qwen3.5-9B}"
port="${AGM_VLM_PORT:-18735}"
url="http://127.0.0.1:$port"

[[ -f "$root/inputs.json" && -d "$root/input" && -d "$AGM_MODEL_PATH" && -x "$env_dir/bin/vllm" ]] || {
  echo 'Check inputs.json, input/, AGM_MODEL_PATH and AGM_VLM_ENV/bin/vllm.' >&2; exit 2;
}
if [[ "$mode" == review && ! -f "$root/ground/routes.json" ]]; then
  echo 'review requires ground/routes.json from the detector.' >&2; exit 2
fi

export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"
"$python" -c 'from agm_tagger.models import ContentCall, EnumCall; from PIL import Image; import yaml'
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="${HF_HOME:-$root/vlm/cache}" VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$root/vlm/cache/vllm}"
export TMPDIR="${TMPDIR:-$root/vlm/tmp}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" VLLM_NO_USAGE_STATS=1
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$TMPDIR" "$root/vlm"
exec 9>"${AGM_GPU_LOCK:-/tmp/agm-coldstart-gpu.lock}"
flock -w 2400 9
server="$root/vlm/$mode-server.log"
if curl --noproxy '*' -s --max-time 2 "$url/v1/models" >/dev/null; then
  echo 'Selected port is already in use.' >&2; exit 1
fi
setsid "$env_dir/bin/vllm" serve "$AGM_MODEL_PATH" \
  --served-model-name "$model_name" --host 127.0.0.1 --port "$port" \
  --dtype bfloat16 --max-model-len 32768 --enforce-eager --gpu-memory-utilization .62 \
  --max-num-seqs 1 --max-num-batched-tokens 4096 --limit-mm-per-prompt '{"image":2,"video":0}' \
  --reasoning-parser qwen3 >>"$server" 2>&1 </dev/null 9>&- &
pid=$!
cleanup() { kill -TERM -- "-$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for ((attempt=0; attempt<150; attempt++)); do
  kill -0 "$pid" || { tail -n 12 "$server"; exit 1; }
  if curl --noproxy '*' -fsS --max-time 4 "$url/health" >/dev/null 2>&1; then break; fi
  sleep 4
done
curl --noproxy '*' -fsS --max-time 8 "$url/v1/models" > "$root/vlm/server-model.json"
"$python" "$project/scripts/run_coldstart_vlm.py" "$mode" --root "$root" --model "$model_name" --endpoint "$url/v1" "$@"
