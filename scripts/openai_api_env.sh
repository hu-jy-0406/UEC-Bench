#!/usr/bin/env bash
# Run one command with every model call of the evaluator sent directly to the OpenAI Responses API
# (scripts/eec_api_codex_shim.py).
#   scripts/openai_api_env.sh <command> [args...]
# Key: the OPENAI_API_KEY environment variable, or a file holding the key on one line
# (EECBENCH_OPENAI_KEY_FILE, default ~/.config/uec-bench/openai.key). The key is never printed or logged.
set -euo pipefail
# The pipeline wraps every stage in this loader; under scripts/openrouter_env.sh (EECBENCH_API_PROVIDER=openrouter)
# the OpenRouter loader takes over, so the provider chosen for the run is kept.
if [[ "${EECBENCH_API_PROVIDER:-openai}" == openrouter ]]; then
  exec "$(dirname -- "${BASH_SOURCE[0]}")/openrouter_env.sh" "$@"
fi
if [[ -z "${OPENAI_API_KEY:-}${EECBENCH_OPENAI_API_KEY:-}" ]]; then
  key_file="${EECBENCH_OPENAI_KEY_FILE:-$HOME/.config/uec-bench/openai.key}"
  if [[ ! -s "$key_file" ]]; then
    echo "No OpenAI key: set OPENAI_API_KEY or write the key to $key_file" >&2
    exit 2
  fi
  export EECBENCH_OPENAI_KEY_FILE="$key_file"
fi
export EECBENCH_CODEX_BACKEND=api
export EECBENCH_API_PROVIDER=openai
export EECBENCH_API_MODEL="${EECBENCH_API_MODEL:-gpt-6-luna}"
exec "$@"
