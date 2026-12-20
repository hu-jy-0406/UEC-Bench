#!/usr/bin/env bash
# Run one command with every model call of the evaluator sent through OpenRouter's Responses API
# (model "openai/<EECBENCH_API_MODEL>", routed only to OpenAI; scripts/eec_api_codex_shim.py).
#   scripts/openrouter_env.sh <command> [args...]
# Key: the OPENROUTER_API_KEY environment variable, or a file holding the key on one line
# (EECBENCH_OPENROUTER_KEY_FILE, default ~/.config/uec-bench/openrouter.key). The key is never printed or logged.
set -euo pipefail
if [[ -z "${OPENROUTER_API_KEY:-}${EECBENCH_OPENROUTER_API_KEY:-}" ]]; then
  key_file="${EECBENCH_OPENROUTER_KEY_FILE:-$HOME/.config/uec-bench/openrouter.key}"
  if [[ ! -s "$key_file" ]]; then
    echo "No OpenRouter key: set OPENROUTER_API_KEY or write the key to $key_file" >&2
    exit 2
  fi
  export EECBENCH_OPENROUTER_KEY_FILE="$key_file"
fi
export EECBENCH_CODEX_BACKEND=api
export EECBENCH_API_PROVIDER=openrouter
export EECBENCH_API_MODEL="${EECBENCH_API_MODEL:-gpt-6-luna}"
exec "$@"
