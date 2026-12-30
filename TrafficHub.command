#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="$PWD/.venv/bin:$HOME/.local/bin:/opt/homebrew/bin:$PATH"
if [[ ! -f web/dist/index.html ]]; then
  (cd web && npm ci && npm run build)
fi
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.11
  uv pip install -r requirements.txt
fi
exec .venv/bin/python -m odlab.launch
