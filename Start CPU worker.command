#!/bin/zsh
set -eu
cd "${0:A:h}"
umask 077
export PATH="$PWD/.venv/bin:$HOME/.local/bin:/opt/homebrew/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
  echo "Install the local dependencies using TrafficHub.command first."
  exit 1
fi
exec .venv/bin/python -m odlab.cpu_worker
