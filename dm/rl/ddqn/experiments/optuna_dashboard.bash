#!/usr/bin/env bash
# Web view of this project's Optuna study (runs/optuna/ddqn.db): every trial, best so far, parameter
# importance, intermediate avg100 curves. Runs in the foreground; Ctrl-C stops it.
#
#   experiments/optuna_dashboard.bash [port=8092]      then open http://127.0.0.1:<port>/dashboard/
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
port=${1:-8092}
db=runs/optuna/ddqn.db
[ -f "$db" ] || { echo "no study yet: $db (run experiments/run_optuna.sh)"; exit 1; }
if ss -Hltn "sport = :$port" | grep -q .; then
  echo "port $port already in use (a dashboard may be running): http://127.0.0.1:$port/dashboard/"
  exit 0
fi
echo "http://127.0.0.1:$port/dashboard/"
exec ../.venv/bin/optuna-dashboard "sqlite:///$db" --host 127.0.0.1 --port "$port"
