#!/bin/zsh
# Launch W Optuna workers on this project's study for one env, wait, print the best trials.
#   experiments/run_optuna.sh <env> [workers=16] [trials_per_worker=6] [budget=tune.jl's default for env]
#   e.g. experiments/run_optuna.sh cartpole 24 4
# Worker IDs (TPE seeds, log names) start at $FIRST (default 1): set FIRST=17 to add workers to a running study.
cd ${0:A:h}/..
ENV=${1:?usage: run_optuna.sh <env> [workers] [trials] [budget]}; W=${2:-16}; N=${3:-6}; B=${4:-}
FIRST=${FIRST:-1}
DB=$(grep -o 'db="[^"]*"' experiments/tune.jl | cut -d'"' -f2)
PREFIX=$(grep -o 'prefix="[^"]*"' experiments/tune.jl | cut -d'"' -f2)
mkdir -p runs/optuna/$ENV
for i in $(seq $FIRST $((FIRST + W - 1))); do
  experiments/tune.jl work $ENV $i $N $B > runs/optuna/$ENV/worker_$i.log 2>&1 &
done
wait
../.venv/bin/python - "${PREFIX}_${ENV}" "$DB" <<'PY'
import sys, optuna
s = optuna.load_study(study_name=sys.argv[1], storage=f"sqlite:///{sys.argv[2]}")
n = lambda st: sum(t.state.name == st for t in s.trials)
print(f"{sys.argv[1]}: {len(s.trials)} trials, {n('COMPLETE')} complete, {n('PRUNED')} pruned, {n('FAIL')} failed")
for t in sorted([t for t in s.trials if t.value is not None], key=lambda t: -t.value)[:10]:
    print(f"#{t.number:3d}  greedy {t.value:7.1f}  avg100 {t.user_attrs.get('avg100', float('nan')):7.1f}  {t.params}")
PY
