#!/usr/bin/env -S julia -t 1
Base.set_active_project(joinpath(@__DIR__, "..", "..", "Project.toml"))   # dm/rl's environment, from any cwd
# Optuna tuning of PPO, one study per env, for sample efficiency: half the training budget (500k steps on
# Lunar Lander, where the old defaults needed ~490k to reach avg100 ≥ 200). The machinery is ../../common/tune.jl; this file is the search space.
#
#   experiments/tune.jl work <env> <worker> <trials> [steps]      (experiments/run_optuna.sh starts many)
#   experiments/tune.jl confirm <env> <trial> <seed> [steps]
#   experiments/tune.jl best <env> [k]                            → paste into env_hyper in src/ppo.jl
#   experiments/optuna_dashboard.bash                             (studies ppo_<env> in runs/optuna/ppo.db)

cd(joinpath(@__DIR__, ".."))
using LinearAlgebra
BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "..", "..", "common", "pg.jl"))
include(joinpath(@__DIR__, "..", "src", "ppo.jl"))
include(joinpath(@__DIR__, "..", "..", "common", "tune.jl"))

# minibatch ≤ N·T always holds: the smallest batch is 8 × 64 = 512.
suggest(trial, e) = (;
    γ=Float32(trial.suggest_categorical("gamma", (0.99, 0.995, 0.999))),
    λ=Float32(trial.suggest_float("gae_lambda", 0.9, 1.0)),
    N=trial.suggest_categorical("n_envs", (8, 16, 32)),
    T=trial.suggest_categorical("n_steps", (64, 128, 256, 512)),
    K=trial.suggest_categorical("n_epochs", (3, 5, 10, 20)),
    minibatch=trial.suggest_categorical("minibatch", (64, 128, 256, 512)),
    ε=Float32(trial.suggest_categorical("clip", (0.1, 0.2, 0.3))),
    η=Float32(trial.suggest_float("lr", 1e-4, 3e-3; log=true)),
    lr_decay=trial.suggest_categorical("lr_decay", (false, true)),
    norm_adv=trial.suggest_categorical("norm_adv", (false, true)),
    c_e=Float32(trial.suggest_float("ent_coef", 1e-5, 3e-2; log=true)),
    c_v=Float32(trial.suggest_categorical("vf_coef", (0.25, 0.5, 1.0))),
    max_grad=Float32(trial.suggest_categorical("max_grad_norm", (0.5, 1.0, 5.0))))

tune_main(suggest, pg_run(:ppo); prefix="ppo", db="runs/optuna/ppo.db", budget=e -> PPO_TUNE_STEPS[e])
