#!/usr/bin/env -S julia -t 1
Base.set_active_project(joinpath(@__DIR__, "..", "..", "Project.toml"))   # dm/rl's environment, from any cwd
# Optuna tuning of DDQN, one study per env (ddqn_<env> in runs/optuna/ddqn.db). The machinery is
# ../../common/tune.jl; this file is the search space and how one trial trains. Budget = episodes.
#
#   experiments/tune.jl work <env> <worker> <trials> [episodes]    (experiments/run_optuna.sh starts many)
#   experiments/tune.jl confirm <env> <trial> <seed> [episodes]
#   experiments/tune.jl best <env> [k]                            → paste into HYPER in src/envs.jl
#   experiments/optuna_dashboard.bash

cd(joinpath(@__DIR__, ".."))
include(joinpath(@__DIR__, "..", "src", "setup.jl"))
using Random, Statistics
include(joinpath(@__DIR__, "..", "..", "common", "tune.jl"))

const EPISODES = Dict(LUNAR_LANDER => 1000, CARTPOLE => 500, ACROBOT => 500, MOUNTAIN_CAR => 1000)

# One search space for every env; the studies are separate, so each env finds its own optimum.
# τ (Polyak rate) follows target_every, as in the README: mean lag 1/τ = C/2.
function suggest(trial, e)
    C = trial.suggest_categorical("target_every", (250, 500, 1000, 2000))
    return (; η=trial.suggest_float("lr", 1e-4, 3e-2; log=true),
              γ=trial.suggest_categorical("gamma", (0.99, 0.995, 0.999)),
              batch=trial.suggest_categorical("batch", (64, 128, 256)),
              n=trial.suggest_categorical("n_step", (1, 3, 5, 10)),
              κ=trial.suggest_categorical("huber_kappa", (1.0, 10.0, 30.0, 1e6)),
              train_every=trial.suggest_categorical("train_every", (1, 2, 4)),
              target_every=C, τ=2 / C,
              polyak=trial.suggest_categorical("polyak", (false, true)),
              ε_episodes=trial.suggest_categorical("eps_episodes", (50, 100, 200, 400)),
              ε_min=trial.suggest_categorical("eps_min", (0.01, 0.05, 0.1)),
              warmup=trial.suggest_categorical("warmup", (500, 1000, 5000)),
              capacity=trial.suggest_categorical("capacity", (10_000, 50_000, 200_000)))
end

avg100(x) = mean(@view x[max(1, end - 99):end])

# Train `episodes` episodes (the same loop as train!, without the progress bar), reporting the
# 100-episode average every episodes/12; then 20 greedy episodes on fixed seeds.
function run_trial(hp, e, seed, episodes, report)
    Random.seed!(seed)                         # ε-greedy and replay sampling use the global RNG
    env, l = create_learner(e; hp...)
    every = max(1, episodes ÷ 12)
    pruned, k = false, 0
    try
        for outer k in 1:episodes
            anneal!(l, k)
            push!(l.returns, run_episode(env, l; seed=1_000_000 * seed + k).G)
            k % every == 0 && (pruned = report(avg100(l.returns), k)) && break
        end
        score = nothing
        if !pruned
            l.ε = 0f0
            score = mean(run_episode(env, l; seed=100_000 + j, learn=false).G for j in 1:20)
        end
        return (; score, attrs=(; avg100=avg100(l.returns), episodes=k, steps=l.steps),
                  save=path -> save_learner(path, l))
    finally
        env.close()
    end
end

tune_main(suggest, run_trial; prefix="ddqn", db="runs/optuna/ddqn.db", budget=e -> EPISODES[e])
