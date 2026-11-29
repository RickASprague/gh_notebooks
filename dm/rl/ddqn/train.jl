#!/usr/bin/env -S julia -t 1
Base.set_active_project(joinpath(@__DIR__, "..", "Project.toml"))   # dm/rl's environment, from any cwd
# Train DDQN on one env: by default on one seed per hardware thread (48) in parallel, keeping the best.
#
#   ./train.jl lunar_lander               # 48 seeds → best to runs/lunar_lander.jls; all in runs/lunar_lander/
#   ./train.jl cartpole 500               # explicit budget, episodes (default 1000)
#   ./train.jl lunar_lander --seeds 1     # one run: simple_train(e; episodes), the old behaviour
#
# Overwrites that env's checkpoint. Each seed's greedy score is the mean over 50 episodes (ε = 0).
# Watch the result with ./play.jl. Why seeds rather than threads: see ../common/seeds.jl.

cd(@__DIR__)                               # runs/, resources/ are relative to this project
include(joinpath(@__DIR__, "src", "setup.jl"))
using Random, Statistics, Printf
include(joinpath(@__DIR__, "..", "common", "seeds.jl"))

o = parse_train_args(ARGS)
e = parse_env(o.env)
episodes = something(o.budget, 1000)
sp = spec(e)

if ischild(o)                              # one seed, launched by the parent below
    Random.seed!(o.seed)                   # ε-greedy and replay sampling use the global RNG
    env, l = create_learner(e)
    try
        train!(l, env; episodes, seed=1_000_000 * o.seed, plots=NoPlot)
        save_learner(o.out, l)
        l.ε = 0f0
        println("SCORE ", mean(run_episode(env, l; seed=100_000 + j, learn=false).G for j in 1:50))
        print_metrics(l.returns, l.return_steps, sp.solved)
    finally
        env.close()
    end
elseif o.seeds == 1
    simple_train(e; episodes)
else
    dir = "runs/$(envfile(e))"
    results = train_seeds(@__FILE__, o, dir)
    keep_best(results, dir, learner_path(e), sp.solved)
    l = load_learner(learner_path(e))
    show_curve(l.returns, BothPlots; path=plot_path(e), solved=sp.solved, ylim=sp.ylim,
               title="$(sp.id) DQN, best of $(length(results)) seeds")
end
