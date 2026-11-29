#!/usr/bin/env -S julia -t 1
Base.set_active_project(joinpath(@__DIR__, "..", "Project.toml"))   # dm/rl's environment, from any cwd
# Train A2C on one env: by default on one seed per hardware thread (48) in parallel, keeping the best.
#
#   ./train.jl lunar_lander               # 48 seeds → best to runs/a2c_lunar_lander.jls; all in runs/a2c_lunar_lander/
#   ./train.jl cartpole 200000            # explicit budget, env steps
#   ./train.jl lunar_lander --seeds 1     # one run, seed 0, the old behaviour
#
# Each seed's greedy score is the mean over 50 episodes. Watch the result with ./play.jl.
# Why seeds rather than threads: see ../common/seeds.jl.

cd(@__DIR__)                               # runs/, resources/ are relative to this project
using LinearAlgebra
BLAS.set_num_threads(1)                    # 64×64 matmuls: threads only add overhead

include(joinpath(@__DIR__, "..", "common", "pg.jl"))
include(joinpath(@__DIR__, "..", "common", "seeds.jl"))
include(joinpath(@__DIR__, "src", "a2c.jl"))

o = parse_train_args(ARGS)
e = parse_env(o.env)
steps = something(o.budget, budget(Val(:a2c), e))
sp = spec(e)

if ischild(o)                              # one seed, launched by the parent below
    l = Learner(:a2c, e; seed=o.seed)
    train!(l; steps, seed=o.seed, every=max(1, steps ÷ 10), plots=NoPlot)
    save_learner(o.out, l)
    println("SCORE ", mean(evaluate(l; episodes=50)))
    print_metrics(l.returns, l.return_steps, sp.solved)
elseif o.seeds == 1
    l = Learner(:a2c, e)
    train!(l; steps)
    println("learner → ", save_learner(learner_path(l), l))
    evaluate(l)
else
    dir = "runs/a2c_$(envfile(e))"
    results = train_seeds(@__FILE__, o, dir)
    keep_best(results, dir, "runs/a2c_$(envfile(e)).jls", sp.solved)
    l = load_learner("runs/a2c_$(envfile(e)).jls")
    show_curve(l.returns, BothPlots; path=plot_path(l), solved=sp.solved, ylim=sp.ylim,
               title="$(sp.id) A2C, best of $(length(results)) seeds")
end
