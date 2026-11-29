#!/usr/bin/env -S julia -t 1
Base.set_active_project(joinpath(@__DIR__, "..", "Project.toml"))   # dm/rl's environment, from any cwd
# Fly a trained PPO policy greedily (a = argmax π) in a window. Needs a valid X DISPLAY.
#
#   ./play.jl lunar_lander             # runs/ppo_lunar_lander.jls, 5 episodes
#   ./play.jl cartpole 10              # 10 episodes
#   ./play.jl runs/some/other.jls      # any checkpoint path

const ARG = endswith(ARGS[1], ".jls") ? abspath(ARGS[1]) : ARGS[1]   # a path you typed is from your cwd
cd(@__DIR__)                               # runs/, resources/ are relative to this project
using LinearAlgebra
BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "..", "common", "pg.jl"))
include(joinpath(@__DIR__, "src", "ppo.jl"))

path = endswith(ARG, ".jls") ? ARG : joinpath("runs", "ppo_$(envfile(parse_env(ARG))).jls")
episodes = length(ARGS) ≥ 2 ? parse(Int, ARGS[2]) : 5
l = load_learner(path)
println(l, "  ← ", path)
evaluate(l; episodes, render=true)
