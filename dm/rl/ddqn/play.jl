#!/usr/bin/env -S julia -t 1
Base.set_active_project(joinpath(@__DIR__, "..", "Project.toml"))   # dm/rl's environment, from any cwd
# Fly a trained DDQN greedily (ε = 0, no learning) in a window. Needs a valid X DISPLAY.
# Same as simple_infer(e; episodes) in the REPL.
#
#   ./play.jl lunar_lander             # runs/lunar_lander.jls, 5 episodes
#   ./play.jl mountain_car 10

cd(@__DIR__)
include("src/setup.jl")

e = parse_env(ARGS[1])
simple_infer(e; episodes=length(ARGS) ≥ 2 ? parse(Int, ARGS[2]) : 5)
