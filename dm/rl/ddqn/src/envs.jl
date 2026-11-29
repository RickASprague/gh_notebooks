# The env table (EnvName, SPECS, get_env, outcome) is shared with the policy-gradient learners:
# ../../common/envs.jl. What stays here is DQN-specific: the Q-network per env, the Learner
# overrides per env, and where this project's files go. The DQN code reads only d and K from
# SPECS (Q_θ : ℝᵈ → ℝᴷ).
#
# MountainCar: an exploration problem, not an approximation one. The default n = 10 carries the
# first success back 10 states per update; that, not a slower ε decay, is what gets it going.

include(joinpath(@__DIR__, "..", "..", "common", "envs.jl"))

# Learner keywords that override the defaults for each env.
# ACROBOT and MOUNTAIN_CAR come from Optuna (experiments/tune.jl; studies ddqn_<env> in
# runs/optuna/ddqn.db), each confirmed against the old settings on the same 3 fresh seeds.
# LUNAR_LANDER and CARTPOLE keep the hand settings: the studies found nothing better (CartPole is
# already at 500; Lunar Lander's best trial, 278, was a lucky seed: 217 vs 264 on fresh seeds).
const HYPER = Dict(
    LUNAR_LANDER => (;),
    CARTPOLE     => (; η=1f-3),
    # trial #45: greedy −80/−74/−76 vs −82/−83/−88. Small η, a gradient step every env step,
    # Huber κ = 1 (Acrobot's rewards are −1 per step, so κ = 1 is Atari-style clipping that fits here)
    ACROBOT      => (; η=3.4f-4, γ=0.99f0, batch=256, n=5, κ=1f0, train_every=1, target_every=500,
                       polyak=false, ε_episodes=50, ε_min=0.05f0, warmup=500, capacity=200_000),
    # trial #63: greedy −106/−100/−101 vs −101/−119/−100, and training avg100 −101…−104 vs −110…−133.
    # Polyak target (τ = 2/C), n = 5, ε down to 0.01. (Hand-tuning notes: η=1e-3, n=3, ε over 400 → −129.)
    MOUNTAIN_CAR => (; η=1.58f-2, γ=0.995f0, batch=128, n=5, κ=1f0, train_every=1, target_every=1000,
                       polyak=true, τ=2f-3, ε_episodes=200, ε_min=0.01f0, warmup=500, capacity=10_000),
)

hyper(e::EnvName) = HYPER[e]

# Files are named after the env: LUNAR_LANDER → runs/lunar_lander.jls, resources/lunar_lander.png
learner_path(e::EnvName) = "runs/$(envfile(e)).jls"
plot_path(e::EnvName) = "resources/$(envfile(e)).png"

# Q_θ : ℝᵈ → ℝᴷ, one hidden layer of 64 tanh units for both.
get_model(e::EnvName) = Lux.Chain(Lux.Dense(spec(e).obs => 64, tanh), Lux.Dense(64 => spec(e).actions))
