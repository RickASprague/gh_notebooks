# A2C: the actor-critic policy gradient, one gradient step per batch. Everything else (networks,
# rollout, advantages, value and entropy terms, training loop) is ../../common/pg.jl.
#
#   L_π(θ) = mean( log π_θ(aᵢ|sᵢ) · Âᵢ ),     ∇_θ L_π = mean( ∇_θ log π_θ(aᵢ|sᵢ) · Âᵢ )
#
# The batch came from π_θ itself, so this is the on-policy gradient, valid at this θ only:
# take one step and throw the batch away.

# Tuned with Optuna on Lunar Lander (experiments/, trial #75; see the README): many tiny updates,
# N = 8 envs × T = 5 steps = 40 transitions per step, GAE λ = 0.91, a large step size that decays
# linearly to 0, a small entropy bonus, no advantage normalization.
defaults(::Val{:a2c}) = (; N=8, T=5, η=1.8f-3, lr_decay=true, γ=0.995f0, λ=0.91f0, c_v=0.5f0,
                           c_e=0.0023f0, max_grad=5f0, norm_adv=false)
env_hyper(::Val{:a2c}, e::EnvName) = (;)
# Training budget, env steps; Optuna tunes at the same budget.
const A2C_STEPS = Dict(LUNAR_LANDER => 3_000_000, CARTPOLE => 200_000, ACROBOT => 500_000, MOUNTAIN_CAR => 1_000_000)
budget(::Val{:a2c}, e::EnvName) = A2C_STEPS[e]

policy_objective(::Val{:a2c}, l, logp_a, mb) = (mean(logp_a .* mb.Â), (;))

update!(::Val{:a2c}, l, batch) = step!(l, batch, 1:length(batch.a))
