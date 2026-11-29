# PPO: the same actor-critic, but each batch gets K epochs of minibatch steps. Two changes to A2C:
#
#   1. the ratio   ρᵢ = π_θ(aᵢ|sᵢ) / π_old(aᵢ|sᵢ) = exp(log π_θ − log π_old)
#      weights each stored action by how much likelier it is now than when it was sampled;
#      at θ = θ_old, ∇ρ = ∇ log π, so the first step is exactly A2C's.
#   2. the clip    L_π(θ) = mean( min(ρᵢÂᵢ, clip(ρᵢ, 1−ε, 1+ε)Âᵢ) )
#      once ρ leaves [1−ε, 1+ε] in the direction Â wants, that sample's gradient is zero.
#
# Everything else (networks, rollout, GAE, value and entropy terms, training loop) is
# ../../common/pg.jl, the same code ../actor_critic runs.

# Defaults: rl-zoo's LunarLander settings. 16 envs × 256 steps = 4096 transitions per batch, K = 10
# epochs of 256-sample minibatches, GAE λ = 0.98, γ = 0.999, advantages normalized per minibatch.
defaults(::Val{:ppo}) = (; N=16, T=256, η=3f-4, γ=0.999f0, λ=0.98f0, c_v=0.5f0, c_e=0.01f0,
                           max_grad=0.5f0, norm_adv=true, K=10, minibatch=256, ε=0.2f0)

# Per-env overrides. LUNAR_LANDER: Optuna study ppo_lunar_lander, trial #117, confirmed on 3 new
# seeds (greedy 273 / 283 / 279, avg100 ≥ 200 by 156k–279k steps; the defaults needed 492k).
# K = 5 epochs of 128-sample minibatches, clip 0.3, γ = 0.995, η ≈ 2.7·10⁻³ decaying linearly to 0.
const PPO_ENV = Dict(
    LUNAR_LANDER => (; γ=0.995f0, λ=0.952f0, N=16, T=256, K=5, minibatch=128, ε=0.3f0, η=2.7f-3,
                       lr_decay=true, norm_adv=true, c_e=0.018f0, c_v=0.25f0, max_grad=0.5f0),
    CARTPOLE     => (; γ=0.99f0, λ=0.95f0),
    # ppo_acrobot #34: greedy −67/−71/−71 vs the defaults' −78/−97/−92 on the same fresh seeds.
    ACROBOT      => (; γ=0.99f0, λ=0.944f0, N=8, T=256, K=10, minibatch=64, ε=0.3f0, η=2.0f-3,
                       lr_decay=true, norm_adv=false, c_e=2f-4, c_v=0.25f0, max_grad=0.5f0),
    # ppo_mountain_car #34: greedy −98/−98/−98 vs the defaults' −115/−129/−200 (one seed never
    # reached the flag). 20 epochs per batch squeeze more out of the rare successful rollouts.
    MOUNTAIN_CAR => (; γ=0.995f0, λ=0.981f0, N=16, T=256, K=20, minibatch=128, ε=0.2f0, η=1.8f-3,
                       lr_decay=true, norm_adv=true, c_e=1.5f-5, c_v=0.5f0, max_grad=0.5f0),
)
env_hyper(::Val{:ppo}, e::EnvName) = get(PPO_ENV, e, (; γ=0.99f0, λ=0.95f0))
# Training budget, env steps. Optuna tunes at PPO_TUNE_STEPS, for sample efficiency.
const PPO_STEPS = Dict(LUNAR_LANDER => 600_000, CARTPOLE => 300_000, ACROBOT => 500_000, MOUNTAIN_CAR => 1_000_000)
const PPO_TUNE_STEPS = Dict(LUNAR_LANDER => 500_000, CARTPOLE => 150_000, ACROBOT => 250_000, MOUNTAIN_CAR => 1_000_000)
budget(::Val{:ppo}, e::EnvName) = PPO_STEPS[e]

function policy_objective(::Val{:ppo}, l, logp_a, mb)
    ρ = exp.(logp_a .- mb.lp_old)
    L = mean(min.(ρ .* mb.Â, clamp.(ρ, 1 - l.ε, 1 + l.ε) .* mb.Â))
    stats = Zygote.ignore() do                     # diagnostics only, not differentiated
        (; kl=mean((ρ .- 1) .- log.(ρ)), clipfrac=mean(abs.(ρ .- 1) .> l.ε))
    end
    return L, stats
end

function update!(::Val{:ppo}, l, batch)
    B = length(batch.a)
    mbsize = l.minibatch == 0 ? B : l.minibatch
    stats = nothing
    for epoch in 1:l.K
        perm = randperm(B)
        for k in 1:mbsize:B-mbsize+1
            stats = step!(l, batch, perm[k:k+mbsize-1])
        end
    end
    return stats
end
