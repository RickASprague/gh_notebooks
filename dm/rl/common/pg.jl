# The policy-gradient core shared by ../actor_critic (A2C) and ../ppo: the actor and critic, N
# parallel envs, the rollout, the advantages, the loss's value and entropy terms, the training loop,
# evaluation and checkpoints. An algorithm file (a2c.jl, ppo.jl) supplies, for its Val(alg):
#
#   defaults(::Val)          hyperparameters (NamedTuple of Learner fields)
#   env_hyper(::Val, e)      per-env overrides
#   budget(::Val, e)         default training length, env steps
#   policy_objective(::Val, l, logp_a, mb) → (L_π, stats)     the policy term of the loss
#   update!(::Val, l, batch) → stats                           gradient steps on one batch
#
#   actor   π_θ(·|s) = softmax(MLP_θ(s)) : ℝᵈ → Δᴷ      (64-64 tanh)
#   critic  V_φ(s) = MLP_φ(s) : ℝᵈ → ℝ                  (64-64 tanh, separate network)

using PyCall
using Lux, NNlib, Random, Statistics, LinearAlgebra
using Optimisers, Zygote, Functors
using Printf, Serialization

include(joinpath(@__DIR__, "envs.jl"))     # EnvName, SPECS, get_env (shared with ddqn)
include(joinpath(@__DIR__, "plots.jl"))    # PlotStyle, show_curve (shared with ddqn)

Base.@kwdef mutable struct Learner{A, C, P, S, O}
    alg::Symbol                   # :a2c or :ppo
    envname::EnvName
    actor::A
    critic::C
    p::P                          # (actor = θ, critic = φ)
    st::S
    opt_state::O
    η::Float32                    # Adam step size
    N::Int                        # parallel envs
    T::Int                        # rollout length per env: one batch = N·T transitions
    γ::Float32
    λ::Float32                    # GAE λ (1 = Monte Carlo return to the rollout's cut, bootstrapped there)
    c_v::Float32                  # value-loss weight
    c_e::Float32                  # entropy-bonus weight
    max_grad::Float32             # global gradient-norm clip
    norm_adv::Bool                # Â ← (Â − mean)/std per minibatch
    lr_decay::Bool = false        # η decays linearly to 0 over the training budget
    K::Int = 1                    # PPO: epochs per batch
    minibatch::Int = 0            # PPO: minibatch size (0 = whole batch)
    ε::Float32 = 0.2f0            # PPO: clip range
    steps::Int = 0                # env steps so far (all envs)
    returns::Vector{Float64} = Float64[]   # every finished training episode's return
    return_steps::Vector{Int} = Int[]      # env steps (all envs) when each of those episodes ended
end

const HYPER_FIELDS = (:η, :N, :T, :γ, :λ, :c_v, :c_e, :max_grad, :norm_adv, :lr_decay, :K, :minibatch, :ε)

function Learner(alg::Symbol, e::EnvName; seed=0, hidden=64, kw...)
    d, K = spec(e).obs, spec(e).actions
    actor = Chain(Dense(d => hidden, tanh), Dense(hidden => hidden, tanh), Dense(hidden => K))
    critic = Chain(Dense(d => hidden, tanh), Dense(hidden => hidden, tanh), Dense(hidden => 1))
    rng = Xoshiro(seed)
    pa, sa = Lux.setup(rng, actor)
    pc, sc = Lux.setup(rng, critic)
    pa.layer_3.weight .*= 0.01f0                 # π starts ≈ uniform
    p, st = (; actor=pa, critic=pc), (; actor=sa, critic=sc)
    h = merge(defaults(Val(alg)), env_hyper(Val(alg), e), NamedTuple(kw))
    opt_state = Optimisers.setup(Optimisers.Adam(h.η, (0.9f0, 0.999f0), 1f-5), p)
    return Learner(; alg, envname=e, actor, critic, p, st, opt_state, h...)
end

Base.show(io::IO, ::MIME"text/plain", l::Learner) = show(io, l)
Base.show(io::IO, l::Learner) = print(io, "Learner($(l.alg), $(l.envname), $(l.steps) steps, ",
                                      "$(length(l.returns)) episodes)")

# ---- networks ----
logits(l, p, s) = first(l.actor(s, p.actor, l.st.actor))             # K × B
value(l, p, s) = vec(first(l.critic(s, p.critic, l.st.critic)))      # B

# a ~ Categorical(softmax(z)) per column, by inverting the CDF. Actions are 1-based.
function sample_actions(rng, z)
    P = softmax(z; dims=1)
    K = size(P, 1)
    return map(axes(P, 2)) do i
        u, k, c = rand(rng), 1, P[1, i]
        while c < u && k < K
            k += 1
            c += P[k, i]
        end
        k
    end
end

# ---- N envs, stepped one by one through PyCall ----
mutable struct Envs
    envs::Vector{PyObject}
    obs::Matrix{Float32}          # d × N, current state of each env
    G::Vector{Float64}            # running return of each env's current episode
end

function Envs(e::EnvName, N; seed=0)
    envs = [get_env(e) for _ in 1:N]
    obs = reduce(hcat, [Float32.(env.reset(; seed=seed + i)[1]) for (i, env) in enumerate(envs)])
    return Envs(envs, obs, zeros(N))
end

Base.close(E::Envs) = foreach(env -> env.close(), E.envs)

# Run every env T steps with the current policy (θ frozen: this is π_old). Store per step
#   s, a, r, d (episode ended), log π_old(a|s), V(s);  plus V(s_T) to bootstrap the cut.
# A time-limit truncation is not a failure: its reward gets γV(s′) added, then d = 1 as usual.
function rollout!(l::Learner, E::Envs, rng)
    N, T = l.N, l.T
    d = size(E.obs, 1)
    S = zeros(Float32, d, N, T)
    A = zeros(Int, N, T)
    R = zeros(Float32, N, T)
    D = zeros(Float32, N, T)
    LP = zeros(Float32, N, T)
    V = zeros(Float32, N, T + 1)
    for t in 1:T
        s = copy(E.obs)
        z = logits(l, l.p, s)
        a = sample_actions(rng, z)
        logp = logsoftmax(z; dims=1)
        S[:, :, t] = s
        A[:, t] = a
        LP[:, t] = [logp[a[i], i] for i in 1:N]
        V[:, t] = value(l, l.p, s)
        for i in 1:N
            o, r, terminated, truncated, _ = E.envs[i].step(a[i] - 1)       # Python actions are 0-based
            o = Float32.(o)
            E.G[i] += r
            if terminated || truncated
                truncated && !terminated && (r += l.γ * only(value(l, l.p, reshape(o, :, 1))))
                push!(l.returns, E.G[i])
                push!(l.return_steps, l.steps + (t - 1) * N + i)
                E.G[i] = 0
                o = Float32.(E.envs[i].reset()[1])
                D[i, t] = 1
            end
            R[i, t] = r
            E.obs[:, i] = o
        end
    end
    V[:, T+1] = value(l, l.p, E.obs)
    l.steps += N * T
    return (; S, A, R, D, LP, V)
end

# GAE, one backward sweep (see the GAE note):
#   δₜ = rₜ + γ(1 − dₜ)V(sₜ₊₁) − V(sₜ),   Âₜ = δₜ + γλ(1 − dₜ)Âₜ₊₁,   Rₜ = Âₜ + V(sₜ)
# λ = 1: Âₜ = (discounted rewards to the episode end or the cut, + γᵏV at the cut) − V(sₜ).
function advantages(b, γ, λ)
    N, T = size(b.R)
    Â = zeros(Float32, N, T)
    acc = zeros(Float32, N)
    for t in T:-1:1
        live = 1 .- b.D[:, t]
        δ = b.R[:, t] .+ γ .* live .* b.V[:, t+1] .- b.V[:, t]
        acc = δ .+ γ * λ .* live .* acc
        Â[:, t] = acc
    end
    return Â, Â .+ b.V[:, 1:T]
end

# Flatten a rollout into columns: one column per transition, B = N·T.
function flatten(b, Â, R)
    d = size(b.S, 1)
    return (; s=reshape(b.S, d, :), a=vec(b.A), lp_old=vec(b.LP), Â=vec(Â), R=vec(R))
end

onehot(a, K) = Float32.((1:K) .== a')                    # K × B

# The loss for one (mini)batch, minimized. The policy term is the only thing A2C and PPO disagree
# on: policy_objective is defined in a2c.jl and ppo.jl.
#   loss = −L_π + c_v · mean((V_φ(s) − R)²) − c_e · mean(ℋ[π_θ(·|s)])
function loss(l::Learner, p, mb)
    logp = logsoftmax(logits(l, p, mb.s); dims=1)             # K × B
    logp_a = vec(sum(logp .* mb.mask; dims=1))                # log π_θ(aᵢ|sᵢ)
    H = -mean(sum(exp.(logp) .* logp; dims=1))
    L_V = mean(abs2, value(l, p, mb.s) .- mb.R)
    L_π, stats = policy_objective(Val(l.alg), l, logp_a, mb)
    return -L_π + l.c_v * L_V - l.c_e * H, (; stats..., H, L_V)
end

# One Adam step on a minibatch (columns idx of the flattened batch), global-norm gradient clip.
function step!(l::Learner, batch, idx)
    Â = batch.Â[idx]
    l.norm_adv && (Â = (Â .- mean(Â)) ./ (std(Â) + 1f-8))
    mb = (; s=batch.s[:, idx], mask=onehot(batch.a[idx], spec(l.envname).actions),
            lp_old=batch.lp_old[idx], Â, R=batch.R[idx])
    (ℓ, stats), back = Zygote.pullback(p -> loss(l, p, mb), l.p)
    ∇ = only(back((one(ℓ), nothing)))
    leaves = filter(x -> x isa AbstractArray, Functors.fleaves(∇))
    gnorm = sqrt(sum(x -> sum(abs2, x), leaves))
    gnorm > l.max_grad && foreach(x -> x .*= l.max_grad / gnorm, leaves)
    l.opt_state, l.p = Optimisers.update!(l.opt_state, l.p, ∇)
    return stats
end

avg_last(x, n=100) = isempty(x) ? NaN : mean(@view x[max(1, end - n + 1):end])

# Collect a batch, compute advantages, update (a2c.jl / ppo.jl), until `steps` env steps.
# Every `every` steps: print a progress line, and call report(l, avg100) if given; it returning
# true stops training early (an Optuna pruner, for one).
function train!(l::Learner; steps=budget(Val(l.alg), l.envname), seed=0, every=50_000, plots=BothPlots,
                report=nothing)
    rng = Xoshiro(seed)
    E = Envs(l.envname, l.N; seed)
    solved_at = nothing
    next_print = l.steps + every
    t0 = time()
    stats = nothing
    try
        while l.steps < steps
            l.lr_decay && Optimisers.adjust!(l.opt_state, l.η * max(0f0, 1f0 - Float32(l.steps / steps)))
            b = rollout!(l, E, rng)
            Â, R = advantages(b, l.γ, l.λ)
            stats = update!(Val(l.alg), l, flatten(b, Â, R))
            avg = avg_last(l.returns)
            if solved_at === nothing && length(l.returns) ≥ 100 && avg ≥ spec(l.envname).solved
                solved_at = l.steps
            end
            if l.steps ≥ next_print
                next_print += every
                @printf("%8d steps  %5d eps  avg100 %7.1f  H %.3f  L_V %8.2f  %s  %4.0f s\n",
                        l.steps, length(l.returns), avg, stats.H, stats.L_V, extra(stats), time() - t0)
                flush(stdout)
                report !== nothing && report(l, avg) && (println("stopped early by report"); break)
            end
        end
    finally
        close(E)
    end
    @printf("done: %d steps, %d episodes, avg100 %.1f, %.0f s, solved (avg100 ≥ %d) at %s\n",
            l.steps, length(l.returns), avg_last(l.returns), time() - t0, spec(l.envname).solved,
            solved_at === nothing ? "never" : string(solved_at, " steps"))
    sp = spec(l.envname)
    show_curve(l.returns, plots; path=plot_path(l), solved=sp.solved, ylim=sp.ylim,
               title="$(sp.id) $(uppercase(string(l.alg)))")
    return l
end

extra(stats) = join(("$k $(round(v; sigdigits=3))" for (k, v) in pairs(stats) if k ∉ (:H, :L_V)), "  ")

# Greedy evaluation: a = argmax π_θ(·|s), no learning, fresh seeds.
function evaluate(l::Learner; episodes=20, seed=100_000, render=false)
    env = get_env(l.envname; render)
    returns = Float64[]
    try
        for k in 1:episodes
            o, _ = env.reset(; seed=seed + k)
            G, done = 0.0, false
            while !done
                a = argmax(vec(logits(l, l.p, reshape(Float32.(o), :, 1))))
                o, r, terminated, truncated, _ = env.step(a - 1)
                G += r
                done = terminated || truncated
            end
            push!(returns, G)
        end
    finally
        env.close()
    end
    solved = spec(l.envname).solved
    @printf("greedy eval: %.1f ± %.1f over %d episodes, %d/%d ≥ %d\n", mean(returns), std(returns),
            episodes, count(≥(solved), returns), episodes, solved)
    return returns
end

# ---- checkpoints: plain data, rebuilt through the constructor ----
learner_path(l) = "runs/$(l.alg)_$(envfile(l.envname)).jls"
plot_path(l) = "resources/$(l.alg)_$(envfile(l.envname)).png"

function save_learner(path, l::Learner)
    mkpath(dirname(path))
    hyper = NamedTuple{HYPER_FIELDS}(map(f -> getfield(l, f), HYPER_FIELDS))
    serialize(path, (; l.alg, l.envname, hyper, l.p, l.opt_state, l.steps, l.returns, l.return_steps))
    return path
end

function load_learner(path)
    s = deserialize(path)
    l = Learner(s.alg, s.envname; s.hyper...)          # fields added since the save keep their defaults
    l.p, l.opt_state, l.steps = s.p, s.opt_state, s.steps
    append!(l.returns, s.returns)
    hasproperty(s, :return_steps) && append!(l.return_steps, s.return_steps)   # absent in older checkpoints
    return l
end
