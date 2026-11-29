# PPO in Julia, on Lunar Lander & CartPole

Proximal Policy Optimization (Schulman et al. 2017): the actor-critic of [`../actor_critic`](../actor_critic),
but each batch is reused for K epochs of minibatch steps. Lux + Zygote + Adam on the CPU, with
Gymnasium via PyCall.

This directory holds only the algorithm, [`src/ppo.jl`](src/ppo.jl). The networks, rollout, GAE,
value and entropy terms and training loop are [`../common/pg.jl`](../common/pg.jl), the same code A2C
runs. PPO differs from A2C in exactly two things:

1. **The ratio**, which reweights the stored action by how much likelier it is now than when it was
   sampled:

   ρᵢ = π_θ(aᵢ|sᵢ) / π_old(aᵢ|sᵢ) = exp(log π_θ(aᵢ|sᵢ) − log π_old(aᵢ|sᵢ))

   log π_old is a number saved during the rollout, so only one network is evaluated. At θ = θ_old,
   ∇ρ = ∇ log π, so the first step is A2C's.
2. **The clip**, which stops the reuse from pushing the policy too far from the one that collected the data:

   L_π(θ) = mean(min(ρᵢÂᵢ, clip(ρᵢ, 1 − ε, 1 + ε)Âᵢ)),  ε = 0.2

   Once ρ leaves [1 − ε, 1 + ε] in the direction Â wants, that sample's gradient is zero.

The settings differ too: a batch is 16 envs × 256 steps = 4096, with K = 10 epochs of 256-sample
minibatches. That's 160 Adam steps per batch against A2C's one. GAE λ = 0.98, γ = 0.999, η = 3·10⁻⁴,
and advantages are normalized per minibatch (rl-zoo's LunarLander settings). CartPole uses
γ = 0.99, λ = 0.95.

## Run

```bash
./train.jl lunar_lander            # 48 seeds in parallel (one per hardware thread), best → runs/ppo_lunar_lander.jls
./train.jl cartpole 100000         # explicit budget in env steps
./train.jl lunar_lander --seeds 1  # a single run (seed 0), with live progress
./play.jl lunar_lander             # fly 5 greedy episodes in a window (needs a valid DISPLAY)
./play.jl cartpole 10              # 10 episodes; or give any .jls checkpoint path
```

**Why 48 seeds rather than 48 threads:** one RL run is a sequential chain (env step → act → update) of
μs-sized links, so it can't use more than one core, and parallel env processes don't help (a
LunarLander step costs about as much as moving it between processes). Seeds are independent: 48 of them
take about the wall time of one run, the best checkpoint is kept, and the summary shows the spread
(mean ± std, min, seeds solved). Every seed's checkpoint and log stays in `runs/ppo_<env>/`. See
`../common/seeds.jl`.

The progress lines add `kl` (the k₃ estimate of KL(π_old ‖ π_θ), last minibatch) and `clipfrac` (the
fraction of samples with |ρ − 1| > ε).

## Results (seed 0, 2026-11-28)

| env | budget | solved (avg100 ≥ target) | greedy eval, 20 episodes | wall |
|:---|:---|:---|:---|:---|
| CartPole-v1 | 100k | — (avg100 459 at the end) | 500 ± 0, 20/20 | 14 s |
| LunarLander-v3 | 1M | **at 492k steps** (avg100 271 at the end) | **281 ± 21, 20/20 ≥ 200** | 80 s |

For comparison, on LunarLander tuned A2C solves it at 2.08M steps (greedy 265), and DDQN got ≈ +219 greedy after
1000 episodes (n = 3). The KL stayed at 0.002–0.009 and the clipfrac at 2–10%, so the clip only
bit occasionally: most steps stayed inside the trust region on their own.

## Results, 48 seeds (`./train.jl <env>`, 2026-11-28)

Per-env settings from Optuna (`src/ppo.jl`, `PPO_ENV`), each confirmed against the defaults on the
same fresh seeds before adoption. One seed per hardware thread; the best seed is the checkpoint.

| env | budget | greedy mean ± std (50 episodes per seed) | worst seed | seeds solved | wall, all 48 |
|:---|:---|:---|:---|:---|:---|
| CartPole-v1 | 300k | 500.0 ± 0.0 | 500 | 48/48 | 78 s |
| LunarLander-v3 | 600k | 276.4 ± 11.7 | 220 | 48/48 | 121 s |
| Acrobot-v1 | 500k | −65.5 ± 1.6 | −70 | 48/48 | 138 s |
| MountainCar-v0 | 1M | −101.2 ± 14.8 | **−200** | 46/48 | 193 s |

MountainCar is the weak spot: 2 of 48 seeds never found the flag. The reward is −1 per step until
then, so a policy whose sampled actions never get there has nothing to learn from. When it works
it's the best of the three learners (−98); DDQN's ε-greedy is more reliable there (47/48, ± 2).

## Notes

The backend, environment (`../Project.toml`, `../.venv`), and threads notes are the same as `../actor_critic`'s README.
