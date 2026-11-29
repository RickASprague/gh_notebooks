# A2C (actor-critic) in Julia, on Lunar Lander & CartPole

The actor-critic policy gradient, one gradient step per batch. The same Gymnasium envs as
[`../ddqn`](../ddqn), driven from Julia via PyCall; networks in Lux, gradients from Zygote, Adam
from Optimisers, on the CPU.

This directory holds only the algorithm: [`src/a2c.jl`](src/a2c.jl), its policy term and update.
Everything it shares with [`../ppo`](../ppo) is in [`../common/pg.jl`](../common/pg.jl):

- **actor** π_θ(·|s) = softmax(MLP_θ(s)), **critic** V_φ(s), separate 64-64 tanh MLPs. The actor's
  last layer is scaled by 0.01, so π starts ≈ uniform.
- **rollout**: N envs, T steps each, with θ frozen. Stores s, a, r, d, log π_old(a|s), V(s), and
  V(s_T) to bootstrap the cut. A time-limit truncation adds γV(s′) to its reward (a timeout is
  not a failure).
- **advantages** (GAE, one backward sweep):
  δₜ = rₜ + γ(1 − dₜ)V(sₜ₊₁) − V(sₜ),  Âₜ = δₜ + γλ(1 − dₜ)Âₜ₊₁,  Rₜ = Âₜ + V(sₜ)
- **loss** = −L_π + c_v · mean((V_φ(s) − R)²) − c_e · mean(ℋ[π_θ(·|s)]),  c_v = 0.5, c_e = 0.01
- **one Adam step**: Zygote gradient, global-norm clip at 0.5.

A2C's part:

  L_π(θ) = mean(log π_θ(aᵢ|sᵢ) · Âᵢ),  one step on the whole batch.

Settings (tuned with Optuna, see *Tuning*): N·T = 8 envs × 5 steps = 40 transitions per step,
γ = 0.995, GAE λ = 0.91, η = 1.8·10⁻³ decaying linearly to 0, c_e = 0.0023, c_v = 0.5, gradient clip
5, no advantage normalization.

## Run

```bash
./train.jl lunar_lander            # 48 seeds in parallel (one per hardware thread), best → runs/a2c_lunar_lander.jls
./train.jl cartpole 100000         # explicit budget in env steps
./train.jl lunar_lander --seeds 1  # a single run (seed 0), with live progress
./play.jl lunar_lander             # fly 5 greedy episodes in a window (needs a valid DISPLAY)
./play.jl cartpole 10              # 10 episodes; or give any .jls checkpoint path
```

**Why 48 seeds rather than 48 threads:** one RL run is a sequential chain (env step → act → update) of
μs-sized links, so it can't use more than one core, and parallel env processes don't help (a
LunarLander step costs about as much as moving it between processes). Seeds are independent: 48 of them
take about the wall time of one run, the best checkpoint is kept, and the summary shows the spread
(mean ± std, min, seeds solved). Every seed's checkpoint and log stays in `runs/a2c_<env>/`. See
`../common/seeds.jl`.

The output is a progress line every 50k env steps (`avg100` = the mean return of the last 100
training episodes), a learning curve in the terminal and in `resources/a2c_<env>.png`, and a
20-episode greedy evaluation (a = argmax π).

## Results (seed 0, 2026-11-28)

| env | budget | solved (avg100 ≥ target) | greedy eval, 20 episodes | wall |
|:---|:---|:---|:---|:---|
| CartPole-v1 | 200k | at 148k steps | 500 ± 0, 20/20 | 13 s |
| LunarLander-v3 | 3M | at 2.08M steps (avg100 236 at the end) | **265 ± 22, 20/20 ≥ 200** | 149 s |

For comparison, [PPO](../ppo) solves Lunar Lander at 492k steps (greedy 281), about 4× fewer env
steps. The first, untuned A2C (16 × 8 batches, γ = 0.99, λ = 1, constant η = 7·10⁻⁴) got 18 ± 142
after 2M.

## Results, 48 seeds (`./train.jl <env>`, 2026-11-28)

| env | budget | greedy mean ± std (50 episodes per seed) | worst seed | seeds solved | wall, all 48 |
|:---|:---|:---|:---|:---|:---|
| CartPole-v1 | 200k | 494.9 ± 35.7 | 253 | 47/48 | 62 s |

MountainCar: A2C fails at any setting. Its Optuna study (48 trials) never left −200 except one trial
at −188: the reward is −1 per step until the flag, and A2C's sampled actions almost never reach it,
so there's no signal. PPO (tuned, 20 epochs per batch) and DDQN (ε-greedy, n-step) both solve it.

## Tuning (Optuna)

`experiments/tune.jl` holds the search space; the worker is `../../common/tune.jl`. `experiments/run_optuna.sh` starts 16 workers on a
shared study in `runs/optuna/a2c.db` (SQLite; nothing else coordinates them). Each worker loops:
TPE proposes 10 hyperparameters, the worker trains 3M steps and reports the 100-episode average every
250k, a median pruner stops trials that are behind after 1M, and the score is the greedy mean over
20 fixed-seed episodes.

```bash
experiments/run_optuna.sh 16 5                                   # 16 workers × 5 trials
experiments/optuna_dashboard.bash                                # live view: http://127.0.0.1:8090/dashboard/
experiments/tune.jl confirm 75 101                               # re-run trial #75 on seed 101
```

The study: 92 trials, 49 complete, 43 pruned. The top trials agree: 8 × 5 rollouts (many tiny
updates, not big batches), λ ≈ 0.90–0.93, η ≈ 1.7·10⁻³, no advantage normalization, a small entropy
bonus. One seed can be lucky, so the top 3 were re-run on 3 new seeds each (50-episode greedy evals):

| trial | seed 101 | seed 102 | seed 103 | mean |
|:---|:---|:---|:---|:---|
| #51, best single run (272), constant η | 255 | 256 | −15 (collapsed) | 165 |
| **#75, η decays to 0** (adopted) | 160 | 257 | 225 | **214** |
| #78 | 223 | 151 | 169 | 181 |

The decay is what made #75 robust: without it, late large steps can wreck a policy that had
already learned to land (#51, seed 103).

## Backend: plain Lux + Zygote on the CPU

The same call as DDQN (see its README): the networks are 8 → 64 → 64 → 4, so a forward pass is a few
μs of arithmetic and every call is dominated by fixed overhead. Reactant + Enzyme only compiles that
overhead away once a call does ≳ 5–10 MFLOP. An A2C step on 128 samples is ≈ 7 MFLOP, acting on 16
states far less, and the env (Box2D through PyCall) costs more than either. 2M env steps take 99 s.

## Notes

- **One environment for all of `dm/rl`**: Julia's `../Project.toml` and Python's `../.venv`. Every
  script activates `../Project.toml` itself and `cd`s to its own directory, so it runs from any cwd. PyCall's Python is global to the
  Julia depot and points at `../.venv`; setup is in DDQN's README.
- `train.jl` runs `julia -t 1` and sets BLAS to one thread (see DDQN's note on threads).
