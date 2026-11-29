# DDQN: Double DQN (+ n-step, Huber, replay, target net) in JAX, on Lunar Lander & friends

Gymnasium's `LunarLander-v3` (discrete: 4 actions); the Q-function is a [Flax](https://flax.readthedocs.io)
network trained with `jax.value_and_grad` + [Optax](https://optax.readthedocs.io) Adam, the whole training
step compiled by `jax.jit`. Built up step by step, learning classic value-based RL toward DQN. The same
learner also runs `CartPole-v1`, `Acrobot-v1` and `MountainCar-v0` (see *Environments*).

## What's implemented

1. **Q backed by a neural network** — semi-gradient Q-learning.
   Q_θ(s, ·) : ℝ⁸ → ℝ⁴ (`Dense(8→64, tanh) → Dense(64→4)`, PyTorch-style init U(±1/√fan_in)).
   For a transition (s, a, r, s′, d):

   - target  t = r + γ (1 − d) maxₐ′ Q_θ(s′, a′) — a **constant** (`jax.lax.stop_gradient`)
   - loss    ℓ = ½ (t − Q_θ(s, a))², gradient −δ ∇_θ Q_θ(s, a) only through the prediction
   - d = `terminated`, **not** `terminated or truncated`: a time-limit truncation still bootstraps

2. **ε-greedy with annealing.** ε falls linearly ε₀ → ε_min over the first `eps_episodes` episodes
   (`Learner.anneal`), then stays at ε_min. Defaults 1 → 0.05 over 200 episodes.

3. **Experience replay.** Every transition goes into a fixed-capacity ring buffer (`Replay`, 50 000).
   After `warmup` (1000) transitions, every `train_every` (4) env steps: sample B = 256 uniformly,
   take one Adam step on

   ℒ = (1/B) Σᵢ ½ (tᵢ − Q_θ(sᵢ, aᵢ))²

   Q(sᵢ, aᵢ) is picked per row with `take_along_axis`. Valid because Q-learning is off-policy: the max
   in t doesn't care which (older, more random) policy produced the transition.

4. **Target network.** A frozen copy θ⁻ of the parameters builds the target; θ⁻ ← θ every
   `target_every` (C = 1000) env steps:

   t = r + γ (1 − d) maxₐ′ Q_θ⁻(s′, a′)

   Between syncs the labels are fixed, so each period is plain regression toward 𝒯Q_θ⁻ (one step of
   approximate value iteration) instead of chasing a target that moves with every gradient step.
   Pinning the target also makes the loss meaningful within a period:
   𝔼[(y − Q_θ)²] = 𝔼[(y − 𝒯Q_θ⁻)²] (label noise) + 𝔼[(𝒯Q_θ⁻ − Q_θ)²] (fit error).
   Acting still uses the current θ; only the TD target uses θ⁻. JAX arrays are immutable, so the
   "copy" is just `p_tgt = p`.

   **Polyak (soft) target**, `polyak=True`: instead of the hard copy, every env step
   θ⁻ ← τθ + (1 − τ)θ⁻, i.e. θ⁻ = τ Σₖ (1 − τ)ᵏ θₜ₋ₖ, an exponential moving average (low-pass filter)
   of θ. Mean lag ≈ 1/τ steps vs C/2 for the hard copy, so τ = 2/C matches it: default τ = 0.002 ↔
   C = 1000. Trade-off: no jumps at syncs, but the target is never exactly pinned (the clean
   label-noise + fit-error split above holds only approximately). DDPG / TD3 / SAC use it (τ ≈ 0.005).
   Code: `polyak`, a jitted `jax.tree.map` over both parameter trees. On LunarLander it is the most
   stable setting measured (see *Results*).

5. **Huber loss.** Per transition, with δ = t − Q_θ(s, a) and q = min(|δ|, κ):

   h(δ) = ½q² + κ(|δ| − q)  =  ½δ² for |δ| ≤ κ,  κ(|δ| − ½κ) beyond

   so the gradient −h′(δ) ∇_θ Q_θ(s, a) uses h′(δ) = clamp(δ, −κ, κ) instead of δ. Squared loss lets one
   large residual (a ±100 crash/landing reward, or a stale target right after a sync) dominate the
   batch; Huber caps each transition's pull at κ (a large κ such as `1e6` recovers squared loss; not `inf`,
   which gives ∞·0 = NaN). Near convergence (|δ| ≤ κ) it is still least squares.

   κ must match the reward scale. Atari's κ = 1 assumes rewards clipped to [−1, 1]; here |δ| ≫ 1, so
   κ = 1 is effectively L1 regression (fits the median, drops residual size), and it learns slowest of
   the settings measured. The default κ = 30 caps only the spikes; on LunarLander it did *not* beat
   plain squared loss (see *Results*), so the clipping isn't earning its keep at this reward scale.

6. **Double DQN.** The online network picks the next action, the target network scores it:

   a* = argmaxₐ′ Q_θ(s′, a′),   t = r + γ (1 − d) Q_θ⁻(s′, a*)

   A plain max over noisy estimates is biased up, 𝔼[maxₐ Q̂(s′,a)] ≥ maxₐ 𝔼[Q̂(s′,a)] (it picks the
   luckiest error), and bootstrapping propagates that bias backwards. The target network removes the
   *moving* label, not this. With pick and score from different networks, θ's luck in choosing a*
   isn't rewarded by θ⁻'s value of it. Code: one extra forward pass on s′ with θ inside the compiled
   step, `argmax(axis=1)`, then `take_along_axis` reads θ⁻ there.

7. **n-step lookahead** (`n`, default 10). Sum n real rewards, then bootstrap once, n steps later:

   t = Rₜ⁽ⁿ⁾ + γⁿ (1 − d) V(sₜ₊ₙ),   Rₜ⁽ⁿ⁾ = Σₖ₌₀ⁿ⁻¹ γᵏ rₜ₊ₖ,   V = the Double-DQN value above

   A landing's +100 reaches n states back per update instead of 1, and the (possibly wrong) Q is
   weighted by γⁿ instead of γ. The γᵏ inside R keep the fixed point at Q* (Q = 𝔼[Σ γᵏ r]).
   The price is a small off-policy bias: rₜ₊₁ … rₜ₊ₙ₋₁ came from the ε-greedy (possibly old) policy in
   the buffer, not the greedy one; small n keeps it small. One horizon n, no λ: TD(λ) instead averages
   all n with weights (1 − λ)λⁿ⁻¹ — a choice made for its O(1) recursion, which replay doesn't need.

   Code: `on_step` queues (s, a, r) in a `deque`; when n are queued, `_emit` stores the oldest as one
   transition (s₀, a₀, R, s′ = sₜ₊ₙ, d, g = γⁿ). At episode end every queued one is flushed with its
   shorter m: terminated → d = 1 (no bootstrap), truncated → d = 0 and g = γᵐ. Replay stores **g** per
   transition, so the training step just computes t = R + g(1 − d)V and never needs n. With n = 1,
   g = γ: plain 1-step (`tests/test_ddqn.py` checks both).

## Layout

| File | What |
|:---|:---|
| `ddqn/__init__.py` | top level: `create_learner(e)`, `simple_train(e)`, `simple_infer(e)` |
| `ddqn/__main__.py` | command line: `python -m ddqn train\|infer <env>` |
| `ddqn/envs.py` | `EnvName` enum, `SPECS` table, `get_env`, `outcome` |
| `ddqn/learner.py` | `QNet`, `huber`, `make_train_step` (the jitted step), `Learner`, `run_episode`, `train`, `infer` |
| `ddqn/replay.py` | `Replay` ring buffer on the host (NumPy): `push`, `sample` |
| `ddqn/checkpoint.py` | `save_learner` / `load_learner` (pickle of plain data, not the object) |
| `ddqn/plots.py` | learning curve: terminal (plotext) and PNG (matplotlib) |
| `tests/test_ddqn.py` | NumPy references: forward pass, init, Huber + h′, Double-DQN loss and gradient (finite differences), n-step returns, checkpoint round trip |
| `experiments/bench.py` | CPU benchmark behind *Backend* |
| `experiments/sweep.py` | one training run with greedy snapshots; `experiments/results/` holds the runs behind *Results* |
| `runs/<env>.pkl` | the trained learners behind *Results* |
| `pyproject.toml`, `uv.lock` | `jax` (CPU), `flax`, `optax`, `gymnasium[box2d]==1.3.0`, matplotlib, plotext, tqdm |

## Setup and run

```bash
uv sync
uv run python -m ddqn train lunar_lander               # 1000 episodes (~35 s), plot, → runs/lunar_lander.pkl
uv run python -m ddqn train cartpole --set n=3 --set eta=1e-3   # any Learner field via --set
uv run python -m ddqn infer lunar_lander               # load it and fly 5 greedy episodes in a window
uv run python -m ddqn infer lunar_lander --episodes 100 --no-render
uv run --with pytest pytest -q tests
```

Or interactively (`uv run ipython`):

```python
from ddqn import *
env, l = create_learner(LUNAR_LANDER)        # (Gymnasium env, fresh Learner); or CARTPOLE, …
train(l, env)                                # 1000 episodes, live progress bar
train(l, env, episodes=500, plots=True)      # more, + learning curve in the terminal
infer(l, env, episodes=100)                  # greedy evaluation (ε = 0, no learning), no window
w = get_env(l.envname, render=True); infer(l, w); w.close()   # 5 greedy episodes in the pygame window
simple_train(CARTPOLE)                       # train, plot → resources/cartpole.png, save → runs/cartpole.pkl
simple_infer(CARTPOLE)                       # load runs/cartpole.pkl and fly it in a window
```

Hyperparameters are `Learner` fields, passed through `create_learner(e, n=3, eta=1e-3, …)`
(per-env overrides live in `SPECS[e].hyper`):
`gamma, eps0, eps_min, eps_episodes, eta, capacity, batch, warmup, train_every, target_every, polyak, tau,
kappa, n, seed`. ASCII names in code; the math keeps γ, ε, η, τ, κ.

## Environments

`EnvName` picks the problem; everything env-specific is one row of `SPECS` in `ddqn/envs.py`. The DQN
code only sees the state size d and action count K, Q_θ : ℝᵈ → ℝᴷ.

| `EnvName` | Gymnasium | d | K | reward | success | solved | overrides |
|:---|:---|:---|:---|:---|:---|:---|:---|
| `LUNAR_LANDER` | `LunarLander-v3` | 8 | 4 | shaped, ±100 terminal | `landed` | 200 | — |
| `CARTPOLE` | `CartPole-v1` | 4 | 2 | +1 per step, cap 500 | `balanced` (reached the cap) | 475 | η = 10⁻³ |
| `ACROBOT` | `Acrobot-v1` | 6 | 3 | −1 per step, cap 500 | `swung_up` (tip cleared the bar) | −100 | η = 10⁻³ |
| `MOUNTAIN_CAR` | `MountainCar-v0` | 2 | 3 | −1 per step, cap 200 | `summit` (x ≥ 0.5) | −110 | — |

CartPole's success is a *truncation*: d = 0 there, so the target still bootstraps, which is right
(the pole was still up). Acrobot and MountainCar are the opposite: success is the *termination*
(d = 1, no bootstrap past the goal), and the cap is failure.

- **Acrobot**: obs = (cos θ₁, sin θ₁, cos θ₂, sin θ₂, θ̇₁, θ̇₂), torque −1 / 0 / +1 on the elbow.
  Underactuated, but −1 per step is dense enough for ε-greedy to find the goal.
- **MountainCar**: obs = (x, v), push left / none / right. **Sparse**: a random policy almost never
  reaches the flag, so every episode returns −200 and Q learns nothing useful until one succeeds.
  An exploration problem, not an approximation one: n-step returns push a success back n states per
  update. v ∈ [−0.07, 0.07] is ~15× smaller than x ∈ [−1.2, 0.6] and nothing normalizes it.

  The plain `Learner` defaults beat a "careful" setting (1000 episodes, 3 seeds, greedy = 100 episodes
  at the end):

  | settings | first success | successes | last-100 avg | greedy, 100 episodes |
  |:---|:---|:---|:---|:---|
  | η = 10⁻³, n = 3, ε over 400 episodes | ep 326 / 336 / 341 | 365 / 418 / 420 | −141.7 | 276/300, −140.2 |
  | defaults: η = 10⁻², n = 10, ε over 200 episodes | ep 98 / 104 / 115 | 865 / 857 / 855 | −123.7 | 300/300, **−109.1** (−122 / −101 / −104) |

  n = 10 vs 3 is the big one: in a sparse problem, how fast the terminal signal flows backward is
  everything. The faster ε decay also helps once that first success has propagated: a greedier
  policy keeps going back to the flag and fills the buffer with successful transitions. Two of three
  seeds clear the −110 bar greedily; seed 0 reaches the flag every time but slowly.

Adding an env = one `EnvName` member + one `SPECS` row + an `outcome` case. Checkpoints store the env
by name. Files are named after the env: `runs/<env>.pkl`, `resources/<env>.png`.

## Reading the output

- **G** is the return of an episode; Gymnasium calls LunarLander **solved** at an average return ≥ 200
  over 100 consecutive episodes (the dashed line on the plot). A clean landing scores ≈ +200 to +300.
- **success** = the episode ended `terminated` with final reward exactly +100 (came to rest).
  The terminal reward *replaces* the step reward: +100 rest, −100 body contact or |x| ≥ 1.
- **loss** is the mean batch loss. It is *not* a progress measure (the target moves with Q);
  watch the returns.
- Training returns include ε noise and ongoing learning. The honest number is a **greedy, frozen
  evaluation**: ε = 0, no updates, fresh seeds.

## Results

**Defaults, seed 0, 1000 episodes**, then 100 greedy episodes (`python -m ddqn infer <env> --episodes 100
--no-render`); checkpoints in `runs/`, curves in `resources/`:

| env | train successes | train avg, last 100 | greedy, 100 episodes | solved at | wall clock |
|:---|---:|---:|:---|---:|---:|
| LunarLander | 671 / 1000 | 262.9 | 99/100, **+275.6** | 200 | 34 s |
| CartPole | 743 / 1000 | 499.1 | 100/100, **500.0** | 475 | 26 s |
| Acrobot | 966 / 1000 | −98.4 | 99/100, **−90.1** | −100 | 14 s |
| MountainCar | 865 / 1000 | −138.7 | 100/100, −125.0 | −110 | 9 s |

**Settings compared on LunarLander** — 1000 episodes, 3 seeds; at episodes 800 / 900 / 1000 the learner
is frozen and flown greedily for 50 episodes (9 snapshots per row). "Solved at" is the first episode
where the 100-episode training average reaches 200. Each row changes one thing from the defaults
(n = 10, κ = 30, hard target C = 1000):

| setting | train avg, last 100 | greedy snapshots: mean (worst) | snapshots ≥ 200 | solved at |
|:---|---:|:---|:---:|:---|
| n = 1 (plain 1-step) | 211.7 | +200.5 (+122) | 5 / 9 | 453 / 501 / 320 |
| n = 3 | 244.1 | +226.1 (+181) | 7 / 9 | 502 / 412 / 419 |
| n = 5 | 256.8 | +239.4 (+151) | 8 / 9 | 380 / 412 / 306 |
| **defaults** (n = 10) | 241.8 | +221.5 (+126) | 6 / 9 | 328 / 271 / 317 |
| Huber κ = 1 | 195.5 | +205.1 (+159) | 5 / 9 | 451 / 313 / 347 |
| squared loss (κ = 10⁶) | 248.2 | +247.4 (+209) | 9 / 9 | 492 / 593 / 457 |
| Polyak target, τ = 0.002 | 258.8 | **+267.3 (+238)** | **9 / 9** | 429 / 294 / 353 |

- **Longer lookahead learns faster, shorter lookahead ends steadier.** n = 10 reaches the solved
  average first (≈ 300 episodes on average vs ≈ 425–445 for n ≤ 3) but its greedy snapshots swing the most (worst
  +126): more off-policy bias from n − 1 rewards collected by an older, more random policy. n = 5 is
  the better compromise on this env; n = 10 is the default because MountainCar needs it.
- **The Polyak target is the clear winner**: every snapshot of every seed ≥ +238, against a worst of
  +126 for the hard copy. Same mean lag (1/τ = 500 = C/2), much lower variance; the hard copy's
  periodic jumps are the likely cause (not measured directly).
- **Huber κ = 1 is worst** (L1 regression at this reward scale), and κ = 30 is not better than plain
  squared loss here: squared loss solves later but its greedy policies are steadier.
- Differences of 10–20 points in the means are within 3-seed noise; the worst-snapshot and ≥ 200
  columns separate the settings more reliably.

Reproduce: `uv run python experiments/sweep.py lunar_lander <label> <seed> [key=value …]`, e.g.
`… lunar_lander polyak 0 polyak=True`; each run writes `experiments/results/<env>/<label>-<seed>.json`.

## Backend: jit the training step, act in NumPy

Per env step, LunarLander, CPU, one training step (B = 256) every 4 env steps
(`uv run python experiments/bench.py`):

| | jitted action | **NumPy action (this code)** |
|:---|---:|---:|
| action (Q_θ(s, ·), one state), alone | 15.1 μs | **3.6 μs** |
| action, inside the loop | 35.7 μs | **18.5 μs** |
| `env.step` | 31.9 μs | 24.9 μs |
| `on_step` (store + ¼ training step) | 30.1 μs | 28.3 μs |
| one training step, alone | 103 μs | 105 μs |
| **env steps/s while learning** | 8 300 | **11 300** |

- **Every call is overhead.** An action is 8·64 + 64·4 = 768 multiply-adds and a training step
  ≈ 2 MFLOP: a few μs of arithmetic on one core. A jitted call costs tens of μs of dispatch whatever
  it computes, so the training step (one call: two target passes, Huber loss, reverse pass, Adam) is
  worth compiling, and a single state's action is not.
- **Acting runs in NumPy** on a host copy of θ (`QNet.numpy_apply`), fetched lazily after each
  training step. Inside the loop the action costs more than alone (≈ 18 vs 4 μs) because the first
  action after a training step waits for XLA, which runs that step asynchronously.
- **The crossover.** With a fixed per-call cost t₀ ≈ 100 μs, a call takes t ≈ t₀ + W/R for W FLOP at
  rate R; compilation and the GPU raise R but only pay once W/R ≳ t₀. Bigger nets or batches, several
  gradient steps per call, or vectorized envs (N states per action call) move DDQN past it, and then
  the GPU (`uv add "jax[cuda13]"`, `JAX_PLATFORMS=cuda`) too.

## Next (classic "max out Q with a NN", in order)

1. Dueling heads, prioritized replay, distributional (C51), noisy nets (the rest of Rainbow).

Plus: make Polyak the default and re-check n with it; bigger net (2×128 ReLU); anneal ε by steps;
keep the best greedy snapshot; measure the max-bias Double DQN removes (mean maxₐQ over buffered
states, with and without); several seeds per run via `jax.vmap` over the training step.

## Notes / gotchas

- **CPU on purpose.** `ddqn/__init__.py` sets `JAX_PLATFORMS=cpu` (unless already set): the net is tiny
  and the GPU would only add launch and transfer latency. Import `ddqn` before `jax` or set the variable
  yourself, otherwise JAX warns that no CUDA jaxlib is installed.
- **First call compiles** (~1 s); keep one session open (`ipython`, `%autoreload 2`) to iterate.
- **`train_batch` returns a JAX scalar**, not a float, so the host never waits on the step;
  `run_episode` averages them once per episode.
- **Checkpoints are pickles of plain data** (`runs/*.pkl`), not of the `Learner`: fields added later get
  their defaults on load. Only load files you made.
