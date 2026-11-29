# Reinforcement learning in Julia: DDQN, A2C, PPO

Three model-free learners on four Gymnasium control problems, written in Julia (Lux + Zygote + Adam,
on the CPU) and driven through PyCall. Each is tuned per environment with Optuna and trained on 48
seeds in parallel.

| Project | Algorithm | Family |
|:---|:---|:---|
| [`ddqn/`](ddqn) | Double DQN: replay, target network, Huber loss, n-step returns | value-based, off-policy |
| [`actor_critic/`](actor_critic) | A2C: actor-critic policy gradient, one step per batch | policy gradient, on-policy |
| [`ppo/`](ppo) | PPO: A2C plus the importance ratio, the clip, and K epochs per batch | policy gradient, on-policy |
| [`common/`](common) | Shared: env table, plots, the policy-gradient core, Optuna tuning, multi-seed training | |

## Results

Each cell: **greedy mean over 48 seeds** (best seed), seeds solved, and the **median env steps to
solve** across seeds.

- *Greedy*: each seed's final policy flown with a = argmax π (or argmax Q, ε = 0) for 50 episodes.
- *Steps to solve*: env steps until that seed's 100-episode training average first reached the solved
  level. The training average includes exploration noise, so it lags the greedy score; it measures
  speed, consistently across learners.
- Solved levels: CartPole 475, Lunar Lander 200, Acrobot −100, MountainCar −110 (higher is better).

| env | PPO | A2C | DDQN |
|:---|:---|:---|:---|
| **CartPole-v1** | **500.0 (500)**, 48/48<br>124k steps | 494.9 (500), 47/48<br>122k steps | 490.0 (500), 45/48<br>**77k steps** |
| **LunarLander-v3** | **275.6 (285.1)**, 47/48<br>199k steps | 176.6 (275.3), 20/48<br>1,567k steps (32/48 ever solved) | 246.9 (283.0), 47/48<br>**129k steps** |
| **Acrobot-v1** | **−65.0 (−62.4)**, 48/48<br>34k steps | −82.4 (−77.5), 48/48<br>25k steps | −84.8 (−77.2), 48/48<br>**18k steps** |
| **MountainCar-v0** | −100.4 (−98.2), 46/48<br>237k steps | −200 (−200), 0/48<br>never solved | **−102.4 (−99.4), 47/48**<br>**58k steps** |

(48 seeds per cell, 2026-11-28. Per-seed tables: `<project>/runs/.../summary.txt`.)

**What it says:**

- **DDQN learns fastest everywhere,** in env steps: 1.5–4× fewer than PPO, about 12× fewer than
  A2C on Lunar Lander. Off-policy replay reuses every transition many times, while PPO and A2C use
  each sample for a few gradient steps and discard it.
- **PPO ends highest** on CartPole, Lunar Lander and Acrobot, and is the most consistent there
  (Acrobot ± 1.8 over 48 seeds).
- **MountainCar is about exploration.** Its reward is −1 per step until the flag, so a learner only
  gets a signal once some action sequence reaches it. DDQN's ε-greedy gets there on every seed; PPO
  (20 epochs per batch) does on most; A2C never does.
- **A2C is the weakest on Lunar Lander:** only 20/48 seeds score ≥ 200 greedy after 3M steps, and
  16 never reach a 200 training average. The tuned setting looked better (214) on 3 seeds than it
  is on 48 (177).
- **Every learner's best seed reaches about the same ceiling** (500 / ~285 / ~−63 / ~−98). These
  problems cap out; the learners differ in how fast and how reliably they get there.

Budgets per seed: PPO 300k / 600k / 500k / 1M env steps and A2C 200k / 3M / 500k / 1M (CartPole /
Lunar Lander / Acrobot / MountainCar); DDQN 1000 / 1000 / 500 / 1000 episodes. Settings are each
learner's per-env table: Optuna's where it beat the hand settings on the same fresh seeds, the hand
settings otherwise (see each project's README).

## Reproduce

Everything under `runs/`, `resources/*.png` and `runs_summary/` is regenerated, not committed.

```bash
uv sync                                                     # .venv: gymnasium[box2d], optuna, optuna-dashboard
PYTHON=$PWD/.venv/bin/python julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.build("PyCall")'
ppo/train.jl lunar_lander                # 48 seeds in parallel; best → ppo/runs/ppo_lunar_lander.jls
ppo/play.jl lunar_lander                 # watch it (needs an X display)
ppo/experiments/run_optuna.sh acrobot    # re-tune one env; ppo/experiments/optuna_dashboard.bash to watch
```

One environment for all of `dm/rl`: `Project.toml` / `Manifest.toml` (Julia) and `pyproject.toml` /
`.venv` (Python, the system python3.12; see `ddqn/README.md` for why). Every script activates it
itself and runs from any directory. Training uses one single-threaded process per seed, 48 seeds on
this 48-thread machine; see `common/seeds.jl` for why seeds rather than threads.
