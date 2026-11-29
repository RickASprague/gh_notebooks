"""DDQN CPU benchmark, run from the ddqn directory:
    uv run python experiments/bench.py
Times (1) one action, (2) one training step (B = 256), (3) one Gymnasium env.step, (4) env steps/s
while learning, and (5) the split of an env step inside the real loop. ~2 min."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddqn import LUNAR_LANDER, create_learner, run_episode   # noqa: E402  (first: sets JAX_PLATFORMS)

import jax           # noqa: E402
import numpy as np   # noqa: E402

env, l = create_learner(LUNAR_LANDER)
k = 0
while len(l.buffer) < 5_000:          # fill past warmup, compile the action and the training step
    k += 1
    run_episode(env, l, seed=k)


def per_call(f, n, reps=5):
    f()
    best = np.inf
    for _ in range(reps):
        t = time.perf_counter_ns()
        for _ in range(n):
            f()
        best = min(best, (time.perf_counter_ns() - t) / n / 1e3)
    return best                       # μs per call, best of reps


obs, _ = env.reset(seed=1)
obs = np.asarray(obs, np.float32)
l.eps = 0.0                           # always the network's action, never a random one
mu_act = per_call(lambda: l.action(obs), 20_000)
mu_train = per_call(lambda: jax.block_until_ready(l.train_batch()), 2_000)
env.reset(seed=2)


def env_step():
    _, _, te, tr, _ = env.step(np.random.randint(4))
    if te or tr:
        env.reset()


mu_env = per_call(env_step, 20_000)

# End-to-end: learning episodes for ≥ 60 s at ε = ε_min (the post-annealing regime), env steps per second.
l.eps = l.eps_min
steps, t0 = 0, time.time()
while time.time() - t0 < 60:
    k += 1
    steps += run_episode(env, l, seed=k)["steps"]
sps = steps / (time.time() - t0)

# Split of one env step in the real loop: action / env.step / on_step (store + ¼ training step).
ta = te = to = 0
n, t0 = 0, time.time()
while time.time() - t0 < 30:
    k += 1
    s, _ = env.reset(seed=k)
    s = np.asarray(s, np.float32)
    for t in range(1, 1001):
        t1 = time.perf_counter_ns(); a = l.action(s)
        t2 = time.perf_counter_ns(); s2, r, term, trunc, _ = env.step(a); s2 = np.asarray(s2, np.float32)
        t3 = time.perf_counter_ns(); l.on_step(s, a, r, s2, term, trunc or t == 1000)
        t4 = time.perf_counter_ns()
        ta += t2 - t1; te += t3 - t2; to += t4 - t3; n += 1
        s = s2
        if term or trunc:
            break
jax.block_until_ready(l.p)

print(f"action (greedy, one state)    {mu_act:7.1f} μs")
print(f"training step alone (B=256)   {mu_train:7.1f} μs")
print(f"env.step                      {mu_env:7.1f} μs")
print(f"in the loop: action {ta / n / 1e3:.1f} μs, env.step {te / n / 1e3:.1f} μs, on_step {to / n / 1e3:.1f} μs")
print(f"env steps/s while learning    {sps:7.0f}")
