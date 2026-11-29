"""One training run with greedy snapshots, for the README's result tables. From the ddqn directory:
    uv run python experiments/sweep.py <env> <label> <seed> [key=value ...]
Trains `episodes` episodes (ε annealed as in train()), and at each snapshot episode freezes the learner
and flies `greedy` episodes at ε = 0 on fresh seeds. Writes experiments/results/<env>/<label>-<seed>.json."""

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddqn import Learner, env_by_name, get_env, run_episode   # noqa: E402
from ddqn.envs import envfile, success   # noqa: E402

import numpy as np   # noqa: E402

env_name, label, seed, *kv = sys.argv[1:]
seed = int(seed)
kw = {k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in kv)}
episodes = kw.pop("episodes", 1000)
snapshots = kw.pop("snapshots", (800, 900, 1000))
greedy = kw.pop("greedy", 50)

e = env_by_name(env_name)
env = get_env(e)
l = Learner.create(e, seed=seed, **kw)
base = 1_000_000 * seed                      # disjoint env seeds per run seed

returns, successes, first_success, snaps = [], 0, None, {}
for k in range(1, episodes + 1):
    l.anneal(k)
    res = run_episode(env, l, seed=base + k)
    returns.append(res["G"])
    if success(res["outcome"]):
        successes += 1
        first_success = first_success or k
    if k in snapshots:
        eps, l.eps = l.eps, 0.0
        g = [run_episode(env, l, seed=base + 500_000 + j, learn=False) for j in range(greedy)]
        l.eps = eps
        snaps[k] = dict(mean=float(np.mean([r["G"] for r in g])),
                        successes=sum(success(r["outcome"]) for r in g))

avg100 = np.convolve(returns, np.ones(100) / 100, mode="valid")    # avg100[i] = mean(returns[i : i+100])
solved_at = next((i + 100 for i, a in enumerate(avg100) if a >= env.spec.reward_threshold), None) \
    if env.spec.reward_threshold is not None else None

out = Path(__file__).parent / "results" / envfile(e) / f"{label}-{seed}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dict(env=envfile(e), label=label, seed=seed, hyper=kw, successes=successes,
                               first_success=first_success, last100=float(np.mean(returns[-100:])),
                               solved_at=solved_at, snapshots=snaps), indent=1))
print(out.read_text())
