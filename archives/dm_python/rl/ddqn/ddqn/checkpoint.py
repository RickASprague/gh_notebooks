"""Save / load a trained Learner with pickle.

We don't pickle the Learner object itself (it holds jitted functions and, if its fields change, an old
file would no longer match). Instead we store plain data and rebuild through Learner(...), which
re-applies defaults for any field added later:

  hyper                       envname (by name) + every hyperparameter field (gamma, eps0, n, tau, …)
  p, p_tgt, opt_state         pytrees of NumPy arrays (jax.device_get)
  eps, steps, returns         training progress

The replay buffer is NOT saved (≈ 3 MB of stale transitions): a loaded learner starts with an empty
buffer and refills it, past `warmup`, if you keep training. Inference doesn't need it.
"""

import pickle
from pathlib import Path

import jax

from .envs import EnvName
from .learner import Learner


def save_learner(path, l: Learner):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    hyper = {f: getattr(l, f) for f in Learner.HYPER}
    hyper["envname"] = l.envname.name
    state = jax.device_get(dict(p=l.p, p_tgt=l.p_tgt, opt_state=l.opt_state))
    with open(path, "wb") as f:
        pickle.dump(dict(hyper=hyper, **state, eps=l.eps, steps=l.steps, returns=list(l.returns)), f)
    return path


def load_learner(path) -> Learner:
    with open(path, "rb") as f:
        s = pickle.load(f)
    hyper = dict(s["hyper"], envname=EnvName[s["hyper"]["envname"]])
    hyper = {k: v for k, v in hyper.items() if k in Learner.HYPER}   # drop fields removed since
    return Learner(**hyper, p=s["p"], p_tgt=s["p_tgt"], opt_state=s["opt_state"],
                   eps=s["eps"], steps=s["steps"], returns=s["returns"])
