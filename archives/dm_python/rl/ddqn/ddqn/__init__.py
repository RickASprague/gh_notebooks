"""DDQN in JAX: top level.

    from ddqn import *
    env, l = create_learner(CARTPOLE); train(l, env)
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")    # tiny net: CPU beats the GPU (see README, Backend)

from .checkpoint import load_learner, save_learner                                 # noqa: E402
from .envs import (ACROBOT, CARTPOLE, LUNAR_LANDER, MOUNTAIN_CAR, SPECS, EnvName,   # noqa: E402
                   env_by_name, get_env, learner_path, plot_path, spec)
from .learner import Learner, get_model, infer, run_episode, train                  # noqa: E402
from .plots import PlotStyle                                                        # noqa: E402

__all__ = ["ACROBOT", "CARTPOLE", "LUNAR_LANDER", "MOUNTAIN_CAR", "SPECS", "EnvName", "Learner",
           "PlotStyle", "create_learner", "env_by_name", "get_env", "get_model", "infer", "learner_path",
           "load_learner", "plot_path", "run_episode", "save_learner", "simple_infer", "simple_train",
           "spec", "train"]


def create_learner(e: EnvName, render=False, **kw):
    """(env, learner) for e, e.g.  env, l = create_learner(CARTPOLE); train(l, env)"""
    return get_env(e, render=render), Learner.create(e, **kw)


def simple_train(e: EnvName = LUNAR_LANDER, episodes=1000, plots=PlotStyle.BOTH, path=None, **kw):
    """Train from scratch, plot (terminal + resources/<env>.png), save the learner to runs/<env>.pkl."""
    path = path or learner_path(e)
    env, learner = create_learner(e, **kw)
    try:
        train(learner, env, episodes=episodes, plots=plots)
    finally:
        env.close()
        save_learner(path, learner)          # saved even if interrupted (Ctrl-C) mid-training
        print("learner →", path)
    return learner


def simple_infer(e: EnvName = LUNAR_LANDER, path=None, episodes=5, render=True):
    """Load a saved learner and just fly it: greedy (ε = 0), no learning, rendered in a window."""
    learner = load_learner(path or learner_path(e))
    env = get_env(learner.envname, render=render)
    try:
        infer(learner, env, episodes=episodes)
    finally:
        env.close()
    return learner
