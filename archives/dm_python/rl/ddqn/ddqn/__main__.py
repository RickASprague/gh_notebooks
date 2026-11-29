"""Command line:

    python -m ddqn train cartpole [--episodes 1000] [--set n=3 --set eta=1e-3]
    python -m ddqn infer cartpole [--episodes 100] [--no-render]
"""

import argparse
import ast

from . import PlotStyle, env_by_name, simple_infer, simple_train


def _kv(s):
    k, v = s.split("=", 1)
    try:
        return k, ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return k, v


def main():
    ap = argparse.ArgumentParser(prog="python -m ddqn")
    ap.add_argument("cmd", choices=["train", "infer"])
    ap.add_argument("env", help="lunar_lander | cartpole | acrobot | mountain_car")
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--path", help="checkpoint (default runs/<env>.pkl)")
    ap.add_argument("--set", type=_kv, action="append", default=[], metavar="KEY=VALUE",
                    help="Learner hyperparameter, e.g. n=3, eta=1e-3, polyak=True")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-plot", action="store_true", help="train: PNG only, no terminal plot")
    a = ap.parse_args()
    e = env_by_name(a.env)
    if a.cmd == "train":
        simple_train(e, episodes=a.episodes or 1000, path=a.path,
                     plots=PlotStyle.PNG if a.no_plot else PlotStyle.BOTH, **dict(a.set))
    else:
        simple_infer(e, path=a.path, episodes=a.episodes or 5, render=not a.no_render)


if __name__ == "__main__":
    main()
