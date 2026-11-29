"""Plotting / reporting helpers, no RL logic. Terminal curve (plotext) and PNG (matplotlib)."""

from enum import Enum
from pathlib import Path

import numpy as np


class PlotStyle(Enum):
    NONE = 0
    TERMINAL = 1
    PNG = 2
    BOTH = 3


def as_style(x) -> PlotStyle:
    """bool still works for train(...; plots=True) (= TERMINAL)."""
    if isinstance(x, PlotStyle):
        return x
    return PlotStyle.TERMINAL if x else PlotStyle.NONE


def moving_avg(x, w):
    """Trailing moving average: avgᵢ = mean(x[max(0, i−w+1) : i+1])."""
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(0, i - w)
    return (c[i] - c[lo]) / (i - lo)


def yrange(returns, ylim):
    """Plot y-range: at least ylim, widened to the data."""
    return min(ylim[0], min(returns)), max(ylim[1], max(returns))


def terminal_curve(returns, window=50, solved=200, ylim=(-400, 320), title="Learning curve"):
    """Episode returns (dots) with a `window`-episode moving average (line) and the "solved" level."""
    import plotext as plt
    plt.clear_figure()
    x = list(range(1, len(returns) + 1))
    plt.scatter(x, list(returns), marker="dot", label="return")
    plt.plot(x, list(moving_avg(returns, window)), color="cyan", label=f"avg ({window})")
    plt.horizontal_line(solved, color="green")
    plt.ylim(*yrange(returns, ylim))
    plt.title(title)
    plt.xlabel("episode")
    plt.plotsize(90, 22)
    plt.show()


def save_curve(returns, path, window=50, solved=200, ylim=(-400, 320), title="Learning curve"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(returns)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=200)
    x = np.arange(1, n + 1)
    ax.scatter(x, returns, s=4, color="0.4", alpha=0.35, label="return")
    ax.plot(x, moving_avg(returns, window), color="dodgerblue", lw=2.5, label=f"avg ({window})")
    ax.axhline(solved, color="seagreen", ls="--", lw=2, label=f"solved ({solved})")
    ax.set(xlabel="episode", ylabel="return G", title=title, ylim=yrange(returns, ylim))
    ax.legend(loc="lower right")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def show_curve(returns, style, path, **kw):
    """Dispatch on the PlotStyle: terminal, PNG, both, or nothing. kw (solved, ylim, title) → both."""
    style = as_style(style)
    if len(returns) == 0:
        return
    if style in (PlotStyle.TERMINAL, PlotStyle.BOTH):
        terminal_curve(returns, **kw)
    if style in (PlotStyle.PNG, PlotStyle.BOTH):
        print("learning curve →", save_curve(returns, path, **kw))
