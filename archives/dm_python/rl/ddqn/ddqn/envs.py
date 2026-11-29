"""Which Gymnasium problem a learner solves. Everything env-specific lives in SPECS; the DQN code
reads only the state size d and action count K from here (Q_θ : ℝᵈ → ℝᴷ).

  LUNAR_LANDER  LunarLander-v3  d = 8, K = 4   r ∈ ~[−100, 100] per step, solved at 200
  CARTPOLE      CartPole-v1     d = 4, K = 2   r = +1 per step, capped at 500, solved at 475
  ACROBOT       Acrobot-v1      d = 6, K = 3   r = −1 per step until the tip clears the bar, capped at 500, solved at −100
  MOUNTAIN_CAR  MountainCar-v0  d = 2, K = 3   r = −1 per step until x ≥ 0.5, capped at 200, solved at −110

Acrobot obs: cos θ₁, sin θ₁, cos θ₂, sin θ₂, θ̇₁, θ̇₂; actions: torque −1 / 0 / +1 on the elbow.
MountainCar obs: x ∈ [−1.2, 0.6], v ∈ [−0.07, 0.07]; actions: push left / none / right.
  Sparse: a random policy almost never reaches the flag, so every episode is −200 until one does.
  This is an exploration problem, not an approximation one. The default n = 10 carries the first
  success back 10 states per update; that, not a slower ε decay, is what gets it going.
  Note v is ~15× smaller than x and nothing normalizes it.

Checkpoints store the env by NAME, so members can be added anywhere.
"""

from dataclasses import dataclass, field
from enum import Enum

import gymnasium as gym


class EnvName(Enum):
    LUNAR_LANDER = "LunarLander-v3"
    CARTPOLE = "CartPole-v1"
    ACROBOT = "Acrobot-v1"
    MOUNTAIN_CAR = "MountainCar-v0"


LUNAR_LANDER, CARTPOLE, ACROBOT, MOUNTAIN_CAR = EnvName


@dataclass(frozen=True)
class Spec:
    id: str                          # Gymnasium id
    obs: int                         # d
    actions: int                     # K
    solved: float                    # "solved" level of the 100-episode average (dashed line on the plot)
    ylim: tuple[float, float]        # plot's minimum y-range, widened to the data
    hyper: dict = field(default_factory=dict)   # Learner keywords overriding the defaults for this env


SPECS = {
    LUNAR_LANDER: Spec("LunarLander-v3", 8, 4, 200, (-400, 320)),
    CARTPOLE:     Spec("CartPole-v1", 4, 2, 475, (0, 520), dict(eta=1e-3)),
    ACROBOT:      Spec("Acrobot-v1", 6, 3, -100, (-520, 0), dict(eta=1e-3)),
    # defaults beat slower learning: see README, Environments
    MOUNTAIN_CAR: Spec("MountainCar-v0", 2, 3, -110, (-210, 0)),
}


def spec(e: EnvName) -> Spec:
    return SPECS[e]


def env_by_name(name: str) -> EnvName:
    """'cartpole', 'CARTPOLE' or 'CartPole-v1' → CARTPOLE."""
    for e in EnvName:
        if name.lower() in (e.name.lower(), e.value.lower(), envfile(e)):
            return e
    raise ValueError(f"unknown env {name!r}; one of {[envfile(e) for e in EnvName]}")


# Files are named after the env: LUNAR_LANDER → runs/lunar_lander.pkl, resources/lunar_lander.png
def envfile(e: EnvName) -> str:
    return e.name.lower()


def learner_path(e: EnvName) -> str:
    return f"runs/{envfile(e)}.pkl"


def plot_path(e: EnvName) -> str:
    return f"resources/{envfile(e)}.png"


def get_env(e: EnvName, render: bool = False) -> gym.Env:
    env = gym.make(spec(e).id, render_mode="human" if render else None)
    dims = (env.observation_space.shape[0], int(env.action_space.n))
    want = (spec(e).obs, spec(e).actions)
    if dims != want:
        raise RuntimeError(f"{spec(e).id}: gym says (d, K) = {dims}, SPECS says {want}")
    return env


def outcome(e: EnvName, r: float, terminated: bool, truncated: bool) -> str:
    """How an episode ended. LunarLander: the terminal reward replaces the step reward (+100 came to
    rest, −100 body hit / out of bounds). CartPole: terminated = pole fell or cart left the track;
    truncated = survived the 500-step cap, which is the goal. Acrobot / MountainCar: terminated =
    reached the goal (the only way out early); truncated = ran out the clock."""
    if e == CARTPOLE:
        return "balanced" if truncated else "fell"
    if e == ACROBOT:
        return "swung_up" if terminated else "timeout"
    if e == MOUNTAIN_CAR:
        return "summit" if terminated else "timeout"
    return "timeout" if truncated else ("landed" if r == 100 else "crashed")


def success(o: str) -> bool:
    return o in ("landed", "balanced", "swung_up", "summit")
