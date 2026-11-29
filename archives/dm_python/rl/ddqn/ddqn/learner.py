"""Gymnasium envs learned with DQN in JAX: a Q-network, ε-greedy with annealing, experience replay, a
target network, Huber loss, Double DQN and n-step returns.
Which env: EnvName in envs.py (LUNAR_LANDER, CARTPOLE, ACROBOT, MOUNTAIN_CAR); the code here only sees d and K.

Split of work:
  host (Python / NumPy)   the env loop, ε-greedy coin flips, the n-step queue, the replay buffer, sampling,
                          and the greedy action: one state through 8→64→4 on a host copy of θ (QNet.numpy_apply)
  jax.jit                 the whole training step (both target passes, Huber loss, reverse pass, Adam),
                          and the Polyak blend

Flax Linen for the network, Optax for Adam, jax.value_and_grad for the gradient. Parameters are
immutable pytrees, so every update returns new trees.

Hyperparameter names are ASCII (gamma, eps0, tau, kappa, eta); the math in comments keeps the Greek.
"""

from collections import deque
from dataclasses import dataclass, field

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm import tqdm

from .envs import LUNAR_LANDER, EnvName, outcome, plot_path, spec, success
from .plots import show_curve
from .replay import Replay


# ---- the network ----

def _torch_uniform(fan_in):
    """U(−1/√fan_in, 1/√fan_in): PyTorch's Dense init, for weights and bias alike."""
    b = 1.0 / np.sqrt(fan_in)
    return lambda key, shape, dtype=jnp.float32: jax.random.uniform(key, shape, dtype, -b, b)


class Dense(nn.Module):
    """nn.Dense with PyTorch's default init (Flax's default is LeCun-normal weights, zero bias)."""
    fan_in: int
    features: int

    @nn.compact
    def __call__(self, x):
        init = _torch_uniform(self.fan_in)
        return nn.Dense(self.features, kernel_init=init, bias_init=init)(x)


class QNet(nn.Module):
    """Q_θ : ℝᵈ → ℝᴷ, one hidden layer of 64 tanh units."""
    obs: int
    actions: int
    hidden: int = 64

    @nn.compact
    def __call__(self, s):                       # s: (..., d) → (..., K)
        h = jnp.tanh(Dense(self.obs, self.hidden)(s))
        return Dense(self.hidden, self.actions)(h)

    @staticmethod
    def numpy_apply(p, s):
        """The same forward pass in NumPy on a host copy of θ, for acting on ONE state: 768 multiply-adds
        cost ~2 μs here vs ~15–35 μs of XLA dispatch for a jitted call. Must mirror __call__."""
        l0, l1 = (p["params"][f"Dense_{i}"]["Dense_0"] for i in range(2))
        h = np.tanh(s @ l0["kernel"] + l0["bias"])
        return h @ l1["kernel"] + l1["bias"]


def get_model(e: EnvName) -> QNet:
    return QNet(spec(e).obs, spec(e).actions)


# ---- the loss and the compiled training step ----

def huber(delta, kappa):
    """Huber loss of a residual δ, with q = min(|δ|, κ):
      h(δ) = ½q² + κ(|δ| − q)  =  ½δ² if |δ| ≤ κ,  κ(|δ| − ½κ) otherwise
      h′(δ) = clamp(δ, −κ, κ): the error signal is capped, so one big δ can't dominate the step."""
    a = jnp.abs(delta)
    q = jnp.minimum(a, kappa)
    return 0.5 * q**2 + kappa * (a - q)


def make_train_step(model: QNet, tx: optax.GradientTransformation):
    """One semi-gradient Q-learning step on a minibatch, Double DQN target, as ONE XLA program:
      a*ᵢ = argmaxₐ′ Q_θ(s′ᵢ, a′)                   (online θ PICKS the next action)
      tᵢ  = Rᵢ + gᵢ (1 − dᵢ) Q_θ⁻(s′ᵢ, a*ᵢ)          (frozen θ⁻ SCORES it; constant; gᵢ = γᵐ, γ for 1-step)
      ℒ   = (1/B) Σᵢ h(tᵢ − Q_θ(sᵢ, aᵢ))              (Huber; differentiated w.r.t. θ only)"""

    @jax.jit
    def train_step(p, p_tgt, opt_state, batch, kappa):
        s, a, r, s2, d, g = batch
        Qn_tgt = model.apply(p_tgt, s2)                              # Q_θ⁻(s′, ·), B × K: SCORE
        Qn = model.apply(p, s2)                                      # Q_θ(s′, ·),  B × K: PICK
        a_star = jnp.argmax(Qn, axis=1)
        Vn = jnp.take_along_axis(Qn_tgt, a_star[:, None], axis=1)[:, 0]   # θ⁻'s value of θ's choice
        t = jax.lax.stop_gradient(r + g * (1 - d) * Vn)             # tᵢ = Rᵢ + gᵢ(1 − dᵢ)Vnᵢ

        def loss(p):
            Q = model.apply(p, s)                                    # B × K
            Q_sa = jnp.take_along_axis(Q, a[:, None], axis=1)[:, 0]  # Q(sᵢ, aᵢ)
            return jnp.mean(huber(t - Q_sa, kappa))

        L, grad = jax.value_and_grad(loss)(p)
        updates, opt_state = tx.update(grad, opt_state, p)
        return optax.apply_updates(p, updates), opt_state, L

    return train_step


@jax.jit
def polyak(p_tgt, p, tau):
    """θ⁻ ← τθ + (1 − τ)θ⁻, leaf by leaf over both trees."""
    return jax.tree.map(lambda w_tgt, w: tau * w + (1 - tau) * w_tgt, p_tgt, p)


# ---- the learner ----

@dataclass(eq=False)
class Learner:
    """Fields are grouped by upgrade. Hyperparameters carry their defaults here; network parameters,
    buffer and optimiser state are built by Learner.create(env, ...)."""
    envname: EnvName = LUNAR_LANDER   # which problem: sets d, K (envs.py), outcome labels, plot
    gamma: float = 0.99               # γ

    # epsilon annealing
    eps0: float = 1.0                 # ε anneals linearly ε₀ → ε_min over the first eps_episodes episodes
    eps_min: float = 0.05
    eps_episodes: int = 200

    # replay
    capacity: int = 50_000            # replay buffer size
    batch: int = 256                  # B: transitions per gradient step
    warmup: int = 1_000               # no training until the buffer holds this many

    # DQN
    eta: float = 1e-2                 # η, Adam step size
    train_every: int = 4              # env steps per gradient step
    target_every: int = 1_000         # C: env steps between syncs θ⁻ ← θ (hard copy; ignored when polyak)
    polyak: bool = False              # True: soft target, θ⁻ ← τθ + (1 − τ)θ⁻ every env step, instead of the hard copy
    tau: float = 2e-3                 # τ, Polyak rate. Mean lag of θ⁻ ≈ 1/τ steps; hard copy's is C/2, so τ = 2/C matches

    # n-step returns
    n: int = 10                       # look n real rewards ahead before bootstrapping (1 = plain 1-step)

    # other
    kappa: float = 30.0               # κ, Huber threshold (large κ, e.g. 1e6 = plain squared loss)
    seed: int = 0                     # θ init (jax key) and the host RNG (ε coin flips, minibatch sampling)

    # state (not hyperparameters)
    eps: float = float("nan")         # ε-greedy: 1 = always random, 0 = always greedy (current value)
    steps: int = 0                    # env steps seen so far
    returns: list = field(default_factory=list)   # every training episode's return G, across train() calls
    p: dict | None = None                    # online parameters θ: trained, used to act
    p_tgt: dict | None = None                # target parameters θ⁻: used only for the TD target
    opt_state: tuple | None = None           # Adam's per-parameter moments (m, v), same tree shape as p

    HYPER = ("envname", "gamma", "eps0", "eps_min", "eps_episodes", "capacity", "batch", "warmup", "eta",
             "train_every", "target_every", "polyak", "tau", "n", "kappa", "seed")

    @classmethod
    def create(cls, envname: EnvName = LUNAR_LANDER, **kw) -> "Learner":
        """Fresh Learner for env e: the env's overrides (SPECS.hyper), then kw. Every keyword is a field."""
        return cls(envname=envname, **{**spec(envname).hyper, **kw})

    def __post_init__(self):
        if not 0 < self.gamma <= 1: raise ValueError("gamma must be in (0, 1]")
        if not 0 <= self.eps_min <= self.eps0 <= 1: raise ValueError("need 0 ≤ eps_min ≤ eps0 ≤ 1")
        if self.n < 1: raise ValueError("n must be ≥ 1")
        if not 0 < self.tau <= 1: raise ValueError("tau must be in (0, 1]")
        self.model = get_model(self.envname)
        self.K = spec(self.envname).actions
        self.tx = optax.adam(self.eta)
        if self.p is None:                                   # fresh (a checkpoint passes p, p_tgt, opt_state)
            self.p = self.model.init(jax.random.key(self.seed), jnp.zeros((1, spec(self.envname).obs)))
            self.p_tgt = self.p                              # immutable: sharing is a copy
            self.opt_state = self.tx.init(self.p)
        if np.isnan(self.eps):
            self.eps = self.eps0                             # annealing starts at ε₀
        self.rng = np.random.default_rng(self.seed)
        self.buffer = Replay(self.capacity, spec(self.envname).obs)
        self.queue = deque()                                 # last ≤ n (s, a, r) of this episode, oldest first
        self._train_step = make_train_step(self.model, self.tx)
        self._p_host = None                                  # host (NumPy) copy of θ for action(), refreshed lazily

    def __repr__(self):
        nparams = sum(x.size for x in jax.tree.leaves(self.p))
        return f"Learner({self.envname.name}, γ={self.gamma}, ε={self.eps:.3f}, {nparams} params)"

    def anneal(self, k: int):
        """Set ε for episode k (1-based): linear ε₀ → ε_min over eps_episodes, then flat at ε_min."""
        self.eps = max(self.eps_min, self.eps0 - (self.eps0 - self.eps_min) * (k - 1) / self.eps_episodes)

    def action(self, obs) -> int:
        """ε-greedy on Q_θ(s, ·). Plain forward pass with θ: nothing here is differentiated."""
        if self.rng.random() < self.eps:
            return int(self.rng.integers(self.K))            # uniform over K
        if self._p_host is None:                             # θ changed since the last greedy action
            self._p_host = jax.device_get(self.p)
        return int(np.argmax(QNet.numpy_apply(self._p_host, obs)))

    # -- n-step bookkeeping --

    def _emit(self, s2, terminated):
        """Pop the oldest queued (s₀, a₀) and store it as an m-step transition, m = len(queue):
          R = Σₖ₌₀ᵐ⁻¹ γᵏ rₖ,   bootstrap from s′ with g = γᵐ   (d = terminated: no bootstrap at all)"""
        q, m = self.queue, len(self.queue)
        R = sum(self.gamma**k * q[k][2] for k in range(m))
        s, a, _ = q.popleft()
        self.buffer.push(s, a, R, s2, terminated, self.gamma**m)

    def on_step(self, obs, a, r, obs2, terminated, truncated) -> float:
        """Queue (s, a, r). Once n are queued the oldest is complete (n real rewards + the state n steps
        later) and goes to the buffer. At episode end every queued one is flushed with its shorter m:
          terminated: d = 1, no bootstrap      truncated (time limit): d = 0, bootstrap from s′ with γᵐ
        Then every train_every steps (after warmup) take one batch step.
        Returns the batch loss ℒ if a step was taken, else NaN."""
        self.queue.append((obs, a, float(r)))
        if terminated or truncated:
            while self.queue:
                self._emit(obs2, terminated)
        elif len(self.queue) == self.n:
            self._emit(obs2, False)
        self.steps += 1
        self.update_target()
        if len(self.buffer) < self.warmup or self.steps % self.train_every != 0:
            return float("nan")
        return self.train_batch()

    def update_target(self):
        """Target network θ⁻, one of two ways:
          hard:   every C = target_every env steps, θ⁻ ← θ        (sample-and-hold: flat, then a jump)
          polyak: every env step, θ⁻ ← τθ + (1 − τ)θ⁻              (EMA: θ⁻ = τ Σₖ (1 − τ)ᵏ θₜ₋ₖ, creeps)"""
        if self.polyak:
            self.p_tgt = polyak(self.p_tgt, self.p, self.tau)
        elif self.steps % self.target_every == 0:
            self.p_tgt = self.p                              # immutable arrays: no deepcopy needed

    def train_batch(self) -> float:
        batch = self.buffer.sample(self.batch, self.rng)
        self.p, self.opt_state, L = self._train_step(self.p, self.p_tgt, self.opt_state, batch, self.kappa)
        self._p_host = None
        return L                                             # a jax scalar: float() it only when read


# ---- the loop ----

def run_episode(env, learner: Learner, seed=None, max_steps=1000, learn=True):
    """One episode. learn=False: act only (no buffer, no gradient steps), e.g. for evaluation."""
    obs, _ = env.reset(seed=seed)
    obs = np.asarray(obs, np.float32)
    G, losses = 0.0, []                      # return; batch losses of this episode's gradient steps
    for t in range(1, max_steps + 1):
        a = learner.action(obs)
        obs2, r, terminated, truncated, _ = env.step(a)
        obs2 = np.asarray(obs2, np.float32)
        timeout = truncated or t == max_steps                 # our own cap ends the episode too
        if learn:
            L = learner.on_step(obs, a, r, obs2, terminated, timeout)
            if not (isinstance(L, float) and np.isnan(L)):
                losses.append(L)
        G += float(r)
        obs = obs2
        if terminated or truncated:
            return dict(G=G, steps=t, loss=_mean(losses),
                        outcome=outcome(learner.envname, r, terminated, truncated))
    return dict(G=G, steps=max_steps, loss=_mean(losses), outcome="timeout")


def _mean(losses):
    return float(jnp.mean(jnp.stack(losses))) if losses else 0.0    # one device sync per episode


def train(learner: Learner, env, episodes=1000, seed=0, plots=False, path=None) -> Learner:
    """plots: a PlotStyle (NONE, TERMINAL, PNG, BOTH) or bool (True = TERMINAL).
    PNG / BOTH write to `path` (default resources/<env>.png)."""
    successes, returns = 0, []
    bar = tqdm(range(1, episodes + 1), desc="training", dynamic_ncols=True)
    for k in bar:
        learner.anneal(k)
        res = run_episode(env, learner, seed=seed + k)
        successes += success(res["outcome"])
        returns.append(res["G"])
        learner.returns.append(res["G"])                      # lifetime history (saved with the learner)
        bar.set_postfix(G=f"{res['G']:.1f}", steps=res["steps"], avg100=f"{np.mean(returns[-100:]):.1f}",
                        loss=f"{res['loss']:.3f}", eps=f"{learner.eps:.3f}", success=successes)
    bar.close()
    print(f"success {successes}/{len(returns)},  avg return of last 100: {np.mean(returns[-100:]):.1f}")
    sp = spec(learner.envname)
    show_curve(returns, plots, path or plot_path(learner.envname),
               solved=sp.solved, ylim=sp.ylim, title=f"{sp.id} DQN learning curve")
    return learner


def infer(learner: Learner, env, episodes=5, seed=100_000, verbose=True):
    """Run a trained learner greedily (ε = 0, no learning) on fresh seeds; ε is restored afterwards."""
    eps, learner.eps = learner.eps, 0.0
    returns, successes = [], 0
    try:
        for k in range(1, episodes + 1):
            res = run_episode(env, learner, seed=seed + k, learn=False)
            successes += success(res["outcome"])
            returns.append(res["G"])
            if verbose:
                print(f"episode {k}: return {res['G']:.1f}, steps {res['steps']}, {res['outcome']}")
    finally:
        learner.eps = eps
    print(f"greedy: success {successes}/{episodes},  avg return {np.mean(returns):.1f}")
    return returns
