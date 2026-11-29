"""Checks against plain NumPy references:  uv run --with pytest pytest -q tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from ddqn import CARTPOLE, LUNAR_LANDER, Learner  # noqa: E402
from ddqn.learner import QNet, huber, make_train_step  # noqa: E402


def test_numpy_forward_matches_flax():
    l = Learner.create(LUNAR_LANDER)
    s = np.random.default_rng(0).standard_normal((7, 8)).astype(np.float32)
    np.testing.assert_allclose(QNet.numpy_apply(jax.device_get(l.p), s), l.model.apply(l.p, s), atol=1e-5)


def test_torch_style_init():
    """U(±1/√fan_in) for weights and bias, as PyTorch's nn.Linear."""
    p = Learner.create(LUNAR_LANDER).p["params"]
    for name, fan_in in (("Dense_0", 8), ("Dense_1", 64)):
        for w in p[name]["Dense_0"].values():
            assert np.abs(w).max() <= 1 / np.sqrt(fan_in)


def test_huber():
    d = np.array([-50.0, -30.0, -1.0, 0.0, 2.0, 30.0, 45.0])
    ref = np.where(np.abs(d) <= 30, 0.5 * d**2, 30 * (np.abs(d) - 15))
    np.testing.assert_allclose(huber(d, 30.0), ref)
    g = jax.vmap(jax.grad(huber), (0, None))(d, 30.0)          # h′(δ) = clamp(δ, −κ, κ)
    np.testing.assert_allclose(g, np.clip(d, -30, 30))


def test_double_dqn_step():
    """Loss and gradient of one training step vs a NumPy Double DQN target + finite differences."""
    l = Learner.create(LUNAR_LANDER, seed=1)
    l.p_tgt = Learner.create(LUNAR_LANDER, seed=2).p            # θ⁻ ≠ θ, so PICK vs SCORE matters
    rng = np.random.default_rng(0)
    B = 32
    batch = (rng.standard_normal((B, 8)).astype(np.float32), rng.integers(0, 4, B).astype(np.int32),
             (50 * rng.standard_normal(B)).astype(np.float32), rng.standard_normal((B, 8)).astype(np.float32),
             (rng.random(B) < 0.3).astype(np.float32), np.full(B, 0.99**3, np.float32))
    s, a, r, s2, d, g = batch
    P, Pt = jax.device_get(l.p), jax.device_get(l.p_tgt)
    a_star = QNet.numpy_apply(P, s2).argmax(1)
    t = r + g * (1 - d) * QNet.numpy_apply(Pt, s2)[np.arange(B), a_star]

    def ref_loss(P):
        q = QNet.numpy_apply(P, s)[np.arange(B), a]
        e = np.abs(t - q); qq = np.minimum(e, 30.0)
        return np.mean(0.5 * qq**2 + 30.0 * (e - qq))

    # SGD with step 1 turns the update into −∇ℒ, so the train step exposes its gradient
    step = make_train_step(l.model, optax.sgd(1.0))
    p_new, _, L = step(l.p, l.p_tgt, optax.sgd(1.0).init(l.p), batch, 30.0)
    np.testing.assert_allclose(float(L), ref_loss(P), rtol=1e-4)
    grad = jax.tree.map(lambda a, b: a - b, P, jax.device_get(p_new))
    w = P["params"]["Dense_1"]["Dense_0"]["bias"]                # finite differences on the output bias
    for k in range(4):
        h = 1e-2
        Pp = jax.tree.map(np.copy, P); Pp["params"]["Dense_1"]["Dense_0"]["bias"] = w.astype(np.float64)
        Pm = jax.tree.map(np.copy, Pp)
        Pp["params"]["Dense_1"]["Dense_0"]["bias"][k] += h
        Pm["params"]["Dense_1"]["Dense_0"]["bias"][k] -= h
        fd = (ref_loss(Pp) - ref_loss(Pm)) / (2 * h)
        np.testing.assert_allclose(grad["params"]["Dense_1"]["Dense_0"]["bias"][k], fd, rtol=1e-3, atol=1e-3)


def _feed(l, rewards, terminated):
    """Feed one episode of scalar states s_t = t, return the buffer's transitions."""
    T = len(rewards)
    for t, r in enumerate(rewards):
        last = t == T - 1
        l.on_step(np.full(4, t, np.float32), t % 2, r, np.full(4, t + 1, np.float32),
                  last and terminated, last and not terminated)
    b = l.buffer
    return b.s[:b.n, 0], b.r[:b.n], b.s2[:b.n, 0], b.d[:b.n], b.g[:b.n]


def test_n_step_returns():
    γ, n = 0.9, 3
    rewards = [1.0, 2.0, 3.0, 4.0, 5.0]
    for terminated in (True, False):
        l = Learner.create(CARTPOLE, gamma=γ, n=n, warmup=10**9)
        s, R, s2, d, g = _feed(l, rewards, terminated)
        assert list(s) == [0, 1, 2, 3, 4]                       # every state stored once, in order
        for t in range(5):
            m = min(n, 5 - t)                                   # shorter at the episode's end
            np.testing.assert_allclose(R[t], sum(γ**k * rewards[t + k] for k in range(m)), rtol=1e-6)
            assert s2[t] == t + m
            np.testing.assert_allclose(g[t], γ**m, rtol=1e-6)
            assert d[t] == (terminated and t + m == 5)          # only flushed transitions see the end


def test_one_step_is_plain_q_learning():
    l = Learner.create(CARTPOLE, gamma=0.9, n=1, warmup=10**9)
    s, R, s2, d, g = _feed(l, [1.0, 2.0, 3.0], terminated=True)
    np.testing.assert_array_equal(R, [1, 2, 3]); np.testing.assert_array_equal(s2, s + 1)
    np.testing.assert_allclose(g, 0.9); np.testing.assert_array_equal(d, [0, 0, 1])


def test_checkpoint_roundtrip(tmp_path):
    from ddqn import load_learner, save_learner
    l = Learner.create(CARTPOLE, n=3, polyak=True)
    l.steps, l.returns, l.eps = 123, [1.0, 2.0], 0.4
    l2 = load_learner(save_learner(tmp_path / "x.pkl", l))
    assert (l2.envname, l2.n, l2.polyak, l2.eta, l2.steps, l2.returns, l2.eps) == \
           (CARTPOLE, 3, True, 1e-3, 123, [1.0, 2.0], 0.4)
    for a, b in zip(jax.tree.leaves(l.p), jax.tree.leaves(l2.p)):
        np.testing.assert_array_equal(a, b)
