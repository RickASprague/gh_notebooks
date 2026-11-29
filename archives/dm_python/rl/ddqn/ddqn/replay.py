"""Replay ring buffer on the host (NumPy). Row-major: one transition per ROW, so a batch is B × d,
the layout Flax's Dense expects."""

import numpy as np


class Replay:
    def __init__(self, capacity: int, d: int):
        self.s = np.zeros((capacity, d), np.float32)     # N × d   state
        self.a = np.zeros(capacity, np.int32)            # N       action, 0-based
        self.r = np.zeros(capacity, np.float32)          # N       reward (m-step return R)
        self.s2 = np.zeros((capacity, d), np.float32)    # N × d   next state s′
        self.d = np.zeros(capacity, np.float32)          # N       1 if terminated (no bootstrap), else 0
        self.g = np.zeros(capacity, np.float32)          # N       discount on the bootstrap, γᵐ (γ for 1-step)
        self.i = -1                                      # index of the last write
        self.n = 0                                       # number of valid entries, ≤ N

    @property
    def capacity(self) -> int:
        return len(self.a)

    def __len__(self) -> int:
        return self.n

    def push(self, s, a, r, s2, terminated, g):
        self.i = (self.i + 1) % self.capacity            # wrap: N → 0
        i = self.i
        self.s[i], self.a[i], self.r[i] = s, a, r
        self.s2[i], self.d[i], self.g[i] = s2, terminated, g
        self.n = min(self.n + 1, self.capacity)

    def sample(self, B: int, rng: np.random.Generator):
        """B transitions uniformly, with replacement: (s, a, r, s′, d, g)."""
        idx = rng.integers(0, self.n, B)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx], self.g[idx]
