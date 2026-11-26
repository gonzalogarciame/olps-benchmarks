from __future__ import annotations

import numpy as np

from strategies.base import Strategy
from strategies.simplex import project_to_simplex


class OLMAR2(Strategy):
    def __init__(self, n_assets: int, eps: float = 10.0, alpha: float = 0.5):
        super().__init__(n_assets)
        self._eps = eps
        # the book gives no value for alpha
        self._alpha = alpha

    def update(self, history: np.ndarray) -> np.ndarray:
        b = self.initial_portfolio()
        x_hat = np.ones(self.n_assets)
        for x_t in history:
            # the exponential moving average, updated from the previous prediction
            x_hat = self._alpha + (1 - self._alpha) * x_hat / x_t
            x_bar = x_hat.mean()
            denom = np.sum((x_hat - x_bar) ** 2)
            # how far the predicted return of b is below eps
            gap = self._eps - b @ x_hat
            # step size, zero if b already reaches eps
            lam = max(0.0, gap / denom) if denom > 0 else 0.0
            b = project_to_simplex(b + lam * (x_hat - x_bar))
        return b
