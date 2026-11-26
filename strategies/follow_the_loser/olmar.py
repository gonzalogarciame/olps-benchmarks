from __future__ import annotations

import numpy as np

from strategies.base import Strategy
from strategies.simplex import project_to_simplex


class OLMAR(Strategy):
    def __init__(self, n_assets: int, eps: float = 10.0, w: int = 5):
        super().__init__(n_assets)
        # eps selected is much higher than any predicted return for a single day, so OLMAR updates every day
        self._eps = eps
        self._w = w

    def update(self, history: np.ndarray) -> np.ndarray:
        b = self.initial_portfolio()
        for t in range(len(history)):
            x_hat = self._predict(history[: t + 1])
            x_bar = x_hat.mean()
            denom = np.sum((x_hat - x_bar) ** 2)
            # how far the predicted return of b is below eps
            gap = self._eps - b @ x_hat
            # step size, zero if b already reaches eps
            lam = max(0.0, gap / denom) if denom > 0 else 0.0
            b = project_to_simplex(b + lam * (x_hat - x_bar))
        return b

    def _predict(self, relatives: np.ndarray) -> np.ndarray:
        tail = relatives[-(self._w - 1):][::-1]  # x_t, x_{t-1}, ..., most recent first
        x_hat = np.ones(self.n_assets)
        cumprod = np.ones(self.n_assets)
        for x in tail:
            cumprod = cumprod * x
            # 1 / cumprod is the price k days ago divided by today's price
            x_hat += 1.0 / cumprod
        return x_hat / self._w
