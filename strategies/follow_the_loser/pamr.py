from __future__ import annotations

import numpy as np

from strategies.base import Strategy
from strategies.simplex import project_to_simplex


class PAMR(Strategy):
    def __init__(self, n_assets: int, eps: float = 0.5):
        super().__init__(n_assets)
        self._eps = eps

    def update(self, history: np.ndarray) -> np.ndarray:
        b = self.initial_portfolio()
        for x_t in history:
            x_bar = x_t.mean()
            loss = max(0.0, b @ x_t - self._eps)
            # scales the step
            denom = np.sum((x_t - x_bar) ** 2)
            tau = self._tau(loss, denom)
            b = project_to_simplex(b - tau * (x_t - x_bar))
        return b

    # PAMR1 and PAMR2 only change this step
    def _tau(self, loss: float, denom: float) -> float:
        return loss / denom if denom > 0 else 0.0
