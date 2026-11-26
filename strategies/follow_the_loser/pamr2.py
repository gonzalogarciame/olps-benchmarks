from __future__ import annotations

from strategies.follow_the_loser.pamr import PAMR


class PAMR2(PAMR):
    def __init__(self, n_assets: int, eps: float = 0.5, C: float = 1.0):
        super().__init__(n_assets, eps)
        self._C = C

    # a larger denominator makes the step smaller instead of cutting it at C
    def _tau(self, loss: float, denom: float) -> float:
        return loss / (denom + 1.0 / (2 * self._C))
