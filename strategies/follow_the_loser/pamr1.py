from __future__ import annotations

from strategies.follow_the_loser.pamr import PAMR


class PAMR1(PAMR):
    def __init__(self, n_assets: int, eps: float = 0.5, C: float = 1.0):
        super().__init__(n_assets, eps)
        self._C = C

    # stops one extreme price relative from sending all the weight to one asset
    def _tau(self, loss: float, denom: float) -> float:
        return min(self._C, loss / denom) if denom > 0 else 0.0
