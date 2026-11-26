from __future__ import annotations

import numpy as np

from strategies.base import Strategy


class Anticor(Strategy):
    def __init__(self, n_assets: int, w: int = 5):
        super().__init__(n_assets)
        # the book gives no value for w
        self._w = w

    def update(self, history: np.ndarray) -> np.ndarray:
        b = self.initial_portfolio()
        n = len(history)
        # the first transfer needs two full windows
        for t in range(2 * self._w, n + 1):
            window1 = history[t - 2 * self._w : t - self._w]
            window2 = history[t - self._w : t]
            b = self._transfer(b, window1, window2)
        return b

    def _transfer(self, b: np.ndarray, window1: np.ndarray, window2: np.ndarray) -> np.ndarray:
        lx1 = np.log(window1)
        lx2 = np.log(window2)
        mu1 = lx1.mean(axis=0)
        mu2 = lx2.mean(axis=0)
        sigma1 = lx1.std(axis=0, ddof=1)
        sigma2 = lx2.std(axis=0, ddof=1)

        mcov = (lx1 - mu1).T @ (lx2 - mu2) / (self._w - 1)
        denom = np.outer(sigma1, sigma2)
        # mcor(i, j) is the correlation between i in the old window and j in the recent one
        mcor = np.divide(mcov, denom, out=np.zeros_like(mcov), where=denom != 0)

        neg_auto = np.maximum(0.0, -np.diag(mcor))
        claim = mcor + neg_auto[:, None] + neg_auto[None, :]
        # only from an asset that did better recently to one that tends to copy it
        active = (mu2[:, None] >= mu2[None, :]) & (mcor > 0)
        np.fill_diagonal(active, False)
        claim = np.where(active, claim, 0.0)

        # each asset splits its weight among its claims, so b still adds up to one
        row_sums = claim.sum(axis=1)
        transfer = np.divide(
            claim * b[:, None], row_sums[:, None], out=np.zeros_like(claim), where=row_sums[:, None] != 0
        )
        return b - transfer.sum(axis=1) + transfer.sum(axis=0)
