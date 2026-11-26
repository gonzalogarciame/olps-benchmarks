from __future__ import annotations

import numpy as np

from strategies.base import Strategy
from strategies.simplex import project_to_simplex


class CWMR(Strategy):
    def __init__(self, n_assets: int, phi: float = 1.64, eps: float = 0.5):
        super().__init__(n_assets)
        self._phi = phi
        self._eps = eps

    def update(self, history: np.ndarray) -> np.ndarray:
        mu = self.initial_portfolio()
        # sigma2 is the diagonal of Sigma, one variance per asset
        sigma2 = np.full(self.n_assets, 1.0 / self.n_assets**2)
        for x_t in history:
            # mean and variance of the portfolio return under the Gaussian over b
            m = mu @ x_t
            v = sigma2 @ x_t**2
            w = sigma2 @ x_t
            # mean of x_t weighted by the variances
            x_bar = w / sigma2.sum()

            # a, b, c are the coefficients of the quadratic equation for lam
            a = 2 * self._phi * v**2 - 2 * self._phi * x_bar * v * w
            b = 2 * self._phi * self._eps * v - 2 * self._phi * v * m + v - x_bar * w
            c = self._eps - m - self._phi * v
            lam = self._solve_lambda(a, b, c)

            mu = mu - lam * sigma2 * (x_t - x_bar)
            sigma2 = 1.0 / (1.0 / sigma2 + 2 * lam * self._phi * x_t**2)

            mu = project_to_simplex(mu)
            # keeps the variances adding up to 1/m, to avoid numerical problems
            sigma2 = sigma2 / (self.n_assets * sigma2.sum())
        return mu

    @staticmethod
    def _solve_lambda(a: float, b: float, c: float) -> float:
        # no real root or a negative one means no update
        if a != 0:
            discriminant = b**2 - 4 * a * c
            if discriminant < 0:
                return 0.0
            sqrt_disc = np.sqrt(discriminant)
            roots = [(-b + sqrt_disc) / (2 * a), (-b - sqrt_disc) / (2 * a)]
            return max(max(roots), 0.0)
        if b != 0:
            return max(-c / b, 0.0)
        return 0.0
