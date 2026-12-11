"""Dependency-light Bayesian negative-binomial hierarchical model.

The implementation uses an adaptive random-walk Metropolis sampler so the
repository can run with only NumPy. It is deliberately transparent: this is a
small educational research project, not a replacement for Stan or PyMC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _gammaln(z: np.ndarray) -> np.ndarray:
    """Vectorised Lanczos approximation of log Gamma for positive z."""
    z = np.asarray(z, dtype=float)
    coeff = np.array([
        0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916214059, 12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6,
        1.5056327351493116e-7,
    ])
    x = np.full_like(z, coeff[0])
    zm1 = z - 1.0
    for i in range(1, len(coeff)):
        x += coeff[i] / (zm1 + i)
    t = zm1 + 7.5
    return 0.5 * math.log(2.0 * math.pi) + (zm1 + 0.5) * np.log(t) - t + np.log(x)


def nb_logpmf(y: np.ndarray, mu: np.ndarray, phi: float) -> np.ndarray:
    """NB2 log PMF with variance mu + mu^2 / phi."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    return (
        _gammaln(y + phi) - _gammaln(np.full_like(y, phi))
        - _gammaln(y + 1.0) + phi * (math.log(phi) - np.log(phi + mu))
        + y * (np.log(mu) - np.log(phi + mu))
    )


@dataclass
class Fit:
    draws: np.ndarray
    ward_names: list[str]
    year_center: float
    year_scale: float
    acceptance: np.ndarray
    rhat: np.ndarray

    @property
    def flat_draws(self) -> np.ndarray:
        return self.draws.reshape(-1, self.draws.shape[-1])


class HierarchicalNB:
    """Random-intercept NB model with a shared temporal trend.

    log(mu[w,t]) = alpha + beta*x[t] + centered_ward_effect[w]

    Ward effects have a learned Gaussian scale. Priors are weakly informative.
    """

    def __init__(self, ward_names: list[str], year_center: float, year_scale: float):
        self.ward_names = list(ward_names)
        self.n_wards = len(ward_names)
        self.year_center = float(year_center)
        self.year_scale = float(year_scale)

    def _log_posterior(self, theta, y, ward_idx, years):
        alpha, beta, log_sigma, log_phi = theta[:4]
        raw_u = theta[4:]
        sigma, phi = math.exp(log_sigma), math.exp(log_phi)
        u = raw_u - raw_u.mean()
        x = (years - self.year_center) / self.year_scale
        eta = np.clip(alpha + beta * x + u[ward_idx], -12.0, 14.0)
        mu = np.exp(eta)

        ll = nb_logpmf(y, mu, phi).sum()
        lp = -0.5 * ((alpha - math.log(100.0)) / 1.5) ** 2
        lp += -0.5 * (beta / 0.7) ** 2
        lp += -0.5 * ((log_sigma - math.log(0.7)) / 0.8) ** 2
        lp += -0.5 * ((log_phi - math.log(4.0)) / 1.0) ** 2
        lp += -0.5 * np.sum((raw_u / sigma) ** 2) - self.n_wards * log_sigma
        return float(ll + lp)

    def fit(self, y, ward_idx, years, *, chains=4, burn=2000, draws=4000,
            thin=4, seed=20230331):
        y = np.asarray(y, dtype=float)
        ward_idx = np.asarray(ward_idx, dtype=int)
        years = np.asarray(years, dtype=float)
        dim = 4 + self.n_wards
        if chains < 1 or burn < 0 or draws < 1 or thin < 1:
            raise ValueError("Invalid sampling configuration")
        kept = (draws + thin - 1) // thin
        all_draws = np.empty((chains, kept, dim))
        accepts = np.zeros(chains)

        for chain in range(chains):
            rng = np.random.default_rng(seed + chain * 1009)
            theta = np.zeros(dim)
            theta[0] = math.log(max(y.mean(), 1.0)) + rng.normal(0, 0.15)
            theta[1] = -0.3 + rng.normal(0, 0.1)
            theta[2] = math.log(0.7)
            theta[3] = math.log(4.0)
            ward_means = np.array([y[ward_idx == w].mean() for w in range(self.n_wards)])
            theta[4:] = np.log(np.maximum(ward_means, 0.5)) - theta[0]
            theta[4:] += rng.normal(0, 0.08, self.n_wards)
            theta[4:] -= theta[4:].mean()
            current = self._log_posterior(theta, y, ward_idx, years)
            step = np.r_[0.06, 0.045, 0.05, 0.06, np.full(self.n_wards, 0.09)]
            accepted = np.zeros(dim)
            batch_accepted = np.zeros(dim)
            out = 0
            total = burn + draws

            for iteration in range(total):
                # Metropolis-within-Gibbs mixes the ward effects much more
                # effectively than proposing all 28 parameters in one block.
                for j in rng.permutation(dim):
                    proposal = theta.copy()
                    proposal[j] += rng.normal() * step[j]
                    if j >= 4:
                        proposal[4:] -= proposal[4:].mean()
                    candidate = self._log_posterior(proposal, y, ward_idx, years)
                    if math.log(rng.random()) < candidate - current:
                        theta, current = proposal, candidate
                        accepted[j] += 1
                        batch_accepted[j] += 1
                if iteration < burn and (iteration + 1) % 100 == 0:
                    rate = batch_accepted / 100.0
                    step *= np.exp(np.clip(rate - 0.35, -0.18, 0.18))
                    batch_accepted[:] = 0
                if iteration >= burn and (iteration - burn) % thin == 0:
                    all_draws[chain, out] = theta
                    out += 1
            accepts[chain] = accepted.sum() / (total * dim)

        return Fit(all_draws, self.ward_names, self.year_center, self.year_scale,
                   accepts, split_rhat(all_draws))

    def mean_predictions(self, fit: Fit, ward_idx, years):
        d = fit.flat_draws
        raw_u = d[:, 4:]
        u = raw_u - raw_u.mean(axis=1, keepdims=True)
        x = (np.asarray(years) - self.year_center) / self.year_scale
        eta = d[:, 0, None] + d[:, 1, None] * x[None, :] + u[:, np.asarray(ward_idx)]
        return np.exp(np.clip(eta, -12.0, 14.0))

    def predictive_draws(self, fit: Fit, ward_idx, years, seed=991):
        rng = np.random.default_rng(seed)
        mu = self.mean_predictions(fit, ward_idx, years)
        phi = np.exp(fit.flat_draws[:, 3])[:, None]
        probability = phi / (phi + mu)
        return rng.negative_binomial(phi, probability)


def split_rhat(draws: np.ndarray) -> np.ndarray:
    """Classic split-Rhat diagnostic (rank-normalisation omitted)."""
    chains, samples, dim = draws.shape
    half = samples // 2
    split = np.concatenate([draws[:, :half], draws[:, -half:]], axis=0)
    n = split.shape[1]
    chain_means = split.mean(axis=1)
    within = split.var(axis=1, ddof=1).mean(axis=0)
    between = n * chain_means.var(axis=0, ddof=1)
    var_hat = ((n - 1) / n) * within + between / n
    return np.sqrt(var_hat / within)


def interval(x: np.ndarray, axis=0):
    return np.quantile(x, [0.025, 0.5, 0.975], axis=axis)
