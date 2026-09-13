"""Corrected SIR, SEIR and Ross--Macdonald models plus lightweight estimators.

The models are used for controlled parameter-recovery experiments. This is
important for preserving the thesis concepts without pretending that annual
facility-registration counts identify every biological parameter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def rk4(rhs, y0, t, params):
    y = np.empty((len(t), len(y0)), dtype=float)
    y[0] = y0
    for i in range(len(t) - 1):
        h = t[i + 1] - t[i]
        k1 = rhs(t[i], y[i], params)
        k2 = rhs(t[i] + h / 2, y[i] + h * k1 / 2, params)
        k3 = rhs(t[i] + h / 2, y[i] + h * k2 / 2, params)
        k4 = rhs(t[i] + h, y[i] + h * k3, params)
        y[i + 1] = np.maximum(y[i] + h * (k1 + 2*k2 + 2*k3 + k4) / 6, 1e-12)
    return y


def sir_rhs(_t, y, p):
    s, i, r = y
    n = s + i + r
    force = p["beta"] * s * i / n
    return np.array([-force, force - p["gamma"] * i, p["gamma"] * i])


def seir_rhs(_t, y, p):
    s, e, i, r = y
    n = s + e + i + r
    force = p["beta"] * s * i / n
    return np.array([-force, force - p["sigma"] * e,
                     p["sigma"] * e - p["gamma"] * i, p["gamma"] * i])


def ross_macdonald_rhs(_t, y, p):
    """Frequency-dependent human-vector model.

    Human states are S,I,R as fractions; mosquito states are S_v,I_v as
    fractions. Parameters are biting rate a, transmission probabilities b/c,
    human recovery r and mosquito mortality mu.
    """
    sh, ih, rh, sv, iv = y
    a, b, c = p["a"], p["b"], p["c"]
    human_force = p["a"] * p["b"] * iv
    vector_force = p["a"] * p["c"] * ih
    return np.array([
        -human_force * sh, human_force * sh - p["r"] * ih, p["r"] * ih,
        p["mu"] * (1 - sv) - vector_force * sv,
        vector_force * sv - p["mu"] * iv,
    ])


def simulate(model, params, t, y0, noise="none", seed=1):
    rhs = {"sir": sir_rhs, "seir": seir_rhs, "ross_macdonald": ross_macdonald_rhs}[model]
    latent = rk4(rhs, np.asarray(y0, float), np.asarray(t, float), params)
    rng = np.random.default_rng(seed)
    if noise == "none":
        return latent
    if model == "sir":
        incidence = np.maximum(0, -(latent[1:, 0] - latent[:-1, 0]))
    elif model == "seir":
        incidence = np.maximum(0, -(latent[1:, 0] - latent[:-1, 0]))
    else:
        incidence = np.maximum(0, latent[1:, 1] - latent[:-1, 1] + params["r"] * latent[:-1, 1])
    if noise == "poisson":
        return latent, rng.poisson(np.maximum(incidence, 1e-8))
    raise ValueError("noise must be none or poisson")


def r0(model, p):
    if model == "sir":
        return p["beta"] / p["gamma"]
    if model == "seir":
        return p["beta"] / p["gamma"]
    if model == "ross_macdonald":
        return math.sqrt((p["m"] * p["a"]**2 * p["b"] * p["c"])
                         / (p["r"] * p["mu"]))
    raise ValueError(model)


@dataclass
class ModelSpec:
    """Small compatibility layer for reproducible compartment checks."""
    name: str
    truth: dict
    y0: np.ndarray
    rhs_name: str

    def expected(self, params):
        t = np.linspace(0.0, 60.0, 121)
        rhs = {"sir": sir_rhs, "seir": seir_rhs,
               "ross_macdonald": ross_macdonald_rhs}[self.rhs_name]
        return t, rk4(rhs, self.y0, t, params)

    def r0(self, params):
        return r0(self.rhs_name, params)


SPECS = [
    ModelSpec("SIR", {"beta": .3, "gamma": .1}, np.array([.999, .001, 0.0]), "sir"),
    ModelSpec("SEIR", {"beta": .48, "sigma": .2, "gamma": .1}, np.array([.998, .001, .001, 0.0]), "seir"),
    ModelSpec("Ross-Macdonald", {"a": .4, "b": .7, "c": .2688, "r": .1, "mu": .1, "m": 15.0},
              np.array([.99, .01, 0.0, .99, .01]), "ross_macdonald"),
]


def _unpack(model, x):
    if model == "sir":
        return {"beta": x[0], "gamma": x[1]}
    if model == "seir":
        return {"beta": x[0], "sigma": x[1], "gamma": x[2]}
    return {"a": x[0], "b": x[1], "c": x[2], "r": x[3], "mu": x[4], "m": 10.0}


def _incidence(model, latent, params):
    if model in ("sir", "seir"):
        return np.maximum(1e-8, -(latent[1:, 0] - latent[:-1, 0]))
    return np.maximum(1e-8, latent[1:, 1] - latent[:-1, 1] + params["r"] * latent[:-1, 1])


def objective(model, x, t, y0, observed, kind="ls"):
    p = _unpack(model, x)
    latent = simulate(model, p, t, y0)
    pred = _incidence(model, latent, p)
    obs = np.asarray(observed, float)
    if kind == "ls":
        return float(np.mean((np.log1p(pred) - np.log1p(obs)) ** 2))
    # Poisson negative log likelihood, ignoring constant log(y!).
    return float(np.sum(pred - obs * np.log(pred)))


def random_local_estimate(model, t, y0, observed, bounds, kind="ls", seed=4,
                          starts=12, iterations=80):
    """Derivative-free bounded search; reproducible analogue of thesis fitting."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(bounds).T
    best_x, best = None, float("inf")
    for _ in range(starts):
        x = rng.uniform(lo, hi)
        value = objective(model, x, t, y0, observed, kind)
        for j in range(iterations):
            scale = (hi - lo) * (0.20 * (1 - j / iterations) + 0.01)
            candidate = np.clip(x + rng.normal(0, scale), lo, hi)
            score = objective(model, candidate, t, y0, observed, kind)
            if score < value:
                x, value = candidate, score
        if value < best:
            best_x, best = x.copy(), value
    return best_x, best


def bayesian_mh(model, t, y0, observed, bounds, ls_start, seed=8,
                burn=400, draws=800, thin=2, initial_step=0.01):
    """Simple log-uniform-prior random-walk Bayesian posterior sampler."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(bounds).T
    zlo, zhi = np.log(lo), np.log(hi)
    theta = np.log(np.maximum(ls_start, lo))
    def logpost(z):
        if np.any(z < zlo) or np.any(z > zhi):
            return -np.inf
        x = np.exp(z)
        return -objective(model, x, t, y0, observed, "mle") - 0.5 * np.sum(((z - (zlo+zhi)/2) / 2.5) ** 2)
    current = logpost(theta)
    # Daily Poisson trajectories can yield a concentrated likelihood; start
    # with small log-parameter moves and adapt during burn-in.
    step = np.full(len(theta), initial_step)
    out = []
    accepted = 0
    batch_accepted = 0
    total = burn + draws
    for it in range(total):
        proposal = theta + rng.normal(0, step)
        candidate = logpost(proposal)
        if math.log(rng.random()) < candidate - current:
            theta, current = proposal, candidate
            accepted += 1
            batch_accepted += 1
        if it < burn and (it + 1) % 100 == 0:
            step *= math.exp(np.clip(batch_accepted / 100 - 0.25, -0.15, 0.15))
            batch_accepted = 0
        if it >= burn and (it - burn) % thin == 0:
            out.append(np.exp(theta.copy()))
    return np.asarray(out), accepted / total


def grid_bayesian(model, t, y0, observed, bounds, points=5):
    """Coarse normalized-grid posterior, retaining the thesis estimator."""
    axes = [np.linspace(lo, hi, points) for lo, hi in np.asarray(bounds)]
    mesh = np.array(np.meshgrid(*axes, indexing="ij")).reshape(len(axes), -1).T
    log_weights = np.array([-objective(model, x, t, y0, observed, "mle") for x in mesh])
    log_weights -= log_weights.max()
    weights = np.exp(np.clip(log_weights, -700, 0))
    weights /= weights.sum()
    # Weighted marginal medians are more stable than selecting one grid point.
    medians = []
    for j in range(mesh.shape[1]):
        order = np.argsort(mesh[:, j])
        cdf = np.cumsum(weights[order])
        medians.append(mesh[order[np.searchsorted(cdf, .5)], j])
    return np.asarray(medians), int(mesh.shape[0])


def relative_parameter_error(true, estimate):
    true, estimate = np.asarray(true), np.asarray(estimate)
    return 100 * np.abs(estimate - true) / true
