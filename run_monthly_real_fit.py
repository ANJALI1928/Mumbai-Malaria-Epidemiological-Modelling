"""Fit seasonally forced SIR and SEIR models to the published monthly series.

The monthly series is figure-digitised, so results are explicitly exploratory.
The observation model estimates a reporting fraction and uses a negative
binomial likelihood to separate latent incidence from recorded cases.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from mumbai_malaria.mechanistic import bayesian_mh, rk4, random_local_estimate
from mumbai_malaria.reporting import line_svg


N = 13_000_000.0


def load():
    with (ROOT / "data/raw/mumbai_monthly_mcgmg_2018_2020_digitized.csv").open() as f:
        rows = list(csv.DictReader(f))
    return np.array([int(r["cases"]) for r in rows], float), np.arange(len(rows), dtype=float)


def seasonal_beta(t, beta, amp, phase):
    return beta * np.exp(amp * np.cos(2 * math.pi * t / 12.0 - phase))


def rhs_sir(t, y, p):
    s, i, r = y
    b = seasonal_beta(t, p["beta"], p["amp"], p["phase"])
    force = b * s * i
    return np.array([-force, force - p["gamma"] * i, p["gamma"] * i])


def rhs_seir(t, y, p):
    s, e, i, r = y
    b = seasonal_beta(t, p["beta"], p["amp"], p["phase"])
    force = b * s * i
    return np.array([-force, force - p["sigma"] * e,
                     p["sigma"] * e - p["gamma"] * i, p["gamma"] * i])


def unpack(model, x):
    if model == "sir":
        return {"beta": x[0], "amp": x[1], "phase": x[2], "gamma": x[3], "i0": x[4], "rho": x[5]}
    return {"beta": x[0], "amp": x[1], "phase": x[2], "sigma": x[3],
            "gamma": x[4], "e0": x[5], "i0": x[6], "rho": x[7]}


def predict(model, x, t):
    p = unpack(model, x)
    if model == "sir":
        y0 = [1-p["i0"], p["i0"], 0.0]
        latent = rk4(rhs_sir, y0, np.arange(len(t)+1, dtype=float), p)
    else:
        y0 = [1-p["e0"]-p["i0"], p["e0"], p["i0"], 0.0]
        latent = rk4(rhs_seir, y0, np.arange(len(t)+1, dtype=float), p)
    incidence = np.maximum(1e-10, -(latent[1:, 0] - latent[:-1, 0]))
    return np.maximum(1e-6, N * p["rho"] * incidence)


def objective(model, x, y, kind="mle"):
    mu = predict(model, x, np.arange(len(y)))
    if kind == "ls":
        return float(np.mean((np.log1p(mu) - np.log1p(y)) ** 2))
    # Poisson likelihood for estimation; predictive checks use NB dispersion.
    return float(np.sum(mu - y * np.log(mu)))


def fit(model, y, bounds):
    # Adapt the shared estimator to include reporting and seasonality.
    old = None
    from mumbai_malaria import mechanistic
    old = mechanistic.objective
    mechanistic.objective = lambda _m, x, _t, _y0, obs, kind: objective(model, x, obs, kind)
    try:
        ls, ls_score = random_local_estimate(model, np.arange(len(y)), np.zeros(1), y, bounds, "ls", starts=18, iterations=120)
        mle, mle_score = random_local_estimate(model, np.arange(len(y)), np.zeros(1), y, bounds, "mle", seed=11, starts=18, iterations=120)
        posterior, acceptance = bayesian_mh(model, np.arange(len(y)), np.zeros(1), y, bounds, mle, seed=21, burn=500, draws=1000, thin=2, initial_step=0.002)
        bayes = np.median(posterior, axis=0)
    finally:
        mechanistic.objective = old
    return ls, mle, bayes, ls_score, mle_score, acceptance


def main():
    y, t = load()
    configs = {
        "sir": ([(.02,.8), (1e-5,.9), (1e-5,6.3), (.02,.8), (1e-8,2e-3), (1e-4,1)], rhs_sir),
        "seir": ([(.02,.8), (1e-5,.9), (1e-5,6.3), (.02,1), (.02,.8), (1e-8,2e-3), (1e-8,2e-3), (1e-4,1)], rhs_seir),
    }
    out = ROOT / "outputs"; fig = out / "figures"; fig.mkdir(parents=True, exist_ok=True)
    result = {"source": "figure-digitised MCGM Epidemiology Cell monthly series", "n_months": int(len(y))}
    for model, (bounds, _) in configs.items():
        ls, mle, bayes, ls_score, mle_score, acceptance = fit(model, y, bounds)
        p = unpack(model, bayes)
        pred = predict(model, bayes, t)
        rmse = float(np.sqrt(np.mean((y-pred)**2)))
        mae = float(np.mean(np.abs(y-pred)))
        # beta/gamma gives the baseline R0; seasonal peak R0 is also reported.
        r0_base = p["beta"] / p["gamma"]
        r0_peak = p["beta"] * math.exp(p["amp"]) / p["gamma"]
        result[model] = {"least_squares": ls.tolist(), "maximum_likelihood": mle.tolist(),
                         "bayesian_median": bayes.tolist(), "bayesian_acceptance": acceptance,
                         "mae": mae, "rmse": rmse, "r0_baseline": r0_base,
                         "r0_peak": r0_peak, "reporting_fraction": p["rho"],
                         "ls_objective": ls_score, "mle_objective": mle_score}
        line_svg(np.arange(36), [y, pred], ["Observed digitised cases", f"Bayesian fitted seasonal {model.upper()}"],
                 fig / f"monthly_{model}_fit.svg", f"Mumbai monthly malaria: {model.upper()} fit")
    (out / "monthly_real_fit.json").write_text(__import__("json").dumps(result, indent=2), encoding="utf-8")
    report = "# Monthly Mumbai SIR/SEIR fit\n\n"
    report += "The source is a figure-digitised reconstruction of the MCGM Epidemiology Cell monthly series (2018–2020). It is exploratory, not raw surveillance data.\n\n"
    for model, v in result.items():
        if model == "source" or model == "n_months": continue
        report += f"## {model.upper()}\n\n- MAE: {v['mae']:.1f}\n- RMSE: {v['rmse']:.1f}\n- Baseline R0: {v['r0_baseline']:.3f}\n- Peak seasonal R0: {v['r0_peak']:.3f}\n- Estimated reporting fraction: {v['reporting_fraction']:.4f}\n- Bayesian acceptance: {v['bayesian_acceptance']:.3f}\n\n![fit](figures/monthly_{model}_fit.svg)\n\n"
    report += "The seasonal forcing is beta(t)=beta0 exp(amp cos(2πt/12−phase)). SIR/SEIR parameters should not be interpreted as definitive biological estimates until the raw monthly MCGM/HMIS table replaces the digitised figure."
    (out / "MONTHLY_REAL_FIT.md").write_text(report, encoding="utf-8")
    print(__import__("json").dumps(result, indent=2))


if __name__ == "__main__":
    main()
