from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mumbai_malaria.mechanistic import (
    SPECS, bayesian_fit, fit_least_squares, fit_poisson, relative_error, simulate,
)
from mumbai_malaria.reporting import line_svg


def run():
    out = ROOT / "outputs"
    tables = out / "tables"
    figures = out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    rows, summaries = [], {}

    for model_index, spec in enumerate(SPECS):
        observed, expected, states = simulate(spec, seed=4400+model_index)
        ls = fit_least_squares(spec, observed, seed=51+model_index)
        mle = fit_poisson(spec, observed, seed=71+model_index)
        posterior, acceptance, rhat = bayesian_fit(
            spec, observed, seed=91+model_index)
        flat = posterior.reshape(-1, posterior.shape[-1])
        bayes = np.median(flat, axis=0)

        estimates = {"Least squares": ls, "Poisson MLE": mle,
                     "Bayesian NB": bayes}
        for method, estimate in estimates.items():
            for name, truth, est, err in zip(spec.parameter_names, spec.truth,
                                             estimate, relative_error(estimate, spec.truth)):
                rows.append([spec.name, method, name, truth, est, err])
            rows.append([spec.name, method, "R0", spec.r0(spec.truth),
                         spec.r0(estimate),
                         abs(spec.r0(estimate)-spec.r0(spec.truth))/spec.r0(spec.truth)*100])

        fitted = spec.expected(bayes)[0]
        if spec.name != "Ross-Macdonald":
            line_svg(np.arange(spec.days), [observed, expected, fitted],
                     ["Observed", "True expectation", "Bayesian fitted expectation"],
                     figures / f"{spec.name.lower()}_recovery.svg",
                     f"{spec.name}: parameter recovery from incident cases")
        else:
            line_svg(np.arange(spec.days),
                     [observed[:spec.days], expected[:spec.days], fitted[:spec.days]],
                     ["Observed human cases", "True expectation", "Bayesian fitted expectation"],
                     figures / "ross_macdonald_recovery.svg",
                     "Ross-Macdonald: human incidence recovery")

        r0_draws = np.array([spec.r0(p) for p in flat])
        summaries[spec.name] = {
            "true_R0": spec.r0(spec.truth),
            "least_squares_R0": spec.r0(ls),
            "poisson_mle_R0": spec.r0(mle),
            "bayesian_R0_median": float(np.median(r0_draws)),
            "bayesian_R0_95": np.quantile(r0_draws, [0.025, 0.975]).tolist(),
            "max_Rhat": float(rhat.max()),
            "acceptance": acceptance.tolist(),
        }

    with (tables / "mechanistic_parameter_recovery.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "method", "parameter", "truth", "estimate", "relative_error_percent"])
        writer.writerows(rows)
    (out / "mechanistic_results.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    def r0_row(name):
        s = summaries[name]
        return (f"| {name} | {s['true_R0']:.3f} | {s['least_squares_R0']:.3f} | "
                f"{s['poisson_mle_R0']:.3f} | {s['bayesian_R0_median']:.3f} "
                f"({s['bayesian_R0_95'][0]:.3f}-{s['bayesian_R0_95'][1]:.3f}) | {s['max_Rhat']:.3f} |")

    report = f"""# Mechanistic model and estimator benchmark

## Purpose

This module preserves the original thesis concepts while correcting the
observation model and validation design. SIR, SEIR and Ross-Macdonald systems
are simulated from known parameters. Daily **incident transitions** are then
observed with negative-binomial error. Parameters are recovered independently
by weighted least squares, Poisson maximum likelihood and Bayesian MCMC.

This is a controlled estimator benchmark. It is intentionally separate from
the real Mumbai ward analysis because annual dispensary registrations cannot
identify daily compartmental transition rates.

## Models

- SIR: `dS=-beta*S*I`, `dI=beta*S*I-gamma*I`, `dR=gamma*I`;
  `R0=beta/gamma`.
- SEIR: adds `dE=beta*S*I-sigma*E`; `R0=beta/gamma` under the stated
  assumptions.
- Ross-Macdonald: `dx=lambda_h*y*(1-x)-gamma*x` and
  `dy=lambda_m*x*(1-y)-mu*y`; `R0=lambda_h*lambda_m/(gamma*mu)`.

Here `lambda_h=m*a*b` and `lambda_m=a*c`. These transmission products are
estimated because the individual biting, density and per-bite probabilities
are not separately identifiable from infection time series.

## R0 recovery

| Model | Truth | Least squares | Poisson MLE | Bayesian NB median (95% CrI) | max Rhat |
|---|---:|---:|---:|---:|---:|
{r0_row('SIR')}
{r0_row('SEIR')}
{r0_row('Ross-Macdonald')}

## What changed from the thesis

The thesis applied Poisson likelihoods independently to complete compartment
populations. Those totals share the same people and are deterministically
constrained to sum to the population, so they are not independent count
observations. Here the observed quantities are incident transitions, which are
closer to surveillance case counts. The Bayesian model uses the log likelihood
throughout, avoiding likelihood underflow and arbitrary population scaling.
MCMC replaces an exponentially growing parameter grid, enabling Bayesian SEIR
and Ross-Macdonald estimation with credible intervals and convergence checks.

![SIR recovery](figures/sir_recovery.svg)

![SEIR recovery](figures/seir_recovery.svg)

![Ross-Macdonald recovery](figures/ross_macdonald_recovery.svg)

## Link to the Mumbai analysis

The mechanistic benchmark establishes that the estimators recover parameters
when observations are generated by the assumed model. The real-data module
then asks a different, supportable question using 288 ward-year registrations.
Its negative-binomial likelihood, partial pooling and held-out validation are
the empirical extension of the same estimation principles.

No Mumbai R0 is reported. With only annual facility registrations, a precise R0
would be an artefact of assumptions about reporting, generation intervals and
unobserved susceptibles. Monthly cases, testing denominators and parasite
species from the BMC Epidemiology Cell are the minimum defensible next upgrade.
"""
    (out / "MECHANISTIC_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    run()

