from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mumbai_malaria.model import HierarchicalNB, interval
from mumbai_malaria.reporting import coverage, forest_svg, line_svg, metrics


def load_data():
    path = ROOT / "data" / "raw" / "ward_malaria_cases_2012_2023.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    wards = [r["ward"] for r in rows]
    years = np.arange(2012, 2024)
    matrix = np.array([[int(r[str(y)]) for y in years] for r in rows])
    return wards, years, matrix


def flatten(matrix, years, year_mask):
    selected = years[year_mask]
    y = matrix[:, year_mask].reshape(-1)
    ward_idx = np.repeat(np.arange(matrix.shape[0]), len(selected))
    year_vec = np.tile(selected, matrix.shape[0])
    return y, ward_idx, year_vec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--burn", type=int, default=2000)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--thin", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20230331)
    args = parser.parse_args()
    if args.draws % args.thin:
        parser.error("--draws must be divisible by --thin")

    wards, years, matrix = load_data()
    train_mask, test_mask = years <= 2021, years >= 2022
    y_train, w_train, yr_train = flatten(matrix, years, train_mask)
    y_test, w_test, yr_test = flatten(matrix, years, test_mask)

    model = HierarchicalNB(wards, year_center=2016.5, year_scale=4.5)
    fit = model.fit(y_train, w_train, yr_train, chains=args.chains,
                    burn=args.burn, draws=args.draws, thin=args.thin, seed=args.seed)
    mu_test = model.mean_predictions(fit, w_test, yr_test)
    pp_test = model.predictive_draws(fit, w_test, yr_test, seed=args.seed + 77)
    lo, med, hi = interval(pp_test)

    baselines = {
        "Bayesian hierarchical NB": med,
        "Last observation": np.repeat(matrix[:, 9], 2),
        "Ward training mean": np.repeat(matrix[:, :10].mean(axis=1), 2),
    }
    scores = {name: metrics(y_test, pred) for name, pred in baselines.items()}
    scores["Bayesian hierarchical NB"]["coverage_95"] = coverage(y_test, lo, hi)

    # Published 2022 A-ward value is retained above; this is labelled sensitivity.
    keep = ~((w_test == wards.index("A")) & (yr_test == 2022))
    sensitivity = metrics(y_test[keep], med[keep])

    d = fit.flat_draws
    annual_rr = np.exp(d[:, 1] / model.year_scale)
    rr_q = np.quantile(annual_rr, [0.025, 0.5, 0.975])
    u = d[:, 4:] - d[:, 4:].mean(axis=1, keepdims=True)
    ward_rr = np.exp(u)
    ward_rows = []
    for j, ward in enumerate(wards):
        q = np.quantile(ward_rr[:, j], [0.025, 0.5, 0.975])
        ward_rows.append((ward, float(q[1]), float(q[0]), float(q[2])))
    ward_rows.sort(key=lambda r: r[1], reverse=True)

    out = ROOT / "outputs"
    fig = out / "figures"
    tab = out / "tables"
    fig.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)

    city_totals = matrix.sum(axis=0)
    line_svg(years, [city_totals], ["BMC dispensary registrations"],
             fig / "city_total_trend.svg", "Mumbai malaria registrations, 2012–2023")
    forest_svg(ward_rows, fig / "ward_relative_burden.svg",
               "Ward relative burden: posterior median and 95% interval")

    with (tab / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ward", "year", "observed", "median", "lower_95", "upper_95"])
        for ward, year, obs, p50, p025, p975 in zip(
                [wards[i] for i in w_test], yr_test, y_test, med, lo, hi):
            writer.writerow([ward, int(year), int(obs), f"{p50:.1f}", f"{p025:.1f}", f"{p975:.1f}"])

    result = {
        "n_observations": int(matrix.size),
        "n_training": int(y_train.size),
        "n_test": int(y_test.size),
        "acceptance_by_chain": fit.acceptance.tolist(),
        "max_rhat": float(np.max(fit.rhat)),
        "annual_rate_ratio": {"lower_95": float(rr_q[0]), "median": float(rr_q[1]), "upper_95": float(rr_q[2])},
        "test_metrics": scores,
        "sensitivity_excluding_A_2022": sensitivity,
        "highest_relative_burden_wards": [r[0] for r in ward_rows[:5]],
    }
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    report = f"""# Malaria across Mumbai's wards, 2012–2023

## Executive summary

This study analyses **{matrix.size} real ward-year observations** from BMC
dispensary malaria registrations. A Bayesian hierarchical negative-binomial
model was estimated on 2012–2021 and evaluated prospectively on 2022–2023.

The estimated multiplicative change per year was **{rr_q[1]:.3f}** (95%
credible interval {rr_q[0]:.3f}–{rr_q[2]:.3f}). This is a trend in recorded
dispensary cases, not a causal transmission parameter or reproduction number.
The wards with the largest partially pooled relative burdens were
**{', '.join(r[0] for r in ward_rows[:5])}**.

## Data

The outcome comes from Tables 18 and 29 of Praja Foundation's 2022 and 2024
Mumbai health reports. Praja obtained major-disease records from BMC's Public
Health Department through RTI. Values represent malaria cases registered in
BMC dispensaries for the 24 administrative wards.

The series contains an extreme published value: A ward recorded 2,382 cases in
2022, versus 309 in 2021 and 202 in 2023. It is retained in the primary result.
It should be verified against the original BMC return before publication.

![City trend](figures/city_total_trend.svg)

## Model

For ward w and year t:

`Y[w,t] ~ NegativeBinomial(mu[w,t], phi)`

`log(mu[w,t]) = alpha + beta * scaled_year[t] + u[w]`

Ward effects receive a shared zero-centred Gaussian prior whose scale is
estimated. This partial pooling reduces unstable ward-by-ward estimates. Weakly
informative priors are placed on the intercept, trend, heterogeneity and
dispersion. Four adaptive random-walk Metropolis chains were used.

The model deliberately does not estimate R0, mosquito abundance or climate
effects. Annual facility-registration data cannot identify those quantities.

## Held-out prediction

| Model | MAE | RMSE | 95% coverage |
|---|---:|---:|---:|
| Bayesian hierarchical NB | {scores['Bayesian hierarchical NB']['mae']:.1f} | {scores['Bayesian hierarchical NB']['rmse']:.1f} | {scores['Bayesian hierarchical NB']['coverage_95']:.1%} |
| Last observation | {scores['Last observation']['mae']:.1f} | {scores['Last observation']['rmse']:.1f} | — |
| Ward training mean | {scores['Ward training mean']['mae']:.1f} | {scores['Ward training mean']['rmse']:.1f} | — |

With the A-ward 2022 observation excluded in a prespecified sensitivity check,
the Bayesian model's MAE was **{sensitivity['mae']:.1f}** and RMSE was
**{sensitivity['rmse']:.1f}**. This large contrast quantifies rather than hides
the effect of the reporting anomaly.

![Ward effects](figures/ward_relative_burden.svg)

## Computation diagnostics

Chain acceptance fractions were {', '.join(f'{x:.2f}' for x in fit.acceptance)}.
The maximum classic split-Rhat was **{np.max(fit.rhat):.3f}**. A value materially
above 1.05 indicates that the full run should be lengthened or re-estimated in
Stan/PyMC before scientific publication. The included sampler prioritises a
fully reproducible, dependency-light portfolio project; Stan would be the
preferred production implementation.

## Interpretation

The project provides evidence about spatial inequality and temporal change in
one municipal reporting stream. It does not establish where infections were
acquired, the risk per resident, effects of rainfall, intervention effects, or
underlying transmission rates. Apparent ward differences may combine infection
risk, population, facility access and reporting practice.

## Conclusion and next data upgrade

The real-data hierarchical analysis is a substantial methodological improvement
over calibrating deterministic compartment models to simulated independent
Poisson compartment counts. The single highest-value extension is not a larger
model: it is ward-month BMC Epidemiology Cell data with testing denominators,
species and residence ward. Once obtained, this repository can be extended with
distributed climate lags and a state-space transmission model.

The original mechanistic concepts are preserved in the companion controlled
benchmark: see [MECHANISTIC_BENCHMARK.md](MECHANISTIC_BENCHMARK.md), generated
by `run_mechanistic_benchmark.py`. It reports corrected SIR, SEIR and
Ross–Macdonald equations, least-squares, Poisson maximum-likelihood and
Bayesian recovery, plus (R_0). Those recovery experiments are intentionally
reported separately from the real Mumbai data analysis.
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
