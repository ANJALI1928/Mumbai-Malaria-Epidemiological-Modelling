# Malaria across Mumbai's wards, 2012–2023

## Executive summary

This study analyses **288 real ward-year observations** from BMC
dispensary malaria registrations. A Bayesian hierarchical negative-binomial
model was estimated on 2012–2021 and evaluated prospectively on 2022–2023.

The estimated multiplicative change per year was **0.904** (95%
credible interval 0.881–0.928). This is a trend in recorded
dispensary cases, not a causal transmission parameter or reproduction number.
The wards with the largest partially pooled relative burdens were
**F/S, G/S, A, E, G/N**.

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
| Bayesian hierarchical NB | 87.1 | 327.0 | 93.8% |
| Last observation | 114.8 | 330.7 | — |
| Ward training mean | 119.7 | 316.6 | — |

With the A-ward 2022 observation excluded in a prespecified sensitivity check,
the Bayesian model's MAE was **41.7** and RMSE was
**66.0**. This large contrast quantifies rather than hides
the effect of the reporting anomaly.

![Ward effects](figures/ward_relative_burden.svg)

## Computation diagnostics

Chain acceptance fractions were 0.41, 0.41, 0.41, 0.41.
The maximum classic split-Rhat was **1.002**. A value materially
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
