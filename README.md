# Malaria across Mumbai's administrative wards, 2012–2023

This is a compact, reproducible improvement of an MSc infectious-disease
modelling project. It preserves SIR, SEIR, Ross-Macdonald, least-squares,
maximum-likelihood, Bayesian and R0 concepts in a corrected parameter-recovery
benchmark, and connects them to real ward-level surveillance data.

## Research question

How did malaria registrations change across Greater Mumbai's 24
administrative wards from 2012–2023, how persistent were ward differences,
and does a Bayesian hierarchical count model predict later years better than
simple empirical baselines?

## Results at a glance

The checked-in [analysis report](outputs/REPORT.md) covers 288 ward-year observations, with 2012–2021 used for fitting and 2022–2023 reserved for evaluation.

| Model | Held-out MAE | Held-out RMSE | 95% predictive coverage |
| --- | ---: | ---: | ---: |
| Hierarchical negative binomial | 87.1 | 327.0 | 93.8% |
| Last observation | 114.8 | 330.7 | — |
| Ward training mean | 119.7 | 316.6 | — |

The Bayesian model improves MAE over both baselines, but the ward mean has lower RMSE. The estimated annual multiplicative trend is 0.904 (95% credible interval 0.881–0.928). This describes registered cases, not a causal transmission effect. The extreme A-ward observation materially affects errors; see the sensitivity analysis in the full report.

![Annual city-level registered malaria cases](outputs/figures/city_total_trend.svg)

![Partially pooled ward relative burden](outputs/figures/ward_relative_burden.svg)

**Research outputs:** [Full analysis](outputs/REPORT.md) · [Mechanistic parameter recovery](outputs/MECHANISTIC_BENCHMARK.md) · [Monthly exploratory fit](outputs/MONTHLY_REAL_FIT.md) · [Intervention scenarios](outputs/INTERVENTION_SCENARIOS.md)

These are previously recorded results, not a newly rerun experiment.

## What is improved

- real BMC dispensary registrations obtained by Praja Foundation through RTI;
- a negative-binomial likelihood, appropriate for overdispersed counts;
- partial pooling across wards instead of fitting each series independently;
- posterior uncertainty and posterior-predictive intervals;
- a predeclared 2012–2021 training period and 2022–2023 test period;
- comparison with last-observation and ward-mean baselines;
- an explicit sensitivity analysis for the extreme A-ward value in 2022;
- documented limits on incidence, causality, climate effects and mechanistic
  transmission parameters.
- corrected SIR, SEIR and Ross–Macdonald equations with reproducible
  simulation-based recovery experiments;
- least-squares, Poisson maximum-likelihood and Bayesian estimators compared
  on the same noisy epidemic trajectories;
- (R_0) recovery reported separately from the real-data ward analysis.

## Repository layout

```text
data/raw/                    source transcription and provenance
src/mumbai_malaria/          validation, model, diagnostics and reporting
tests/                       data and model tests
outputs/                     generated tables, SVG figures and report
run_analysis.py              one-command analysis
run_mechanistic.py           mechanistic estimator benchmark
run_all.py                   run both modules
```

## Run

Python 3.10+ and NumPy are sufficient.

```powershell
python run_all.py
python -m unittest discover -s tests -v
```

The mechanistic benchmark is run separately:

```powershell
python run_mechanistic_benchmark.py
```

The monthly real-data exploratory SIR/SEIR fit is run with:

```powershell
python run_monthly_real_fit.py
```

It uses a transparent digitisation of the published MCGM monthly figure;
see `data/raw/MONTHLY_SOURCE_NOTES.md` before interpreting those estimates.

Prevention counterfactuals are generated with:

```powershell
python run_intervention_scenarios.py
```

See `outputs/INTERVENTION_SCENARIOS.md`. These scenarios vary a hypothetical
10%, 25% or 50% reduction in transmission during July-October; they are not
causal estimates of a named BMC intervention.

For a faster smoke run:

```powershell
python run_analysis.py --draws 800 --burn 400 --chains 2
```

The real-data report is `outputs/REPORT.md`; the compartmental and vector-host
results are in `outputs/MECHANISTIC_REPORT.md`. Random seeds and analysis
choices are fixed in code/configuration.

## Data interpretation

The outcome is **malaria cases registered in BMC dispensaries**, not all
malaria infections and not necessarily infections acquired in the named ward.
The 2022 A-ward count is 2,382 compared with 309 in 2021 and 202 in 2023. It is
retained in the primary analysis because it is published, and omitted only in
a labelled sensitivity analysis. Results must therefore be interpreted as
patterns in this reporting stream.

## Sources

- Praja Foundation, *State of Health in Mumbai 2022*, Table 18 (2012–2021):
  https://www.praja.org/praja_docs/praja_downloads/Mumbai%20Health%20White%20Paper%202022_Final.pdf
- Praja Foundation, *State of Health in Mumbai 2024*, Table 29 (2014–2023):
  https://www.praja.org/praja_docs/praja_downloads/Mumbai%20Health%20White%20Paper%202024.pdf

Praja states that the underlying major-disease data were obtained from BMC's
Public Health Department through Right to Information requests.
