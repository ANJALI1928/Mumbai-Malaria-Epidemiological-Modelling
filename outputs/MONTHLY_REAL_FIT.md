# Monthly Mumbai SIR/SEIR fit

The source is a figure-digitised reconstruction of the MCGM Epidemiology Cell monthly series (2018–2020). It is exploratory, not raw surveillance data.

## SIR

- MAE: 84.9
- RMSE: 124.1
- Baseline R0: 0.833
- Peak seasonal R0: 2.004
- Estimated reporting fraction: 0.3899
- Bayesian acceptance: 0.249

![fit](figures/monthly_sir_fit.svg)

## SEIR

- MAE: 108.7
- RMSE: 153.4
- Baseline R0: 0.825
- Peak seasonal R0: 2.027
- Estimated reporting fraction: 0.3965
- Bayesian acceptance: 0.241

![fit](figures/monthly_seir_fit.svg)

The seasonal forcing is beta(t)=beta0 exp(amp cos(2πt/12−phase)). SIR/SEIR parameters should not be interpreted as definitive biological estimates until the raw monthly MCGM/HMIS table replaces the digitised figure.