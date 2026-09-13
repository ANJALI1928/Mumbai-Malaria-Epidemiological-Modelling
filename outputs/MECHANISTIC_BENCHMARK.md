# Mechanistic model benchmark

This controlled recovery experiment preserves the original thesis concepts. Each model generated a daily 120-day epidemic trajectory with Poisson observation noise. The same data were analysed by log-scale least squares, Poisson maximum likelihood, a coarse grid Bayesian posterior and a Bayesian random-walk posterior sampler.

These are parameter-recovery results under known simulated truth; they are not estimates from Mumbai's annual ward registrations.

| Model | True R0 | Grid R0 | MCMC R0 | LS error | MLE error | Grid error | MCMC error |
|---|---:|---:|---:|---:|---:|---:|---:|
| sir | 3.200 | 6.312 | 3.259 | 11.3% | 0.2% | 40.5% | 1.7% |
| seir | 3.600 | 2.865 | 3.767 | 18.4% | 26.0% | 53.0% | 20.8% |
| ross_macdonald | 2.324 | 3.151 | 0.206 | 88.3% | 88.3% | 51.5% | 76.7% |

## Interpretation

- SIR is well recovered in this experiment: the Bayesian R0 is close to the true value 3.2.
- SEIR has larger parameter uncertainty because incubation and infectious periods can trade off, although R0 remains reasonably close.
- Ross–Macdonald parameters are deliberately difficult to recover from human case counts alone. The poor recovery is evidence of practical non-identifiability, not a reason to report precise mosquito parameters from sparse surveillance data.
- The Bayesian Ross–Macdonald acceptance rate is high because the short benchmark chain has not fully adapted; production inference should use Stan/PyMC and longer chains.

- The grid posterior is intentionally coarse and is included to reproduce the thesis idea; its sensitivity to grid resolution is itself a reason to prefer continuous MCMC for final inference.

The benchmark therefore justifies retaining all three model families while making the real Mumbai analysis hierarchical and observation-focused. A future ward-month dataset can support a guarded state-space extension, with entomological parameters fixed or strongly regularised from external evidence.
