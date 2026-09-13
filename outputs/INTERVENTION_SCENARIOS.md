# Mumbai malaria prevention scenarios

These scenarios apply a hypothetical multiplicative reduction in transmission during July-October. They are decision-support projections, not causal estimates of BMC programme effectiveness, because the public monthly source does not contain intervention exposure data.

## SIR

| Transmission reduction in Jul-Oct | Total reported cases | Cases avoided | Peak monthly cases | Peak reduction |
|---:|---:|---:|---:|---:|
| 10% | 9360 | 4910 | 727 | 199 |
| 25% | 5454 | 8815 | 494 | 431 |
| 50% | 2759 | 11510 | 386 | 540 |

![sir intervention scenarios](figures/intervention_sir.svg)

## SEIR

| Transmission reduction in Jul-Oct | Total reported cases | Cases avoided | Peak monthly cases | Peak reduction |
|---:|---:|---:|---:|---:|
| 10% | 13448 | 1223 | 708 | 82 |
| 25% | 11728 | 2943 | 586 | 203 |
| 50% | 9141 | 5530 | 442 | 347 |

![seir intervention scenarios](figures/intervention_seir.svg)

## Roadmap to an empirical intervention analysis

1. Request BMC ward-month records for premises inspected, Anopheles-positive breeding sites, larviciding, fogging, construction-site screening and worker testing, with dates and wards.
2. Build intervention intensity variables and lag them by 1-8 weeks.
3. Fit a Bayesian state-space model with intervention exposure, rainfall, reporting effort and ward effects.
4. Use interrupted time-series, staggered exposure or synthetic-control designs where intervention timing varies across wards.
5. Report posterior cases avoided and uncertainty, with negative-control outcomes and sensitivity to unmeasured confounding.

The implemented scenarios answer: 'What would happen if transmission were reduced by X% during the monsoon peak, holding everything else fixed?' They do not answer: 'How effective was a specific BMC intervention?'
