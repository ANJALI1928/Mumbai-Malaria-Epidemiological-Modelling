"""Calibrated prevention scenarios for the monthly Mumbai SIR/SEIR fits.

These are counterfactual projections, not causal estimates: the public source
does not provide a ward-month intervention series. Efficacy is therefore varied
over a transparent 10/25/50% reduction in transmission during July-October.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from mumbai_malaria.mechanistic import rk4
from mumbai_malaria.reporting import line_svg

N = 13_000_000.0
MONTHS = np.arange(36)


def beta(t, p):
    return p["beta"] * np.exp(p["amp"] * np.cos(2 * math.pi * t / 12 - p["phase"]))


def run(model, x, efficacy=0.0):
    if model == "sir":
        p = {"beta": x[0], "amp": x[1], "phase": x[2], "gamma": x[3], "i0": x[4], "rho": x[5]}
        y0 = np.array([1-p["i0"], p["i0"], 0.0])
        def rhs(t, y, _):
            s, i, r = y
            mult = 1-efficacy if int(t) % 12 in (6, 7, 8, 9) else 1.0
            f = beta(t, p) * mult * s * i
            return np.array([-f, f-p["gamma"]*i, p["gamma"]*i])
    else:
        p = {"beta": x[0], "amp": x[1], "phase": x[2], "sigma": x[3], "gamma": x[4], "e0": x[5], "i0": x[6], "rho": x[7]}
        y0 = np.array([1-p["e0"]-p["i0"], p["e0"], p["i0"], 0.0])
        def rhs(t, y, _):
            s, e, i, r = y
            mult = 1-efficacy if int(t) % 12 in (6, 7, 8, 9) else 1.0
            f = beta(t, p) * mult * s * i
            return np.array([-f, f-p["sigma"]*e, p["sigma"]*e-p["gamma"]*i, p["gamma"]*i])
    states = rk4(rhs, y0, np.arange(37, dtype=float), {})
    incidence = np.maximum(0.0, -(states[1:, 0]-states[:-1, 0]))
    return N * p["rho"] * incidence


def main():
    result = json.loads((ROOT / "outputs/monthly_real_fit.json").read_text(encoding="utf-8"))
    out = ROOT / "outputs"; fig = out / "figures"; fig.mkdir(parents=True, exist_ok=True)
    rows = []
    report = ["# Mumbai malaria prevention scenarios", "",
              "These scenarios apply a hypothetical multiplicative reduction in transmission during July-October. They are decision-support projections, not causal estimates of BMC programme effectiveness, because the public monthly source does not contain intervention exposure data.", ""]
    for model in ("sir", "seir"):
        x = result[model]["bayesian_median"]
        baseline = run(model, x, 0.0)
        series, labels = [baseline], ["No additional intervention"]
        report += [f"## {model.upper()}", "", "| Transmission reduction in Jul-Oct | Total reported cases | Cases avoided | Peak monthly cases | Peak reduction |", "|---:|---:|---:|---:|---:|"]
        for efficacy in (0.10, 0.25, 0.50):
            scenario = run(model, x, efficacy)
            avoided = baseline.sum() - scenario.sum()
            peak_red = baseline.max() - scenario.max()
            report.append(f"| {efficacy:.0%} | {scenario.sum():.0f} | {avoided:.0f} | {scenario.max():.0f} | {peak_red:.0f} |")
            series.append(scenario); labels.append(f"{efficacy:.0%} Jul-Oct reduction")
            rows.append({"model": model, "transmission_reduction": efficacy, "total_cases": float(scenario.sum()), "cases_avoided": float(avoided), "peak_cases": float(scenario.max()), "peak_reduction": float(peak_red)})
        line_svg(MONTHS, series, labels, fig / f"intervention_{model}.svg", f"Mumbai {model.upper()}: vector-control scenarios")
        report += ["", f"![{model} intervention scenarios](figures/intervention_{model}.svg)", ""]
    report += ["## Roadmap to an empirical intervention analysis", "",
               "1. Request BMC ward-month records for premises inspected, Anopheles-positive breeding sites, larviciding, fogging, construction-site screening and worker testing, with dates and wards.",
               "2. Build intervention intensity variables and lag them by 1-8 weeks.",
               "3. Fit a Bayesian state-space model with intervention exposure, rainfall, reporting effort and ward effects.",
               "4. Use interrupted time-series, staggered exposure or synthetic-control designs where intervention timing varies across wards.",
               "5. Report posterior cases avoided and uncertainty, with negative-control outcomes and sensitivity to unmeasured confounding.", "",
               "The implemented scenarios answer: 'What would happen if transmission were reduced by X% during the monsoon peak, holding everything else fixed?' They do not answer: 'How effective was a specific BMC intervention?'"]
    (out / "intervention_scenarios.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "INTERVENTION_SCENARIOS.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[:12]))


if __name__ == "__main__":
    main()

