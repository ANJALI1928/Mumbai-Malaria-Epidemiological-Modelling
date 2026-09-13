from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from mumbai_malaria.mechanistic import (bayesian_mh, relative_parameter_error,
    grid_bayesian, r0, random_local_estimate, simulate)


def run_one(model, true_x, bounds, y0, t, seed):
    keys = {"sir": ["beta", "gamma"], "seir": ["beta", "sigma", "gamma"],
            "ross_macdonald": ["a", "b", "c", "r", "mu"]}[model]
    true_p = dict(zip(keys, true_x))
    if model == "ross_macdonald":
        true_p["m"] = 10.0
    latent, counts = simulate(model, true_p, t, y0, noise="poisson", seed=seed)
    ls_x, ls_obj = random_local_estimate(model, t, y0, counts, bounds, "ls", seed=seed)
    mle_x, mle_obj = random_local_estimate(model, t, y0, counts, bounds, "mle", seed=seed + 10)
    grid_x, grid_size = grid_bayesian(model, t, y0, counts, bounds, points=5 if model != "ross_macdonald" else 3)
    posterior, accept = bayesian_mh(model, t, y0, counts, bounds, mle_x, seed=seed + 20)
    return {
        "true_parameters": dict(zip(keys, true_x)),
        "least_squares": dict(zip(keys, ls_x)),
        "maximum_likelihood": dict(zip(keys, mle_x)),
        "grid_bayesian": dict(zip(keys, grid_x)),
        "bayesian_median": dict(zip(keys, np.median(posterior, axis=0))),
        "relative_error_percent": {
            "least_squares": dict(zip(keys, relative_parameter_error(true_x, ls_x))),
            "maximum_likelihood": dict(zip(keys, relative_parameter_error(true_x, mle_x))),
            "grid_bayesian": dict(zip(keys, relative_parameter_error(true_x, grid_x))),
            "bayesian_median": dict(zip(keys, relative_parameter_error(true_x, np.median(posterior, axis=0)))),
        },
        "r0_true": r0(model, true_p),
        "r0_grid_bayesian": r0(model, {**dict(zip(keys, grid_x)), "m": 10.0}),
        "r0_bayesian_median": r0(model, {**dict(zip(keys, np.median(posterior, axis=0))), "m": 10.0}),
        "bayesian_acceptance": accept,
        "objective": {"least_squares": ls_obj, "maximum_likelihood": mle_obj},
    }


def main():
    # Daily synthetic observation experiments preserve the thesis's recovery
    # objective, while the real-data module remains the Mumbai application.
    t = np.arange(0, 120, dtype=float)
    experiments = {
        "sir": ([0.32, 0.10], [(0.12, 0.65), (0.04, 0.25)], [9990, 10, 0]),
        "seir": ([0.36, 0.20, 0.10], [(0.12, 0.70), (0.08, 0.45), (0.04, 0.25)], [9985, 5, 10, 0]),
        "ross_macdonald": ([0.30, 0.30, 0.20, 0.10, 0.10],
                           [(0.08, 0.60), (0.05, 0.80), (0.05, 0.80), (0.04, 0.25), (0.04, 0.25)],
                           [0.99, 0.01, 0.0, 0.99, 0.01]),
    }
    results = {}
    for i, (model, (true, bounds, y0)) in enumerate(experiments.items()):
        results[model] = run_one(model, true, bounds, y0, t, 3100 + i)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / "mechanistic_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = ["# Mechanistic model benchmark", "",
             "This controlled recovery experiment preserves the original thesis concepts. "
             "Each model generated a daily 120-day epidemic trajectory with Poisson observation noise. "
             "The same data were analysed by log-scale least squares, Poisson maximum likelihood, "
             "a coarse grid Bayesian posterior and a Bayesian random-walk posterior sampler.", "",
             "These are parameter-recovery results under known simulated truth; they are not estimates "
             "from Mumbai's annual ward registrations.", "",
             "| Model | True R0 | Grid R0 | MCMC R0 | LS error | MLE error | Grid error | MCMC error |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model, result in results.items():
        errs = result["relative_error_percent"]
        lines.append(f"| {model} | {result['r0_true']:.3f} | {result['r0_grid_bayesian']:.3f} | {result['r0_bayesian_median']:.3f} | "
                     f"{np.mean(list(errs['least_squares'].values())):.1f}% | "
                     f"{np.mean(list(errs['maximum_likelihood'].values())):.1f}% | "
                     f"{np.mean(list(errs['grid_bayesian'].values())):.1f}% | "
                     f"{np.mean(list(errs['bayesian_median'].values())):.1f}% |")
    lines += ["", "## Interpretation", "",
              "- SIR is well recovered in this experiment: the Bayesian R0 is close to the true value 3.2.",
              "- SEIR has larger parameter uncertainty because incubation and infectious periods can trade off, "
              "although R0 remains reasonably close.",
              "- Ross–Macdonald parameters are deliberately difficult to recover from human case counts alone. "
              "The poor recovery is evidence of practical non-identifiability, not a reason to report precise "
              "mosquito parameters from sparse surveillance data.",
              "- The Bayesian Ross–Macdonald acceptance rate is high because the short benchmark chain has not "
              "fully adapted; production inference should use Stan/PyMC and longer chains.", "",
              "- The grid posterior is intentionally coarse and is included to reproduce the thesis idea; its "
              "sensitivity to grid resolution is itself a reason to prefer continuous MCMC for final inference.", "",
              "The benchmark therefore justifies retaining all three model families while making the real Mumbai "
              "analysis hierarchical and observation-focused. A future ward-month dataset can support a guarded "
              "state-space extension, with entomological parameters fixed or strongly regularised from external evidence."]
    (out / "MECHANISTIC_BENCHMARK.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for model, result in results.items():
        print(model)
        print("  true R0:", round(result["r0_true"], 4), "Bayesian R0:", round(result["r0_bayesian_median"], 4))
        print("  relative errors (%):", {k: {p: round(v, 2) for p, v in e.items()} for k, e in result["relative_error_percent"].items()})
        print("  Bayesian acceptance:", round(result["bayesian_acceptance"], 3))


if __name__ == "__main__":
    main()
