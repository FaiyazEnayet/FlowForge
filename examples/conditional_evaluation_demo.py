"""Synthetic demonstration of the conditional evaluation harness.

Software correctness fixture only. No market claim is made.
"""
import numpy as np

from flowforge.evaluation import evaluate_conditional


def main():
    rng = np.random.default_rng(0)
    n = 60
    history = rng.normal(size=(n, 2))
    observations = history @ np.array([[1.0], [0.5]]) \
        + rng.normal(scale=0.1, size=(n, 1))
    forecasts = observations[:, None, :] \
        + rng.normal(scale=0.1, size=(n, 16, 1))
    reference_conditions = rng.normal(size=(200, 2))
    reference_outcomes = reference_conditions @ np.array([[1.0], [0.5]])
    report = evaluate_conditional(
        observations, forecasts, history=history,
        reference={"conditions": reference_conditions,
                   "outcomes": reference_outcomes})
    print("conditional energy", round(report["conditional_energy"], 4))
    print("mean CRPS", round(report["mean_crps"], 4))
    for row in report["pairing_destruction"]:
        print("reassigned", row["fraction"],
              "energy", round(row["energy"], 4),
              "change", f"{row['relative_change']:+.1%}")
    for row in report["saturation"]:
        print("retrieval k", row["k"],
              "generator improvement",
              f"{row['generator_improvement']:+.1%}")


if __name__ == "__main__":
    main()
