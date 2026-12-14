"""Fit the frozen CV choice, export unlabeled scores, then evaluate by policy ID."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_tweedie_deviance
from sklearn.model_selection import train_test_split

from .portfolio import FEATURES, OUT, read_csv_source
from .train import POWER, SEED, curve, frequency_tree

LAB = OUT / "lab"
TUNED = "CV XGBoost x Gamma"


def training_inputs():
    train = pd.read_csv(LAB / "train.csv", float_precision="round_trip")
    inputs = pd.read_csv(LAB / "test_inputs.csv", float_precision="round_trip")
    train_ids, test_ids = train_test_split(
        read_csv_source("freq").IDpol, test_size=0.2, random_state=SEED
    )
    if (
        set(inputs) != {"IDpol", "Exposure", *FEATURES}
        or not np.array_equal(train.IDpol, train_ids)
        or not np.array_equal(inputs.IDpol, test_ids)
        or train.isna().any().any()
        or inputs.isna().any().any()
    ):
        raise ValueError(
            "Invalid split, missing values or target leakage. Run python -m drivelens.prepare again."
        )
    return train, inputs


def freeze_predictions(train, inputs, a, b, severity, predictions):
    chosen = json.loads((LAB / "selection.json").read_text())
    winner = (
        pd.read_csv(LAB / "cv_summary.csv")
        .sort_values(["validation_poisson", "depth", "trees"])
        .iloc[0]
    )
    if (chosen["depth"], chosen["trees"]) != (winner.depth, winner.trees):
        raise ValueError("Selection does not match the training-only validation table")
    tree = frequency_tree(chosen["depth"], chosen["trees"])
    tree.fit(a, train.Paid / train.Exposure, sample_weight=train.Exposure)
    raw = tree.predict(a) * severity.predict(a)
    scale = train.Loss.sum() / np.dot(train.Exposure, raw)
    tree.save_model(LAB / "tuned.ubj")
    (LAB / "tuned.json").write_text(json.dumps(dict(**chosen, scale=scale), indent=2))
    predictions[TUNED] = tree.predict(b) * severity.predict(b) * scale
    result = inputs[["IDpol", "Exposure"]].copy()
    for model, annual in predictions.items():
        result[model] = annual
    result.to_csv(LAB / "test_predictions.csv", index=False)


def evaluate():
    scores = pd.read_csv(LAB / "test_predictions.csv", float_precision="round_trip")
    outcomes = pd.read_csv(LAB / "test_labels.csv", float_precision="round_trip")
    df = scores.merge(outcomes, on="IDpol", how="outer", indicator=True, validate="one_to_one")
    if not df._merge.eq("both").all() or df.isna().any().any():
        raise ValueError("Predictions and labels must cover the same policy IDs exactly once")
    years, actual = df.Exposure, df.Loss
    rows = []
    for name in scores.columns.drop(["IDpol", "Exposure"]):
        estimate = df[name]
        predicted = estimate * years
        err = predicted - actual
        x, y = curve(estimate, years, actual)
        rows.append(
            dict(
                model=name,
                deviance=mean_tweedie_deviance(
                    actual / years, estimate, power=POWER, sample_weight=years
                ),
                gini=1 - 2 * np.trapezoid(y, x),
                annual_eur=predicted.sum() / years.sum(),
                predicted_over_observed=predicted.sum() / actual.sum(),
                term_mae_eur=err.abs().mean(),
                term_rmse_eur=np.sqrt((err**2).mean()),
            )
        )
        if name == TUNED:
            df["predicted_term"] = predicted
            df["band"] = pd.qcut(estimate, 10, labels=False, duplicates="drop") + 1
            g = df.groupby("band").agg(
                policies=("IDpol", "size"),
                years=("Exposure", "sum"),
                predicted=("predicted_term", "sum"),
                observed=("Loss", "sum"),
            )
            g["predicted_rate"] = g.predicted / g.years
            g["observed_rate"] = g.observed / g.years
            g.to_csv(LAB / "tuned_calibration.csv")
    # Paired test uncertainty with all fitted functions and the validation choice fixed.
    annual_actual = (actual / years).to_numpy()

    def units(name):
        mu = df[name].to_numpy()
        return 4 * (np.sqrt(mu) + annual_actual / np.sqrt(mu) - 2 * np.sqrt(annual_actual))

    against = ["Poisson x Gamma", "XGBoost x Gamma"]
    differences = np.column_stack([units(TUNED) - units(name) for name in against])
    rng = np.random.default_rng(815)
    exposure = years.to_numpy()
    draws = []
    for _ in range(400):
        pick = rng.integers(0, len(df), len(df))
        draws.append(np.average(differences[pick], weights=exposure[pick], axis=0))
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    pd.DataFrame(
        dict(
            reference=against,
            delta=np.average(differences, weights=exposure, axis=0),
            low95=lo,
            high95=hi,
        )
    ).to_csv(LAB / "tuned_intervals.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(LAB / "test_metrics.csv", index=False)
    print(result.round(5).to_string(index=False))
    return result


if __name__ == "__main__":
    evaluate()
