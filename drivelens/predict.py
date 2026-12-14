"""Score policies in EUR per year and, with optional Exposure, per term."""

import argparse
import json

import numpy as np
import pandas as pd

from .model_io import load_bundle
from .portfolio import FEATURES, LIMITS, OUT, design


def validate(frame, encoder):
    if frame.empty:
        raise ValueError("Provide at least one policy.")
    missing = [key for key in FEATURES if key not in frame]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    if frame.columns.has_duplicates:
        raise ValueError("Column names must be unique.")

    def check(mask, message):
        invalid = np.flatnonzero(~mask.fillna(False).to_numpy(dtype=bool))
        if invalid.size:
            raise ValueError(f"Data row {invalid[0] + 1}: {message}")

    clean = frame.copy()
    for key, (low, high) in LIMITS.items():
        if key not in clean:
            continue
        values = pd.to_numeric(clean[key], errors="coerce")
        valid = values.between(low, high)
        if pd.api.types.is_bool_dtype(values):
            valid[:] = False
        if key != "Exposure":
            valid &= values.mod(1).eq(0)
        kind = "years" if key == "Exposure" else "whole number"
        check(valid, f"{key} must be in [{low}, {high}] ({kind}).")
        clean[key] = values
    x = design(clean)
    for name, levels in zip(
        x.columns.drop("Density"), encoder.named_transformers_["cat"].categories_
    ):
        check(x[name].isin(levels), f"Unknown category in {name}.")
    return clean, encoder.transform(x)


def score(frame, *, tuned=False):
    m = load_bundle()
    result, z = validate(frame, m["encoder"])
    frequency = m["frequency"].predict(z)
    severity = m["severity"].predict(z)
    for label, value in {
        "Poisson x Gamma": frequency * severity,
        "Direct Tweedie": m["direct"].predict(z),
        "XGBoost x Gamma": m["tree"].predict(z) * severity,
    }.items():
        annual = value * m["scales"][label]
        result[label + " annual EUR"] = annual
        if "Exposure" in result:
            result[label + " term EUR"] = annual * result["Exposure"]
    if tuned:
        from xgboost import XGBRegressor

        tree = XGBRegressor(n_jobs=2, objective="count:poisson")
        tree.load_model(OUT / "lab/tuned.ubj")
        choice = json.loads((OUT / "lab/tuned.json").read_text())
        annual = tree.predict(z) * severity * choice["scale"]
        result["CV XGBoost x Gamma annual EUR"] = annual
        if "Exposure" in result:
            result["CV XGBoost x Gamma term EUR"] = annual * result["Exposure"]
    if "Exposure" in result:
        expected = frequency * result["Exposure"]
        result["Expected payout rows in term"] = expected
        result["Poisson probability of any payout"] = -np.expm1(-expected)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--tuned", action="store_true", help="Also score the cross-validated model")
    parser.add_argument("--output", help="Optional path to a scored CSV")
    args = parser.parse_args()
    try:
        result = score(pd.read_csv(args.csv), tuned=args.tuned)
        if args.output:
            result.to_csv(args.output, index=False, mode="x")
        else:
            print(result.to_csv(index=False, lineterminator="\n"), end="")
    except (ValueError, OSError) as error:
        parser.error(str(error))
