"""Build a portable GUI directly from the saved model and held-out policy records."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from .model_io import load_bundle
from .portfolio import BANDS, FEATURES, LIMITS, OUT, ROOT, design, portfolio


def group_evidence(loss, exposure, rng):
    """Resample whole policies within fixed test groups, keeping loss and term paired."""
    samples = []
    for _ in range(20):
        indices = rng.integers(len(loss), size=(20, len(loss)))
        samples.extend(loss[indices].sum(axis=1) / exposure[indices].sum(axis=1))
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(low=round(float(low), 2), high=round(float(high), 2), zero=int((loss == 0).sum()))


def export_tree(model):
    raw = json.loads(model.get_booster().save_raw(raw_format="json"))["learner"]
    keys = ["left_children", "right_children", "default_left", "split_indices", "split_conditions"]
    trees = [
        [list(node) for node in zip(*(tree[k] for k in keys))]
        for tree in raw["gradient_booster"]["model"]["trees"]
    ]
    return dict(trees=trees, base=json.loads(raw["learner_model_param"]["base_score"])[0])


def project_data():
    bundle = load_bundle()
    enc = bundle["encoder"]
    p, _ = portfolio(write_audit=False)
    train, test = train_test_split(p, test_size=0.2, random_state=42)
    choices = [
        test[(test.Paid == 0) & (test.Exposure == 1) & (test.DrivAge < 25)].iloc[0],
        test[(test.Paid == 1) & (test.Exposure == 1)].iloc[0],
        test[(test.Paid == 0) & (test.Exposure == 1) & (test.DrivAge >= 65)].iloc[0],
    ]
    fit = {
        key: dict(intercept=model.intercept_, weights=model.coef_.tolist())
        for key in ["frequency", "severity", "direct"]
        for model in [bundle[key]]
    }
    tuned = XGBRegressor(n_jobs=2, objective="count:poisson")
    tuned.load_model(OUT / "lab/tuned.ubj")
    params = json.loads((OUT / "lab/tuned.json").read_text())
    fit.update(export_tree(bundle["tree"]))
    fit.update(
        tuned=export_tree(tuned),
        scales=bundle["scales"],
        names=enc.get_feature_names_out().tolist(),
    )
    fit["scales"]["CV XGBoost x Gamma"] = params["scale"]
    scaler = enc.named_transformers_["num"]
    fit.update(mean=scaler.mean_[0], sd=scaler.scale_[0])
    fields = dict(LIMITS)
    for col in FEATURES:
        v = train[col]
        if col not in LIMITS:
            fields[col] = sorted(v.unique())
        elif [v.min(), v.max()] != LIMITS[col]:
            raise ValueError(f"Review input limits for {col}")

    # Scenario shortcuts use only rating variables from training policies.
    # Keep local area and density paired. The nearest median is an observed integer.
    densities = train.groupby(["Region", "Area"]).Density.quantile(0.5, interpolation="nearest")
    locations = {
        region: {area: int(value) for area, value in densities.loc[region].items()}
        for region in fields["Region"]
    }
    shortcuts = dict(densities=locations, brand=train.VehBrand.mode().iat[0])

    # CSV interval labels are rounded. Recover exact group edges from fixed predictions.
    label = "Poisson x Gamma"
    z = enc.transform(design(test))
    annual = (
        bundle["frequency"].predict(z) * bundle["severity"].predict(z) * bundle["scales"][label]
    )
    groups, edges = pd.qcut(annual, 10, labels=False, retbins=True, duplicates="drop")
    calibration = pd.read_csv(OUT / "calibration.csv")
    lead = calibration[calibration.model == label]
    if len(lead) != len(edges) - 1:
        raise ValueError("Inconsistent calibration groups")
    evidence = []
    rng = np.random.default_rng(1707)
    for i, row in enumerate(lead.itertuples()):
        mask = groups == i
        years = test.Exposure[mask].sum()
        predicted = np.average(annual[mask], weights=test.Exposure[mask])
        observed = test.Loss[mask].sum() / years
        if mask.sum() != row.policies or not np.allclose(
            [years, predicted, observed], [row.years, row.predicted_rate, row.observed_rate]
        ):
            raise ValueError("Calibration table disagrees with the fitted model")
        evidence.append(
            group_evidence(test.Loss.to_numpy()[mask], test.Exposure.to_numpy()[mask], rng)
        )

    def records(name):
        frame = pd.read_csv(OUT / (name + ".csv"))
        return frame.astype(object).where(frame.notna(), None).to_dict("records")

    extra = records("lab/test_metrics")[-1]
    extra["tweedie_deviance"] = extra.pop("deviance")
    bands = records("lab/tuned_calibration")
    for row in bands:
        row["model"] = extra["model"]
    interval = records("lab/tuned_intervals")[0]
    interval["model"] = extra["model"]
    return dict(
        fit=fit,
        shortcuts=shortcuts,
        cv=records("lab/cv_summary"),
        fields=fields,
        cuts=BANDS,
        edges=edges.tolist(),
        evidence=evidence,
        cases=json.loads(pd.DataFrame(choices).to_json(orient="records")),
        results=records("scores") + [extra],
        bands=records("calibration") + bands,
        intervals=records("paired_bootstrap") + [interval],
        counts=records("count_fits"),
        severities=records("severity_fits"),
        audit=json.loads((OUT / "audit.json").read_text()),
        summary=json.loads((OUT / "training.json").read_text()),
    )


def serialize():
    """Classic JavaScript works from file:// without a server or a network request."""
    return (
        "const data=" + json.dumps(project_data(), separators=(",", ":"), allow_nan=False) + ";\n"
    )


def build():
    path = ROOT / "assets/model.js"
    path.write_text(serialize(), encoding="utf-8", newline="\n")
    print(f"Exported {path.name}")


if __name__ == "__main__":
    build()
