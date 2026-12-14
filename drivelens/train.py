"""Train policy-level pricing models and evaluate a fixed 20% holdout."""

import json

import matplotlib

from .model_io import save_bundle

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import (
    GammaRegressor,
    LinearRegression,
    PoissonRegressor,
    TweedieRegressor,
)
from sklearn.metrics import mean_tweedie_deviance
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .portfolio import OUT, design

SEED = 42
POWER = 1.5
GLM_OPTIONS = dict(alpha=0, solver="newton-cholesky", max_iter=80, tol=1e-8)


def make_encoder(x):
    cat = x.columns.drop("Density").tolist()
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat),
            ("num", StandardScaler(), ["Density"]),
        ]
    )


def frequency_tree(depth, rounds):
    return XGBRegressor(
        objective="count:poisson",
        n_estimators=rounds,
        max_depth=depth,
        learning_rate=0.08,
        tree_method="hist",
        random_state=SEED,
        n_jobs=2,
    )


def curve(score, exposure, loss):
    # Aggregate ties before trapezoidal interpolation, giving tied policies equal rank.
    t = pd.DataFrame(dict(score=score, exposure=exposure, loss=loss)).groupby("score").sum()
    x = np.r_[0, t.exposure.cumsum() / t.exposure.sum()]
    y = np.r_[0, t.loss.cumsum() / t.loss.sum()]
    return x, y


def fit():
    from .evaluation import evaluate, freeze_predictions, training_inputs

    tr, te = training_inputs()
    x = design(tr)
    cat = x.columns.drop("Density").tolist()
    enc = make_encoder(x)
    a, b = enc.fit_transform(x), enc.transform(design(te))
    w, n, loss = tr.Exposure, tr.Paid, tr.Loss
    has = n.to_numpy() > 0
    opts = GLM_OPTIONS
    freq = PoissonRegressor(**opts).fit(a, n / w, sample_weight=w)
    sev = GammaRegressor(**opts).fit(a[has], loss[has] / n[has], sample_weight=n[has])
    direct = TweedieRegressor(power=POWER, link="log", **opts).fit(a, loss / w, sample_weight=w)
    tree = frequency_tree(3, 140)
    tree.fit(a, n / w, sample_weight=w)
    ols = LinearRegression().fit(a, loss / w, sample_weight=w)

    def estimates(z):
        severity = sev.predict(z)
        return {
            "Portfolio mean": np.full(z.shape[0], loss.sum() / w.sum()),
            "Linear regression": np.maximum(ols.predict(z), 1.0),
            "Poisson x Gamma": freq.predict(z) * severity,
            "Direct Tweedie": direct.predict(z),
            "XGBoost x Gamma": tree.predict(z) * severity,
        }

    train_pred, test_pred = estimates(a), estimates(b)
    scales = {k: float(loss.sum() / np.dot(v, w)) for k, v in train_pred.items()}
    # No outer labels have been read at this point.
    predictions = {name: values * scales[name] for name, values in test_pred.items()}
    freeze_predictions(tr, te, a, b, sev, predictions)
    evaluate()
    te = te.merge(
        pd.read_csv(OUT / "lab/test_labels.csv", float_precision="round_trip"),
        on="IDpol",
        validate="one_to_one",
        sort=False,
    )
    names = enc.get_feature_names_out()
    pd.DataFrame(
        dict(
            feature=names,
            frequency_multiplier=np.exp(freq.coef_),
            severity_multiplier=np.exp(sev.coef_),
            direct_multiplier=np.exp(direct.coef_),
        )
    ).to_csv(OUT / "multipliers.csv", index=False)
    refs = dict(zip(cat, [str(c[0]) for c in enc.named_transformers_["cat"].categories_]))
    summary = dict(
        train=len(tr),
        test=len(te),
        train_loss=loss.sum(),
        test_loss=te.Loss.sum(),
        train_exposure=w.sum(),
        test_exposure=te.Exposure.sum(),
        scale=scales,
        references=refs,
        ols_nonpositive_before_floor=int((ols.predict(b) <= 0).sum()),
    )
    (OUT / "training.json").write_text(json.dumps(summary, indent=2))
    save_bundle(
        dict(
            encoder=enc,
            frequency=freq,
            severity=sev,
            direct=direct,
            ols=ols,
            tree=tree,
            scales=scales,
            mean=loss.sum() / w.sum(),
        )
    )

    # Paired bootstrap of fixed-model test deviance differences against the two-part GLM.
    # Explicit unit deviance for p=1.5, including y=0 by continuity.
    def unit(mu):
        y = (te.Loss / te.Exposure).to_numpy()
        return 4 * (np.sqrt(mu) + y / np.sqrt(mu) - 2 * np.sqrt(y))

    ref = unit(test_pred["Poisson x Gamma"] * scales["Poisson x Gamma"])
    labels = ["Direct Tweedie", "XGBoost x Gamma"]
    delta = np.column_stack([unit(test_pred[k] * scales[k]) - ref for k in labels])
    weights = te.Exposure.to_numpy()
    rng = np.random.default_rng(815)
    draws = []
    for _ in range(400):
        idx = rng.integers(0, len(te), len(te))
        draws.append(np.average(delta[idx], axis=0, weights=weights[idx]))
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    pd.DataFrame(
        dict(model=labels, delta=np.average(delta, axis=0, weights=weights), low95=lo, high95=hi)
    ).to_csv(OUT / "paired_bootstrap.csv", index=False)
    scores, groups = [], []
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, pred in test_pred.items():
        pred = pred * scales[k]
        ex, actual = te.Exposure, te.Loss
        u, v = curve(pred, ex, actual)
        gini = 1 - 2 * np.trapezoid(v, u)
        scores.append(
            [
                k,
                mean_tweedie_deviance(actual / ex, pred, sample_weight=ex, power=POWER),
                gini,
                np.dot(pred, ex) / actual.sum(),
                np.average(pred, weights=ex),
            ]
        )
        ax.plot(u, v, label=k, lw=1.4)
        frame = pd.DataFrame(dict(pred=pred, ex=ex, loss=actual, expected=pred * ex))
        frame["band"] = pd.qcut(pred, 10, duplicates="drop") if np.ptp(pred) > 0 else "All"
        for band, t in frame.groupby("band", observed=True):
            groups.append(
                [
                    k,
                    str(band),
                    len(t),
                    t.ex.sum(),
                    t.expected.sum() / t.ex.sum(),
                    t.loss.sum() / t.ex.sum(),
                ]
            )
    pd.DataFrame(
        scores,
        columns=["model", "tweedie_deviance", "gini", "predicted_over_observed", "annual_eur"],
    ).to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(
        groups,
        columns=["model", "score_band", "policies", "years", "predicted_rate", "observed_rate"],
    ).to_csv(OUT / "calibration.csv", index=False)
    ax.set(
        xlabel="Cumulative share of exposure (lowest predicted risk first)",
        ylabel="Cumulative share of paid losses",
        title="Held-out portfolio concentration",
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "lorenz.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fit()
