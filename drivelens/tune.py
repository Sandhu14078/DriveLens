"""Select tree complexity using training policies only. Never read the outer test CSVs here."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor
from sklearn.metrics import mean_poisson_deviance, mean_tweedie_deviance
from sklearn.model_selection import KFold

from .portfolio import OUT, design
from .train import GLM_OPTIONS, POWER, frequency_tree, make_encoder

LAB = OUT / "lab"
DEPTHS = (1, 3, 7)
ROUNDS = (5, 50, 140, 350)
FOLD_SEED = 707


def losses(p, rate, annual):
    exposure = p.Exposure
    return (
        mean_poisson_deviance(p.Paid / exposure, rate, sample_weight=exposure),
        mean_tweedie_deviance(p.Loss / exposure, annual, sample_weight=exposure, power=POWER),
    )


def evaluate_fold(fit, valid, fold):
    x = design(fit)
    enc = make_encoder(x)
    a = enc.fit_transform(x)
    b = enc.transform(design(valid))
    paid = fit.Paid.to_numpy() > 0
    gamma = GammaRegressor(**GLM_OPTIONS).fit(
        a[paid], fit.Loss[paid] / fit.Paid[paid], sample_weight=fit.Paid[paid]
    )
    sa, sb = gamma.predict(a), gamma.predict(b)
    results = []
    for depth in DEPTHS:
        # A prefix contains exactly the trees that would have been fitted at this checkpoint.
        tree = frequency_tree(depth, max(ROUNDS))
        tree.fit(a, fit.Paid / fit.Exposure, sample_weight=fit.Exposure)
        for rounds in ROUNDS:
            fa = tree.predict(a, iteration_range=(0, rounds))
            fb = tree.predict(b, iteration_range=(0, rounds))
            scale = fit.Loss.sum() / np.dot(fit.Exposure, fa * sa)
            train_freq, train_loss = losses(fit, fa, fa * sa * scale)
            val_freq, val_loss = losses(valid, fb, fb * sb * scale)
            results.append(
                dict(
                    fold=fold,
                    depth=depth,
                    trees=rounds,
                    fit_rows=len(fit),
                    validation_rows=len(valid),
                    train_poisson=train_freq,
                    validation_poisson=val_freq,
                    train_tweedie=train_loss,
                    validation_tweedie=val_loss,
                    calibration=scale,
                )
            )
    return results


def tune():
    train = pd.read_csv(LAB / "train.csv", float_precision="round_trip")
    if len(train) != 542410 or not train.IDpol.is_unique or train.isna().any().any():
        raise ValueError("Incomplete training file. Run python -m drivelens.prepare before tuning.")
    folds = KFold(3, shuffle=True, random_state=FOLD_SEED)
    results = []
    assignments = np.zeros(len(train), dtype=int)
    for i, (a, b) in enumerate(folds.split(train), 1):
        print(f"Fold {i} of 3, {len(a)} fit and {len(b)} validation policies", flush=True)
        assignments[b] = i
        results.extend(evaluate_fold(train.iloc[a], train.iloc[b], i))
    pd.DataFrame(dict(IDpol=train.IDpol, validation_fold=assignments)).to_csv(
        LAB / "folds.csv", index=False
    )
    frame = pd.DataFrame(results)
    frame.to_csv(LAB / "cv_folds.csv", index=False)
    keys = ["depth", "trees"]
    metrics = ["train_poisson", "validation_poisson", "train_tweedie", "validation_tweedie"]
    grouped = frame.groupby(keys)
    table = grouped[metrics].mean()
    table["sd_validation_poisson"] = grouped.validation_poisson.std()
    table["poisson_gap"] = table.validation_poisson - table.train_poisson
    table = table.reset_index().sort_values(["validation_poisson", *keys])
    table.to_csv(LAB / "cv_summary.csv", index=False)
    winner = table.iloc[0]
    choice = {
        "depth": int(winner.depth),
        "trees": int(winner.trees),
        "fold_seed": FOLD_SEED,
        "rule": "Minimum mean validation Poisson deviance, then shallower and fewer trees",
        "training_policies": len(train),
    }
    (LAB / "selection.json").write_text(json.dumps(choice, indent=2))
    print(table.round(6).to_string(index=False))
    return table


if __name__ == "__main__":
    tune()
