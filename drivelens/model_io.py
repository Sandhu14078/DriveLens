"""Keep the fitted tree in XGBoost's model format inside the trusted bundle."""

import joblib
from xgboost import XGBRegressor

from .portfolio import OUT


def save_bundle(models, path=OUT / "models.joblib"):
    payload = models.copy()
    tree = payload.pop("tree")
    payload["tree_ubj"] = tree.get_booster().save_raw(raw_format="ubj")
    joblib.dump(payload, path, compress=3)


def load_bundle(path=OUT / "models.joblib"):
    models = joblib.load(path)
    if "tree_ubj" in models:
        tree = XGBRegressor(objective="count:poisson", n_jobs=2)
        tree.load_model(models.pop("tree_ubj"))
        models["tree"] = tree
    return models
