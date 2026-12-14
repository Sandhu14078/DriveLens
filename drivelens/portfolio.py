"""Reconcile Kaggle CSVs against OpenML and construct a paid-loss portfolio."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .download import ARFF_HASHES, CSV_HASHES, check

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
FEATURES = [
    "Area",
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "VehBrand",
    "VehGas",
    "Density",
    "Region",
]
BANDS = {
    "DrivAge": [24, 34, 49, 64, 74],
    "VehAge": [0, 4, 9, 14],
    "VehPower": [5, 7, 9, 12],
    "BonusMalus": [50, 64, 79, 99, 119],
}
# Observed training ranges plus the original simulator's coverage limits in years.
LIMITS = {
    "DrivAge": [18, 100],
    "VehAge": [0, 100],
    "VehPower": [4, 15],
    "BonusMalus": [50, 230],
    "Density": [1, 27000],
    "Exposure": [0.001, 2.01],
}


def read_table(kind):
    path = ROOT / "data" / f"freMTPL2{kind}.arff.gz"
    with gzip.open(path, "rb") as f:
        check(f.read(), ARFF_HASHES[kind], path.name)
    names = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.lower().startswith("@attribute"):
                names.append(line.split()[1])
            if line.strip().lower() == "@data":
                break
        return pd.read_csv(f, names=names, quotechar="'")


def read_csv_source(kind):
    path = ROOT / "data" / "raw" / f"freMTPL2{kind}.csv"
    check(path.read_bytes(), CSV_HASHES[kind], path.name)
    return pd.read_csv(path)


def reconcile(f, s, *, log=None):
    """Cross-check unchanged columns, then restore two fields by policy key."""
    if f.isna().any().any() or s.isna().any().any() or not f.IDpol.is_unique:
        raise ValueError("Missing raw cells or repeated policy keys")
    if not (f.Exposure.gt(0).all() and s.ClaimAmount.gt(0).all() and f.ClaimNb.ge(0).all()):
        raise ValueError("Invalid exposure, payment or count")
    ref = read_table("freq")
    if len(f) != len(ref) or not ref.IDpol.is_unique or not f.IDpol.isin(ref.IDpol).all():
        raise ValueError("Policy keys disagree across releases")
    ref = ref.set_index("IDpol").loc[f.IDpol].reset_index()
    other = f.columns.difference(["Region", "Exposure"])
    pd.testing.assert_frame_equal(f[other], ref[other], check_dtype=False, check_exact=True)
    pd.testing.assert_frame_equal(s, read_table("sev"), check_dtype=False, check_exact=True)
    delta = (ref.Exposure - f.Exposure).abs()
    if delta.max() > 5e-10:
        raise ValueError("Exposure discrepancy exceeds CSV rounding tolerance")
    if log is not None:
        pairs = pd.DataFrame({"Kaggle": f.Region, "OpenML": ref.Region})
        pairs.value_counts().rename("policies").to_csv(log / "region_mapping.csv")
        detail = pd.DataFrame(
            {"IDpol": f.IDpol, "csv_years": f.Exposure, "openml_years": ref.Exposure}
        )
        detail[delta > 0].to_csv(log / "exposure_corrections.csv", index=False)
    return f.assign(Region=ref.Region, Exposure=ref.Exposure), s


def portfolio(*, write_audit=True, log=None):
    f, s = reconcile(read_csv_source("freq"), read_csv_source("sev"), log=log)
    matched = s.IDpol.isin(f.IDpol)
    if log is not None:
        s.loc[~matched].to_csv(log / "unmatched_payments.csv", index=False)
        s.loc[s.duplicated(keep=False)].to_csv(log / "repeat_candidates.csv", index=False)
    agg = s[matched].groupby("IDpol").ClaimAmount.agg(Paid="size", Loss="sum")
    p = f.join(agg, on="IDpol", validate="one_to_one").fillna({"Loss": 0, "Paid": 0})
    p["Paid"] = p.Paid.astype(int)
    audit = dict(
        policies=len(p),
        payouts=len(s),
        unmatched_rows=int((~matched).sum()),
        unmatched_ids=int(s.loc[~matched, "IDpol"].nunique()),
        unmatched_euros=s.loc[~matched, "ClaimAmount"].sum(),
        count_disagreements=int((p.ClaimNb != p.Paid).sum()),
        long_exposure=int((p.Exposure > 1).sum()),
        exposure_years=p.Exposure.sum(),
        paid_claims=int(p.Paid.sum()),
        reported_claims=int(p.ClaimNb.sum()),
        zero_paid_share=(p.Paid == 0).mean(),
        matched_loss=p.Loss.sum(),
        max_payout=s[matched].ClaimAmount.max(),
        top_one_percent_loss=s[matched]
        .ClaimAmount.nlargest(int(np.ceil(matched.sum() * 0.01)))
        .sum()
        / p.Loss.sum(),
    )
    if (
        len(p) != len(f)
        or p.Paid.sum() != matched.sum()
        or not np.isclose(p.Loss.sum(), s.loc[matched, "ClaimAmount"].sum(), rtol=0, atol=0.005)
    ):
        raise ValueError("Join did not conserve policies, payment rows and euros")
    if log is not None:
        p.loc[p.ClaimNb != p.Paid, ["IDpol", "ClaimNb", "Paid", "Loss"]].to_csv(
            log / "count_disagreements.csv", index=False
        )
    if write_audit:
        (OUT / "audit.json").write_text(json.dumps(audit, indent=2))
    return p, s[matched]


def design(df):
    x = df[FEATURES].copy()
    for col, edges in BANDS.items():
        x[col] = pd.cut(x[col], [-np.inf, *edges, np.inf]).astype(str)
    x["Density"] = np.log1p(x.Density)
    return x
