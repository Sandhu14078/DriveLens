"""Produce a visible audit trail and an analysis table from both full Kaggle CSVs."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .portfolio import FEATURES, OUT, design, portfolio, read_csv_source

LAB = OUT / "lab"


def describe_raw():
    rows = []
    for name in ("freq", "sev"):
        raw = read_csv_source(name)
        for field, series in raw.items():
            row = dict(
                table=name,
                field=field,
                dtype=str(series.dtype),
                rows=len(raw),
                missing=series.isna().sum(),
                distinct=series.nunique(),
            )
            if pd.api.types.is_numeric_dtype(series):
                row.update(minimum=series.min(), maximum=series.max())
            rows.append(row)
    pd.DataFrame(rows).to_csv(LAB / "raw_profile.csv", index=False)


def explore(train, payments):
    # Explore only the development sample. The whole-file audit is separate.
    numeric = train.select_dtypes(include="number").drop(columns="IDpol")
    numeric.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.95, 0.99]).T.to_csv(
        LAB / "numeric_summary.csv"
    )
    numeric.corr(method="spearman").to_csv(LAB / "rank_correlations.csv")
    train.ClaimNb.value_counts().sort_index().rename("policies").to_csv(LAB / "reported_counts.csv")
    y = payments.loc[payments.IDpol.isin(train.IDpol), "ClaimAmount"]
    y.describe(percentiles=[0.5, 0.9, 0.95, 0.99, 0.999]).to_csv(LAB / "payment_summary.csv")
    y.value_counts().head(20).rename("rows").to_csv(LAB / "common_amounts.csv")
    risk = design(train)
    risk["Density"] = pd.cut(train.Density, [0, 100, 500, 2000, 10000, np.inf]).astype(str)
    tables = []
    for key in FEATURES:
        group = train.groupby(risk[key]).agg(
            policies=("IDpol", "size"),
            years=("Exposure", "sum"),
            reported=("ClaimNb", "sum"),
            payments=("Paid", "sum"),
            loss=("Loss", "sum"),
        )
        group["payments_per_year"] = group.payments / group.years
        group["eur_per_payment"] = group.loss / group.payments.replace(0, np.nan)
        group["eur_per_year"] = group.loss / group.years
        group["field"] = key
        tables.append(group.rename_axis("level").reset_index())
    pd.concat(tables, ignore_index=True).to_csv(LAB / "segment_rates.csv", index=False)
    sample = train.iloc[:20]
    engineered = design(sample).add_suffix("_feature")
    pd.concat([sample[["IDpol"] + FEATURES], engineered], axis=1).to_csv(
        LAB / "feature_examples.csv", index=False
    )
    top = y.nlargest(int(np.ceil(len(y) * 0.01)))
    return dict(
        training_payments=len(y),
        zero_paid_policies=int(train.Paid.eq(0).sum()),
        largest_one_percent_rows=len(top),
        largest_one_percent_share=top.sum() / y.sum(),
        median_payment=y.median(),
        mean_payment=y.mean(),
        max_payment=y.max(),
        vehicle_age_100=int(train.VehAge.eq(100).sum()),
        short_terms=int(train.Exposure.lt(0.01).sum()),
    )


def prepare():
    LAB.mkdir(exist_ok=True)
    describe_raw()
    p, payments = portfolio(log=LAB)
    train, test = train_test_split(p, test_size=0.2, random_state=42)
    # Keep outcomes separate until predictions have been written.
    train.to_csv(LAB / "train.csv", index=False)
    test[["IDpol", *FEATURES, "Exposure"]].to_csv(LAB / "test_inputs.csv", index=False)
    test[["IDpol", "ClaimNb", "Paid", "Loss"]].to_csv(LAB / "test_labels.csv", index=False)
    p.assign(split=np.where(p.IDpol.isin(train.IDpol), "train", "test")).to_csv(
        LAB / "clean_policies.csv", index=False
    )
    audit = explore(train, payments)
    audit.update(
        train=len(train),
        test=len(test),
        repeated_payment_rows_after_first=int(read_csv_source("sev").duplicated().sum()),
    )
    (LAB / "exploration.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    prepare()
