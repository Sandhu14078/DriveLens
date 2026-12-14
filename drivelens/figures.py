"""Exploratory distributions, model complexity and held-out calibration."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .portfolio import OUT, read_csv_source
from .prepare import LAB

GREEN, GOLD, BLUE = "#136458", "#c56a30", "#34619a"
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "font.size": 10,
        "text.color": "#173b39",
        "axes.labelcolor": "#173b39",
        "axes.edgecolor": "#a9bfbd",
        "axes.titleweight": "bold",
    }
)


def save(fig, name):
    fig.tight_layout(pad=1.4)
    fig.savefig(LAB / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def eda():
    train = pd.read_csv(LAB / "train.csv")
    payments = read_csv_source("sev")
    paid = payments.loc[payments.IDpol.isin(train.IDpol), "ClaimAmount"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.3))
    ax, bx, cx, dx = axs.flat
    ax.hist(train.Exposure, bins=np.arange(0, 2.11, 0.1), color=GREEN)
    ax.set(title="A   Coverage length", xlabel="Years of exposure", ylabel="Training policies")
    ax.ticklabel_format(style="plain", axis="y")
    counts = train.Paid.clip(upper=3).value_counts().sort_index()
    bx.bar(["0", "1", "2", "3+"], counts, color=[GREEN, BLUE, BLUE, BLUE])
    bx.set(
        title="B   Payments per policy",
        xlabel="Matched payment rows",
        ylabel="Policies (log scale)",
        yscale="log",
    )
    cx.hist(paid, bins=np.geomspace(paid.min(), paid.max(), 45), color=BLUE)
    cx.axvline(paid.median(), color=GOLD, linewidth=2, label="Median")
    cx.set(
        xscale="log",
        yscale="log",
        title="C   Positive payments",
        xlabel="EUR (log scale)",
        ylabel="Rows (log scale)",
    )
    cx.legend(frameon=False)
    band = pd.read_csv(LAB / "segment_rates.csv")
    band = band[band.field == "DrivAge"].set_index("level")
    order = [
        "(-inf, 24.0]",
        "(24.0, 34.0]",
        "(34.0, 49.0]",
        "(49.0, 64.0]",
        "(64.0, 74.0]",
        "(74.0, inf]",
    ]
    dx.bar(
        ["18–24", "25–34", "35–49", "50–64", "65–74", "75+"],
        100 * band.loc[order, "payments_per_year"],
        color=GREEN,
    )
    dx.set(
        title="D   Unadjusted payment frequency",
        xlabel="Driver age in years",
        ylabel="Rows per 100 policy-years",
    )
    save(fig, "exploration.png")


def comparison():
    cv = pd.read_csv(LAB / "cv_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    for ax, metric, title in zip(
        axes, ["train_poisson", "validation_poisson"], ["Training", "Validation"]
    ):
        for color, (depth, scores) in zip([BLUE, GREEN, GOLD], cv.groupby("depth")):
            scores = scores.sort_values("trees")
            ax.plot(scores.trees, scores[metric], marker="o", color=color, label=f"Depth {depth}")
        ax.set(title=title, xlabel="Number of trees", xticks=sorted(cv.trees.unique()))
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Mean Poisson deviance")
    axes[0].legend(frameon=False, fontsize=9)
    winner = cv.iloc[0]
    axes[1].scatter(
        winner.trees, winner.validation_poisson, s=140, facecolors="none", edgecolors=GREEN
    )
    save(fig, "complexity.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    baseline = pd.read_csv(OUT / "calibration.csv")
    for ax, frame, title in zip(
        axes,
        [baseline[baseline.model == "Poisson x Gamma"], pd.read_csv(LAB / "tuned_calibration.csv")],
        ["Poisson × Gamma", "Tuned XGBoost × Gamma"],
    ):
        groups = np.arange(1, len(frame) + 1)
        ax.plot(groups, frame.predicted_rate, color=GREEN, marker="o", label="Predicted")
        ax.plot(groups, frame.observed_rate, color=GOLD, marker="o", label="Observed")
        ax.set(
            xticks=groups,
            xlabel="Group by predicted risk (low to high)",
            title=title,
            ylim=(0, None),
        )
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("EUR per policy-year")
    axes[0].legend(frameon=False)
    save(fig, "groups.png")


if __name__ == "__main__":
    eda()
    comparison()
