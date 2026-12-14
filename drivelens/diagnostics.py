"""Distribution checks use training policies only. Amount distributions have location zero."""

import matplotlib
import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .portfolio import OUT, portfolio

DISTS = {"Gamma": stats.gamma, "Inverse Gaussian": stats.invgauss, "Log-normal": stats.lognorm}


def run():
    p, s = portfolio()
    tr, _ = train_test_split(p, test_size=0.2, random_state=42)
    # Group identical exposure-count pairs as a lossless likelihood speedup.
    g = tr.groupby(["Exposure", "ClaimNb"]).size().reset_index(name="weight")
    g.to_csv(OUT / "count_cells.csv", index=False)
    e, k, w = g.to_numpy().T
    rate = np.dot(k, w) / np.dot(e, w)
    lp = np.dot(w, stats.poisson.logpmf(k, e * rate))

    def nb_nll(z):
        r, size = np.exp(z)
        return -np.dot(w, stats.nbinom.logpmf(k, size, size / (size + r * e)))

    fit = optimize.minimize(
        nb_nll, [np.log(rate), -1], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-8}
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    r, size = np.exp(fit.x)
    lr = max(0, 2 * (-fit.fun - lp))
    pd.DataFrame(
        [
            ["Poisson", rate, 0, lp, 2 - 2 * lp, np.nan, np.nan],
            [
                "Negative binomial",
                r,
                1 / size,
                -fit.fun,
                4 + 2 * fit.fun,
                lr,
                0.5 * stats.chi2.sf(lr, 1),
            ],
        ],
        columns=["family", "annual_rate", "alpha", "loglik", "AIC", "LR", "boundary_p"],
    ).to_csv(OUT / "count_fits.csv", index=False)
    y = s.loc[s.IDpol.isin(tr.IDpol), "ClaimAmount"].to_numpy()
    pd.DataFrame({"eur": y}).to_csv(OUT / "train_amounts.csv", index=False)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    probs = (np.arange(len(y)) + 0.5) / len(y)
    for ax, (name, d) in zip(axes, DISTS.items()):
        shape, loc, scale = d.fit(y, floc=0)
        params = (shape, loc, scale)
        ll = d.logpdf(y, *params).sum()
        ks = stats.kstest(y, d.cdf, args=params).statistic
        rng = np.random.default_rng(214)
        exceed = 0
        for _ in range(199):
            v = d.rvs(*params, size=len(y), random_state=rng)
            sim_params = d.fit(v, floc=0)
            exceed += stats.kstest(v, d.cdf, args=sim_params).statistic >= ks
        rows.append([name, shape, scale, ll, 4 - 2 * ll, ks, (exceed + 1) / 200])
        theoretical = d.ppf(probs, *params)
        ax.scatter(theoretical, np.sort(y), s=3, alpha=0.5)
        bounds = [min(theoretical.min(), y.min()), max(theoretical.max(), y.max())]
        ax.plot(bounds, bounds, color="black", lw=0.8)
        ax.set(xscale="log", yscale="log", title=name, xlabel="Fitted quantile (EUR)")
    axes[0].set_ylabel("Observed quantile (EUR)")
    fig.tight_layout()
    fig.savefig(OUT / "qq.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(
        rows, columns=["family", "shape", "scale", "loglik", "AIC", "KS", "bootstrap_p"]
    ).to_csv(OUT / "severity_fits.csv", index=False)


if __name__ == "__main__":
    run()
