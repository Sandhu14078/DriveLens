"""Regression checks against the supplied French portfolio. No fitting or output writes."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_tweedie_deviance
from sklearn.model_selection import train_test_split

from drivelens.export import group_evidence, project_data
from drivelens.model_io import load_bundle, save_bundle
from drivelens.portfolio import LIMITS, OUT, ROOT, design, portfolio
from drivelens.predict import score, validate
from drivelens.train import curve


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = pd.read_csv(ROOT / "examples/policy.csv")
        cls.bundle = load_bundle()

    def test_reference_and_term(self):
        frame = pd.concat([self.sample] * 2, ignore_index=True)
        frame["Exposure"] = [1.0, 0.5]
        out = score(frame)
        annual = out.filter(regex=" annual EUR$").to_numpy()
        np.testing.assert_allclose(annual, [[104.73, 100.38, 129.02]] * 2, atol=0.005)
        np.testing.assert_allclose(out.filter(regex=" term EUR$"), annual * [[1], [0.5]])
        expected = out["Expected payout rows in term"]
        self.assertAlmostEqual(expected.iloc[1], expected.iloc[0] / 2)
        np.testing.assert_allclose(out["Poisson probability of any payout"], 1 - np.exp(-expected))

    def test_outcomes_excluded(self):
        frame = pd.concat([self.sample] * 2, ignore_index=True)
        for col in ["IDpol", "ClaimNb", "Loss", "Paid", "ClaimAmount"]:
            frame[col] = [0, 99999]
        annual = score(frame).filter(regex=" annual EUR$").to_numpy()
        np.testing.assert_array_equal(annual[0], annual[1])

    def test_bad_rows(self):
        enc = self.bundle["encoder"]
        with self.assertRaisesRegex(ValueError, "Missing.*Area"):
            validate(self.sample.drop(columns="Area"), enc)
        with self.assertRaisesRegex(ValueError, "at least one"):
            validate(self.sample.iloc[:0], enc)
        invalid = [
            ("Region", "XX"),
            ("Area", None),
            ("Density", np.inf),
            ("BonusMalus", "oops"),
            ("DrivAge", 24.5),
            ("Exposure", np.nan),
        ]
        for key, (lo, hi) in LIMITS.items():
            invalid.extend([(key, lo - 1), (key, hi + 1)])
        for key, value in invalid:
            with self.subTest(key=key, value=value):
                frame = pd.concat([self.sample] * 2, ignore_index=True)
                frame["Exposure"] = 1.0
                frame[key] = frame[key].astype(object)
                frame.loc[1, key] = value
                with self.assertRaisesRegex(ValueError, "row 2: .*" + key):
                    validate(frame, enc)

    def test_model_round_trip(self):
        z = self.bundle["encoder"].transform(design(self.sample))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "roundtrip.joblib"
            save_bundle(self.bundle, path)
            np.testing.assert_array_equal(
                load_bundle(path)["tree"].predict(z), self.bundle["tree"].predict(z)
            )

    def test_bootstrap_keeps_terms_paired(self):
        years = np.array([0.5, 1.0, 2.0])
        evidence = group_evidence(20 * years, years, np.random.default_rng(7))
        self.assertEqual(evidence, dict(low=20.0, high=20.0, zero=0))


class PortfolioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p, paid = portfolio(write_audit=False)
        cls.train, cls.test = train_test_split(p, test_size=0.2, random_state=42)
        cls.paid = paid
        cls.bundle = load_bundle()

    def test_reconcile_and_split(self):
        tr, te = self.train, self.test
        self.assertEqual((len(tr), len(te)), (542410, 135603))
        self.assertTrue(pd.Index(tr.IDpol).intersection(te.IDpol).empty)
        self.assertEqual(tr.Paid.sum() + te.Paid.sum(), len(self.paid))
        self.assertAlmostEqual(tr.Loss.sum() + te.Loss.sum(), self.paid.ClaimAmount.sum(), places=5)
        self.assertAlmostEqual(te.Loss.sum(), 11868103.84, places=2)
        self.assertEqual(tr.ClaimNb.sum() + te.ClaimNb.sum(), 36102)
        self.assertEqual(len(self.paid), 26444)

    def test_distribution_sources(self):
        cells = self.train.groupby(["Exposure", "ClaimNb"]).size().reset_index(name="weight")
        pd.testing.assert_frame_equal(cells, pd.read_csv(OUT / "count_cells.csv"))
        actual = self.paid.loc[self.paid.IDpol.isin(self.train.IDpol), "ClaimAmount"]
        np.testing.assert_allclose(actual, pd.read_csv(OUT / "train_amounts.csv").eur)

    def test_calibration_totals_and_fixed_scores(self):
        m = self.bundle
        scores = pd.read_csv(OUT / "scores.csv").set_index("model")
        bands = pd.read_csv(OUT / "calibration.csv")
        for p in [self.train, self.test]:
            z = m["encoder"].transform(design(p))
            sev = m["severity"].predict(z)
            predictions = {
                "Portfolio mean": np.full(len(p), m["mean"]),
                "Linear regression": np.maximum(1, m["ols"].predict(z)),
                "Poisson x Gamma": m["frequency"].predict(z) * sev,
                "Direct Tweedie": m["direct"].predict(z),
                "XGBoost x Gamma": m["tree"].predict(z) * sev,
            }
            for name, raw in predictions.items():
                annual = raw * m["scales"][name]
                estimated = np.dot(annual, p.Exposure)
                if p is self.train:
                    np.testing.assert_allclose(estimated, p.Loss.sum(), rtol=1e-7)
                    continue
                x, y = curve(annual, p.Exposure, p.Loss)
                dev = mean_tweedie_deviance(
                    p.Loss / p.Exposure, annual, power=1.5, sample_weight=p.Exposure
                )
                np.testing.assert_allclose(
                    [
                        dev,
                        1 - 2 * np.trapezoid(y, x),
                        estimated / p.Loss.sum(),
                        estimated / p.Exposure.sum(),
                    ],
                    scores.loc[name],
                    atol=1e-6,
                )
                b = bands[bands.model == name]
                self.assertEqual(b.policies.sum(), len(p))
                np.testing.assert_allclose(
                    [b.years.sum(), b.years @ b.predicted_rate, b.years @ b.observed_rate],
                    [p.Exposure.sum(), estimated, p.Loss.sum()],
                )

    def test_browser_model(self):
        script = (ROOT / "assets/model.js").read_text(encoding="utf-8").strip()
        data = json.loads(script.removeprefix("const data=").removesuffix(";"))
        rebuilt = project_data()
        self.assertEqual(data["cuts"], rebuilt["cuts"])
        self.assertEqual(data["shortcuts"], rebuilt["shortcuts"])
        self.assertEqual(data["cases"], rebuilt["cases"])
        for key in ["frequency", "severity", "direct"]:
            np.testing.assert_allclose(
                data["fit"][key]["weights"], rebuilt["fit"][key]["weights"], atol=1e-6
            )


if __name__ == "__main__":
    unittest.main()
