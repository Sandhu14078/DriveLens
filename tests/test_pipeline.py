"""Integration tests for the complete Kaggle -> OpenML -> CV -> held-out workflow."""

import json
import unittest

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import mean_tweedie_deviance
from sklearn.model_selection import KFold

from drivelens.evaluation import TUNED, training_inputs
from drivelens.portfolio import FEATURES, OUT, read_csv_source
from drivelens.predict import score
from drivelens.tune import DEPTHS, FOLD_SEED, LAB, ROUNDS


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = training_inputs()

    def test_source_and_adjustments(self):
        for key, count in (("freq", 678013), ("sev", 26639)):
            data = read_csv_source(key)
            self.assertEqual(len(data), count)
            self.assertFalse(data.isna().any().any())
        regions = pd.read_csv(LAB / "region_mapping.csv")
        self.assertEqual(regions.policies.sum(), 678013)
        self.assertEqual((regions.Kaggle.nunique(), regions.OpenML.nunique()), (21, 22))
        precision = pd.read_csv(LAB / "exposure_corrections.csv")
        self.assertEqual(len(precision), 6877)
        self.assertLessEqual((precision.csv_years - precision.openml_years).abs().max(), 5e-10)
        self.assertEqual(len(pd.read_csv(LAB / "unmatched_payments.csv")), 195)
        self.assertEqual(len(pd.read_csv(LAB / "count_disagreements.csv")), 9117)

    def test_complete_split_and_labels(self):
        clean = pd.read_csv(LAB / "clean_policies.csv", float_precision="round_trip")
        labels = pd.read_csv(LAB / "test_labels.csv", float_precision="round_trip")
        self.assertTrue(clean.IDpol.is_unique)
        self.assertFalse(clean.isna().any().any())
        self.assertEqual(set(self.test), {"IDpol", *FEATURES, "Exposure"})
        self.assertEqual(len(self.train) + len(self.test), len(clean))
        self.assertFalse(set(self.train.IDpol).intersection(self.test.IDpol))
        combined = self.test.merge(labels, on="IDpol", validate="one_to_one")
        for tag, frame in (("train", self.train), ("test", combined)):
            expected = (
                clean[clean.split == tag].drop(columns="split").set_index("IDpol").sort_index()
            )
            pd.testing.assert_frame_equal(
                expected, frame.set_index("IDpol").sort_index(), check_like=True, check_exact=True
            )

    def test_selection_and_folds(self):
        folds = pd.read_csv(LAB / "folds.csv")
        np.testing.assert_array_equal(folds.IDpol, self.train.IDpol)
        for i, (_, b) in enumerate(
            KFold(3, shuffle=True, random_state=FOLD_SEED).split(self.train), 1
        ):
            np.testing.assert_array_equal(np.flatnonzero(folds.validation_fold == i), b)
        scores = pd.read_csv(LAB / "cv_folds.csv")
        self.assertEqual(len(scores), len(DEPTHS) * len(ROUNDS) * 3)
        self.assertTrue((scores.fit_rows + scores.validation_rows == len(self.train)).all())
        self.assertFalse(scores.duplicated(["depth", "trees", "fold"]).any())
        best = scores.groupby(["depth", "trees"]).validation_poisson.mean().idxmin()
        selected = json.loads((LAB / "tuned.json").read_text())
        self.assertEqual(best, (selected["depth"], selected["trees"]))

    def test_all_predictions_and_tuned_error(self):
        frozen = pd.read_csv(LAB / "test_predictions.csv")
        np.testing.assert_array_equal(self.test.IDpol, frozen.IDpol)
        calculated = score(self.test, tuned=True)
        for col in calculated.filter(regex=" annual EUR$"):
            np.testing.assert_allclose(
                calculated[col], frozen[col.removesuffix(" annual EUR")], rtol=1e-6
            )
        labels = pd.read_csv(LAB / "test_labels.csv")
        joined = frozen.merge(labels, on="IDpol", validate="one_to_one")
        self.assertEqual(len(joined), 135603)
        scores = pd.read_csv(LAB / "test_metrics.csv").set_index("model")
        self.assertEqual(len(scores), 6)
        for name in scores.index:
            dev = mean_tweedie_deviance(
                joined.Loss / joined.Exposure,
                joined[name],
                sample_weight=joined.Exposure,
                power=1.5,
            )
            self.assertAlmostEqual(dev, scores.loc[name, "deviance"], places=6)
        bands = pd.read_csv(LAB / "tuned_calibration.csv")
        self.assertEqual(bands.policies.sum(), len(joined))
        self.assertAlmostEqual(bands.observed.sum(), joined.Loss.sum(), places=4)
        self.assertAlmostEqual(bands.predicted.sum(), joined[TUNED] @ joined.Exposure, places=4)

    def test_output_integrity(self):
        for path in OUT.rglob("*.csv"):
            with self.subTest(file=path.name):
                self.assertNotIn(b"\x00", path.read_bytes())
        for path in OUT.rglob("*.png"):
            with Image.open(path) as image:
                image.verify()


if __name__ == "__main__":
    unittest.main()
