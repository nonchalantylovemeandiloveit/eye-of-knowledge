"""Smoke and regression tests for the Eye of Knowledge analysis pipeline."""
import unittest

import numpy as np
import pandas as pd

import analysis


class DatasetTests(unittest.TestCase):
    def test_included_dataset_has_expected_shape_and_target(self):
        df = analysis.load_data()
        self.assertEqual(len(df), 395)
        self.assertIn("G3", df.columns)
        self.assertTrue(df["G3"].between(0, 20).all())

    def test_invalid_previous_grade_is_rejected(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_previous_grade.csv"
            pd.DataFrame({"G1": [21], "G2": [11], "G3": [15]}).to_csv(
                path, sep=";", index=False
            )
            with self.assertRaisesRegex(RuntimeError, "G1"):
                analysis.load_data(path)

    def test_invalid_target_is_rejected(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            pd.DataFrame({"G1": [10], "G2": [11], "G3": [25]}).to_csv(
                path, sep=";", index=False
            )
            with self.assertRaises(RuntimeError):
                analysis.load_data(path)


class ModelingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = analysis.load_data()
        cls.bundle = analysis.run_analysis(cls.df)["bundle"]

    def test_split_is_reproducible_and_keeps_raw_columns(self):
        a = analysis.prepare(self.df, drop_grades=False)
        b = analysis.prepare(self.df, drop_grades=False)
        self.assertEqual(list(a[0].columns), list(b[0].columns))
        self.assertTrue(a[0].equals(b[0]))
        self.assertIn("school", a[0].columns)
        self.assertEqual(len(a[1]), 79)

    def test_pipeline_fits_and_predicts_valid_grades(self):
        X_train, X_test, y_train, _ = analysis.prepare(self.df)
        model = analysis.build_models(X_train)["Random Forest"]
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        self.assertEqual(len(predictions), len(X_test))
        self.assertTrue(np.isfinite(predictions).all())

    def test_prediction_bundle_uses_raw_input(self):
        bundle = self.bundle
        value = analysis.predict_grade(bundle, {"G1": 12, "G2": 13}, use_grades=True)
        self.assertTrue(0 <= value <= 20)
        value_without = analysis.predict_grade(bundle, {"studytime": 3}, use_grades=False)
        self.assertTrue(0 <= value_without <= 20)

    def test_prediction_rejects_unknown_feature_names(self):
        with self.assertRaisesRegex(ValueError, "Unknown prediction feature"):
            analysis.predict_grade(self.bundle, {"study_time": 3})

    def test_prediction_rejects_non_numeric_values_for_numeric_features(self):
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            analysis.predict_grade(self.bundle, {"studytime": "a lot"})

    def test_prediction_rejects_infinite_values(self):
        with self.assertRaisesRegex(ValueError, "finite number"):
            analysis.predict_grade(self.bundle, {"studytime": np.inf})


if __name__ == "__main__":
    unittest.main(verbosity=2)
