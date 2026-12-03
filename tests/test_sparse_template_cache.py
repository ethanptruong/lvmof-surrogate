"""Sparse template storage parity, payload bounds and downstream RF/LFBO parity."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import bo_featurize
from test_target_template_cache import builder, finite_random_bits, recipes
from test_batched_recipe_preparation import make_builder, singleton_values, source_fixture
from test_lazy_candidate_features import namespace


class SparseTemplateCacheTests(unittest.TestCase):
    def assert_budget(self, feature_builder):
        base = feature_builder._template_base
        total = 0 if base is None else len(base)
        total += sum(feature_builder._template_payload_bytes(entry) for entry in feature_builder._templates.values())
        self.assertEqual(feature_builder.template_cache_bytes_, total)
        self.assertLessEqual(total, feature_builder.cache_bytes)
        self.assertLessEqual(len(feature_builder._templates), feature_builder.cache_rows)

    def test_sparse_hits_preserve_all_bits_without_decompression_or_new_working_row(self):
        width = 152866
        feature_builder = builder(width, cache_bytes=64 * 1024 * 1024,
                                  process=("temperature_k", "reaction_hours"))
        base = np.zeros(width, dtype=np.uint64)
        base[:8] = [0, 0x8000000000000000, 0x7FF8000000000042, 0xFFF8000000000123,
                    1, 0x7FEFFFFFFFFFFFFF, 0x3FF0000000000000, 0xBFF0000000000000]
        calls = []

        def assemble(*args, process_values, **kwargs):
            dose = int(process_values["equivalents"])
            calls.append(dose)
            bits = base.copy()
            if dose:
                bits[0] = 0x8000000000000000
                bits[2] = 0x7FF8000000000300 + dose
                bits[70000] = np.float64(dose).view(np.uint64)
                bits[width - 4] = 0xFFF8000000000300 + dose
            return bits.view(np.float64), ["one warning"]

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble), \
             patch.object(bo_featurize.zlib, "compress", side_effect=AssertionError("Sparse compression")), \
             patch.object(bo_featurize.zlib, "decompress", side_effect=AssertionError("Sparse decompression")):
            expected = feature_builder(recipes(0., 1., temperature_k=333., reaction_hours=np.nan))
            original_base = feature_builder._template_base
            actual = feature_builder(recipes(1., 0., temperature_k=355., reaction_hours=96.))
            np.testing.assert_array_equal(actual[:, :-2].view(np.uint64), expected[::-1, :-2].view(np.uint64))
            np.testing.assert_array_equal(actual[:, -2:], [[355., 96.], [355., 96.]])
            out = np.empty(width, dtype=np.float64)
            with patch.object(bo_featurize.np, "empty", side_effect=AssertionError("Extra output allocation")):
                self.assertIs(feature_builder._recall_template((1., 2.), out=out), out)
            np.testing.assert_array_equal(out[:-2].view(np.uint64), expected[1, :-2].view(np.uint64))
        self.assertEqual(calls, [0, 1])
        self.assertIsInstance(original_base, bytes)
        self.assertIs(feature_builder._template_base, original_base)
        self.assertFalse(np.frombuffer(original_base, dtype=np.uint64).flags.writeable)
        self.assertEqual(feature_builder.template_cache_bytes_, width * 8 + 4 * 12)
        self.assertEqual(feature_builder.warnings_, ["one warning"])
        self.assert_budget(feature_builder)

    def test_all_missing_rows_and_zero_dose_are_reconstructed_without_nan_arithmetic(self):
        width = 1024
        feature_builder = builder(width, cache_bytes=65536)
        first = np.full(width, np.uint64(0x7FF8000000000042), dtype=np.uint64)
        second = first.copy()
        second[[0, 9, 300]] = [0, 0x8000000000000000, 0xFFF8000000000011]
        with patch.object(bo_featurize, "_assemble_target", side_effect=lambda *args, process_values, **kw:
                ((first if process_values["equivalents"] == 0. else second).view(np.float64), [])):
            expected = feature_builder(recipes(0., 1.))
            actual = feature_builder(recipes(1., 0.))
        np.testing.assert_array_equal(expected[0].view(np.uint64), first)
        np.testing.assert_array_equal(expected[1].view(np.uint64), second)
        np.testing.assert_array_equal(actual.view(np.uint64), expected[::-1].view(np.uint64))
        self.assert_budget(feature_builder)

    def test_base_survives_its_key_eviction_and_owns_noncontiguous_input_bytes(self):
        backing = finite_random_bits(2048)
        source = backing[::2]
        original = source.copy()
        feature_builder = builder(len(source), cache_bytes=65536, cache_rows=2)

        def assemble(*args, process_values, **kwargs):
            row = source
            row[15] = process_values["equivalents"]
            return row, []

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble):
            feature_builder(recipes(1., 2., 2., 3.))
            base = feature_builder._template_base
            self.assertNotIn((1., 2.), feature_builder._templates)
            self.assertEqual(list(feature_builder._templates), [(2., 2.), (3., 2.)])
            backing[:] = 0.
            actual = feature_builder(recipes(2., 3.))
        for index, dose in enumerate((2., 3.)):
            expected = original.copy()
            expected[15] = dose
            np.testing.assert_array_equal(actual[index].view(np.uint64), expected.view(np.uint64))
        self.assertIs(feature_builder._template_base, base)
        self.assert_budget(feature_builder)

    def test_poor_deltas_fall_back_losslessly_with_base_counted_during_lru_eviction(self):
        width = 1024
        sources = {dose: finite_random_bits(width, seed=100 + dose) for dose in range(5)}
        feature_builder = builder(width, cache_bytes=3 * width * 8)
        calls = []

        def assemble(*args, process_values, **kwargs):
            dose = int(process_values["equivalents"])
            calls.append(dose)
            return sources[dose], []

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble):
            for dose in (0, 1, 2, 1, 3):
                actual = feature_builder(recipes(dose))
                np.testing.assert_array_equal(actual[0].view(np.uint64), sources[dose].view(np.uint64))
                self.assert_budget(feature_builder)
            self.assertEqual(list(feature_builder._templates), [(1., 2.), (3., 2.)])
            self.assertTrue(all(entry[0] is False for entry in feature_builder._templates.values()))
            feature_builder(recipes(2.))
        self.assertEqual(calls, [0, 1, 2, 3, 2])
        self.assertEqual(feature_builder.template_cache_bytes_, 3 * width * 8)
        self.assert_budget(feature_builder)

    def test_sparse_admission_uses_all_columns_and_a_fixed_payload_share(self):
        width, changed = 1024, 10
        feature_builder = builder(width, cache_bytes=2 * width * 8, cache_rows=64)
        base = np.zeros(width, dtype=np.float64)
        sparse = base.copy()
        sparse[-changed:] = np.arange(1, changed + 1)
        dense = base.copy()
        dense[-changed - 1:] = np.arange(1, changed + 2)
        for key, row in ((0, base), (1, sparse), (2, dense)):
            feature_builder._remember_template((float(key), 2.), row)
        self.assertEqual(feature_builder._templates[(1., 2.)][0], "delta")
        self.assertIs(feature_builder._templates[(2., 2.)][0], True)
        self.assertEqual(feature_builder._template_payload_bytes(feature_builder._templates[(1., 2.)]), 120)
        for key, expected in ((0, base), (1, sparse), (2, dense)):
            np.testing.assert_array_equal(feature_builder._recall_template((float(key), 2.)).view(np.uint64),
                                          expected.view(np.uint64))
        self.assert_budget(feature_builder)

    def test_sparse_templates_retain_all_256_keys_under_the_wide_payload_limit(self):
        width = 152866
        feature_builder = builder(width, cache_bytes=64 * 1024 * 1024)
        calls = []

        def assemble(*args, process_values, **kwargs):
            dose = process_values["equivalents"]
            calls.append(dose)
            row = np.zeros(width)
            row[0], row[70000], row[-1] = dose, np.nan, -0.
            return row, []

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble), \
             patch.object(bo_featurize.zlib, "decompress", side_effect=AssertionError("Sparse decompression")):
            for dose in range(256):
                self.assertEqual(feature_builder(recipes(dose))[0, 0], dose)
            for dose in reversed(range(256)):
                self.assertEqual(feature_builder(recipes(dose))[0, 0], dose)
        self.assertEqual(len(calls), 256)
        self.assertEqual(len(feature_builder._templates), 256)
        self.assertEqual(feature_builder.template_cache_bytes_, width * 8 + 255 * 12)
        self.assert_budget(feature_builder)


class SparseEndToEndParityTests(unittest.TestCase):
    def test_canonical_raw_features_rf_spreads_lfbo_design_and_selected_order_are_exact(self):
        width = 4096
        names = [f"chemical_{index}" for index in range(width - 6)] + ["proc_raw:" + name for name in
            ("temperature_k", "reaction_hours", "equivalents", "metal_over_linker_ratio", "Mix_Vcosmo", "temperature_k_missing")]
        candidates = source_fixture(109)
        original_candidates = candidates.copy(deep=True)
        reference = make_builder(names=names)
        reference._recipe_values_batch = lambda rows: singleton_values(reference, rows)
        revised = make_builder(names=names, cache_bytes=64 * 1024 * 1024)

        def assemble(*args, process_values, **kwargs):
            dose, ratio = process_values["equivalents"], process_values["metal_over_linker_ratio"]
            row = np.zeros(width)
            row[:7] = [dose, ratio, dose * ratio, np.sin(dose), np.cos(ratio),
                       np.nan if dose == 0 else dose / (ratio + 1.), -0.]
            row[2500] = np.nan
            return row, ["synthetic schema"]

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble):
            expected_raw = reference(candidates)
            actual_raw = revised(candidates)
            for rows in (candidates.iloc[::-1], candidates.iloc[[0, 10, 0, 108, 5]]):
                np.testing.assert_array_equal(revised(rows).view(np.uint64), reference(rows).view(np.uint64))
        np.testing.assert_array_equal(actual_raw.view(np.uint64), expected_raw.view(np.uint64))
        pd.testing.assert_frame_equal(candidates, original_candidates, check_exact=True)
        self.assertEqual(reference.warnings_, revised.warnings_)
        self.assertEqual(reference.cosmo_mixer.calls, revised.cosmo_mixer.calls)

        selected_columns = np.r_[np.arange(6), np.arange(width - 6, width)]
        observed = expected_raw[:73].copy()
        outcomes = np.resize(np.arange(10, dtype=float), len(observed))
        pipe = Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler()),
            ("rf", RandomForestRegressor(n_estimators=13, max_depth=6, random_state=41, n_jobs=1))])
        pipe.fit(observed[:, selected_columns], outcomes)
        ns = namespace()
        surrogate = ns["RegressionSurrogate"](pipe, calibration_mode="disabled")
        surrogate.sigma_scale_ = 1.73
        surrogate._transform_features = lambda rows: pipe[:-1].transform(np.asarray(rows)[:, selected_columns])
        old_acq = ns["LFBOAcquisition"](gamma=.15, random_state=42)
        new_acq = ns["LFBOAcquisition"](gamma=.15, random_state=42)

        def evaluate(feature_builder, acquisition):
            featurizer = ns["CandidateFeaturizer"](np.zeros(width), names, observed, [],
                recipe_featurizer=feature_builder)
            lazy = featurizer.lazy(candidates)
            means, spreads = surrogate.predict(lazy)
            with patch.object(acquisition.clf, "fit", wraps=acquisition.clf.fit) as fit:
                priorities = acquisition.score(observed, outcomes, lazy, surrogate=surrogate)
            selected, combined = ns["BatchSelector"].diverse_greedy(
                surrogate, observed, outcomes, lazy, candidates, "lfbo", 3,
                acq_vals=priorities, diversity_lambda=.3, random_state=42)
            return means, spreads, priorities, selected, combined, fit.call_args

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble):
            old = evaluate(reference, old_acq)
            new = evaluate(revised, new_acq)
        for index in (0, 1, 2, 4):
            np.testing.assert_array_equal(old[index], new[index])
        self.assertEqual(old[3], new[3])
        self.assertEqual(old_acq.metadata_, new_acq.metadata_)
        self.assertEqual(new_acq.metadata_["status"], "fitted")
        for left, right in zip(old[5].args, new[5].args):
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(old[5].kwargs["sample_weight"], new[5].kwargs["sample_weight"])
        for left, right in zip(old_acq.clf.estimators_, new_acq.clf.estimators_):
            for field in ("feature", "threshold", "value", "weighted_n_node_samples"):
                np.testing.assert_array_equal(getattr(left.tree_, field), getattr(right.tree_, field))


if __name__ == "__main__":
    unittest.main()
