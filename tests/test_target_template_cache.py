"""Lossless, bounded target-template storage using synthetic descriptors only."""

import unittest
from unittest.mock import patch
import zlib

import numpy as np
import pandas as pd

import bo_featurize


def builder(width, *, cache_bytes=None, cache_rows=256, process=()):
    names = [f"chemical_{index}" for index in range(width - len(process))]
    names += ["proc_raw:" + name for name in process]
    schema = {"feature_names": names, "process_columns": list(process),
              "inventory_basis": "per_precursor_molecule",
              "ratio_basis": "precursor_molecule_per_linker"}
    result = bo_featurize.TargetRecipeFeaturizer(
        "[Au]Cl", "CC", "P", pd.DataFrame(), pd.DataFrame(), schema=schema,
        cache_bytes=cache_bytes, cache_rows=cache_rows)
    # Storage tests supply already resolved values. The existing condition
    # missingness tests separately exercise the full canonical recipe route.
    result._recipe_values_batch = lambda rows: (recipe.to_dict() for _, recipe in rows.iterrows())
    return result


def recipes(*doses, **values):
    return pd.DataFrame([{"equivalents": float(dose), "metal_over_linker_ratio": 2.,
                          **values} for dose in doses])


def finite_random_bits(width, seed=907):
    values = np.frombuffer(np.random.default_rng(seed).bytes(width * 8), dtype=np.uint64).copy()
    exceptional = (values & np.uint64(0x7FF0000000000000)) == np.uint64(0x7FF0000000000000)
    values[exceptional] ^= np.uint64(0x0010000000000000)
    return values.view(np.float64)


class TargetTemplateCacheTests(unittest.TestCase):
    def assert_budget(self, feature_builder):
        total = 0 if feature_builder._template_base is None else len(feature_builder._template_base)
        total += sum(feature_builder._template_payload_bytes(entry) for entry in feature_builder._templates.values())
        self.assertEqual(feature_builder.template_cache_bytes_, total)
        self.assertLessEqual(total, feature_builder.cache_bytes)
        self.assertLessEqual(len(feature_builder._templates), feature_builder.cache_rows)

    def test_none_keeps_original_raw_array_lru_without_compression(self):
        feature_builder = builder(4, cache_rows=2)
        calls = []

        def assemble(*args, process_values, **kwargs):
            dose = process_values["equivalents"]
            calls.append(dose)
            return np.array([dose, -0., np.nan, 3.]), ["one warning"]

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble), \
             patch.object(bo_featurize.zlib, "compress", side_effect=AssertionError("Compression was not opted in")):
            feature_builder(recipes(1., 2., 1., 3., 2.))
        self.assertEqual(calls, [1., 2., 3., 2.])
        self.assertEqual(list(feature_builder._templates), [(3., 2.), (2., 2.)])
        self.assertTrue(all(isinstance(row, np.ndarray) for row in feature_builder._templates.values()))
        self.assertEqual(feature_builder.template_cache_bytes_, 2 * 4 * 8)
        self.assertEqual(feature_builder.warnings_, ["one warning"])

    def test_bounded_retrieval_preserves_float64_bits_order_and_current_process_values(self):
        width = 4096
        bits = np.zeros(width, dtype=np.uint64)
        bits[:8] = [0x0000000000000000, 0x8000000000000000,
                    0x7FF8000000000042, 0xFFF8000000000123,
                    0x0000000000000001, 0x7FEFFFFFFFFFFFFF,
                    0x3FF0000000000000, 0xBFF0000000000000]
        source = bits.view(np.float64)
        data = recipes(1., 2., 1., temperature_k=333., reaction_hours=np.nan)
        data.loc[1, "temperature_k"] = 355.
        data.loc[2, "reaction_hours"] = 96.
        expected, actual = [], []
        calls = []

        def assemble(*args, process_values, **kwargs):
            calls.append(process_values["equivalents"])
            return source.copy(), ["one warning"]

        for budget, output in ((None, expected), (65536, actual)):
            feature_builder = builder(width, cache_bytes=budget,
                                      process=("temperature_k", "reaction_hours"))
            with patch.object(bo_featurize, "_assemble_target", side_effect=assemble):
                output.append(feature_builder(data))
                output.append(feature_builder(data.iloc[::-1]))
            self.assertEqual(feature_builder.warnings_, ["one warning"])
            if budget is not None:
                self.assertTrue(all(entry[0] == "delta" for entry in feature_builder._templates.values()))
                self.assert_budget(feature_builder)
        self.assertEqual(calls, [1., 2., 1., 2.])
        for received, reference in zip(actual, expected):
            self.assertEqual(received.dtype, np.dtype(np.float64))
            self.assertTrue(received.flags.c_contiguous)
            np.testing.assert_array_equal(received.view(np.uint64), reference.view(np.uint64))
        np.testing.assert_array_equal(actual[0][:, :8].view(np.uint64), np.broadcast_to(bits[:8], (3, 8)))
        np.testing.assert_array_equal(actual[1].view(np.uint64), actual[0][::-1].view(np.uint64))

    def test_compressible_templates_retain_256_doses_and_reuse_them(self):
        feature_builder = builder(4096, cache_bytes=1024 * 1024)
        calls = []

        def assemble(*args, process_values, **kwargs):
            dose = process_values["equivalents"]
            calls.append(dose)
            row = np.zeros(4096)
            row[0] = dose
            row[100] = np.nan
            return row, []

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble):
            for dose in range(256):
                self.assertEqual(feature_builder(recipes(dose))[0, 0], dose)
                self.assert_budget(feature_builder)
            self.assertEqual(len(feature_builder._templates), 256)
            for dose in reversed(range(256)):
                self.assertEqual(feature_builder(recipes(dose))[0, 0], dose)
            self.assertEqual(len(calls), 256)
            # The count limit still applies even though all payloads are small.
            feature_builder(recipes(256))
        self.assertEqual(len(feature_builder._templates), 256)
        self.assertNotIn((255., 2.), feature_builder._templates)
        self.assertIn((0., 2.), feature_builder._templates)
        self.assert_budget(feature_builder)

    def test_incompressible_raw_fallback_and_byte_budget_evict_least_recently_used(self):
        source = finite_random_bits(1024)
        self.assertGreaterEqual(len(zlib.compress(source.tobytes(), level=1)), source.nbytes)
        feature_builder = builder(len(source), cache_bytes=source.nbytes)
        calls = []

        def assemble(*args, process_values, **kwargs):
            calls.append(process_values["equivalents"])
            return source.copy(), []

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble):
            for dose in (1., 1., 2., 1.):
                output = feature_builder(recipes(dose))
                np.testing.assert_array_equal(output[0].view(np.uint64), source.view(np.uint64))
                self.assert_budget(feature_builder)
            self.assertEqual(calls, [1., 2., 1.])
            self.assertEqual(list(feature_builder._templates), [(1., 2.)])
            self.assertTrue(all(entry[0] is False for entry in feature_builder._templates.values()))
            feature_builder(recipes(2.))
        self.assertEqual(calls, [1., 2., 1., 2.])
        self.assertEqual(feature_builder.template_cache_bytes_, source.nbytes)
        self.assert_budget(feature_builder)

    def test_compressed_payloads_also_obey_byte_budget_eviction(self):
        feature_builder = builder(1024, cache_bytes=100)
        calls = []

        def assemble(*args, process_values, **kwargs):
            dose = process_values["equivalents"]
            calls.append(dose)
            row = np.zeros(1024)
            row[0] = dose
            return row, []

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble):
            for dose in (1., 2., 2., 1.):
                self.assertEqual(feature_builder(recipes(dose))[0, 0], dose)
                self.assert_budget(feature_builder)
        self.assertEqual(calls, [1., 2., 1.])
        self.assertEqual(len(feature_builder._templates), 1)
        self.assertTrue(next(iter(feature_builder._templates.values()))[0])

    def test_oversized_template_returns_exact_working_row_without_evicting_useful_entries(self):
        source = finite_random_bits(1024)
        feature_builder = builder(len(source), cache_bytes=128)
        calls = []

        def assemble(*args, process_values, **kwargs):
            dose = process_values["equivalents"]
            calls.append(dose)
            return (np.zeros(len(source)) if dose == 1. else source.copy()), []

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble):
            feature_builder(recipes(1.))
            initial_bytes = feature_builder.template_cache_bytes_
            for dose in (2., 1., 2.):
                actual = feature_builder(recipes(dose))
                if dose == 2.:
                    np.testing.assert_array_equal(actual[0].view(np.uint64), source.view(np.uint64))
                self.assert_budget(feature_builder)
        self.assertEqual(calls, [1., 2., 2.])
        self.assertEqual(list(feature_builder._templates), [(1., 2.)])
        self.assertEqual(feature_builder.template_cache_bytes_, initial_bytes)

    def test_zero_budget_disables_retention_without_attempting_compression(self):
        feature_builder = builder(3, cache_bytes=0)
        with patch.object(bo_featurize, "_assemble_target", return_value=(np.array([1., -0., np.nan]), [])) as assemble, \
             patch.object(bo_featurize.zlib, "compress", side_effect=AssertionError("Zero-budget compression")):
            actual = feature_builder(recipes(1., 1.))
        self.assertEqual(assemble.call_count, 2)
        np.testing.assert_array_equal(actual[0].view(np.uint64), actual[1].view(np.uint64))
        self.assertEqual(len(feature_builder._templates), 0)
        self.assert_budget(feature_builder)

    def test_raw_fallback_owns_only_the_selected_noncontiguous_row_bytes(self):
        backing = finite_random_bits(2048)
        source = backing[::2]
        feature_builder = builder(len(source), cache_bytes=source.nbytes)
        with patch.object(bo_featurize, "_assemble_target", return_value=(source, [])):
            first = feature_builder(recipes(1.))
            backing[:] = 0.
            second = feature_builder(recipes(1.))
        np.testing.assert_array_equal(second.view(np.uint64), first.view(np.uint64))
        entry = next(iter(feature_builder._templates.values()))
        self.assertIs(entry[0], False)
        self.assertIsInstance(entry[1], bytes)
        self.assertEqual(len(entry[1]), source.nbytes)
        self.assert_budget(feature_builder)

    def test_invalid_byte_budgets_fail_explicitly(self):
        for value in (-1, 1.5, True, "65536"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "byte budget"):
                builder(2, cache_bytes=value)


if __name__ == "__main__":
    unittest.main()
