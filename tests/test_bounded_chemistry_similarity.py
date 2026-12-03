"""Scientific cosine parity and bounded memory on synthetic descriptors."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import tracemalloc
import unittest
import warnings

import numpy as np

from chemistry_contract import chemistry_cosine_similarities, chemistry_feature_mask


def dense_reference(target, training, chemistry_mask):
    """Frozen pre-blocking implementation; no call into the replacement."""
    target = np.asarray(target, dtype=float).reshape(-1)
    training = np.asarray(training, dtype=float)
    mask = np.asarray(chemistry_mask, dtype=bool)
    if training.ndim != 2 or target.shape != (training.shape[1],) or mask.shape != target.shape:
        raise ValueError("Target, training matrix, and chemical mask must share an exact schema.")
    if not mask.any() or len(training) == 0:
        raise ValueError("Chemical similarity requires nonempty training rows and selected features.")
    train = np.array(training[:, mask], copy=True)
    vector = np.array(target[mask], copy=True)
    if np.isinf(train).any() or np.isinf(vector).any():
        raise ValueError("Infinite chemical descriptors are invalid.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fill = np.nanmedian(train, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    train = np.where(np.isnan(train), fill, train)
    vector = np.where(np.isnan(vector), fill, vector)
    target_norm = np.linalg.norm(vector)
    train_norm = np.linalg.norm(train, axis=1)
    denominator = target_norm * train_norm
    return np.clip(np.divide(train @ vector, denominator,
        out=np.zeros(len(train), dtype=float), where=denominator > 0.0), -1.0, 1.0)


def file_digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


class BoundedChemistrySimilarityTests(unittest.TestCase):
    def assert_reference(self, target, training, mask):
        original_training = np.array(training, copy=True)
        original_target = np.array(target, copy=True)
        original_mask = np.array(mask, copy=True)
        expected = dense_reference(target, training, mask)
        actual = chemistry_cosine_similarities(target, training, mask)
        self.assertEqual(actual.shape, (len(training),))
        self.assertEqual(actual.dtype, np.dtype(np.float64))
        # Row batching can select a different BLAS summation kernel. This is
        # numeric equivalence, not a false promise of bitwise dot-product parity.
        np.testing.assert_allclose(actual, expected, rtol=5e-14, atol=5e-15)
        np.testing.assert_array_equal(training, original_training)
        np.testing.assert_array_equal(target, original_target)
        np.testing.assert_array_equal(mask, original_mask)
        return actual, expected

    def test_finite_missing_all_missing_and_uneven_batches_match_dense(self):
        rng = np.random.RandomState(193)
        for rows in (1, 7, 8, 9, 17, 67):
            for dtype in (np.float32, np.float64):
                for order in ("C", "F"):
                    with self.subTest(rows=rows, dtype=dtype, order=order):
                        training = np.array(rng.normal(size=(rows, 259)), dtype=dtype, order=order)
                        training[:, 1] = np.nan
                        training[::3, 2] = np.nan
                        training[::2, 128] = np.nan
                        target = rng.normal(size=training.shape[1])
                        target[::19] = np.nan
                        mask = np.arange(training.shape[1]) % 7 != 0
                        self.assert_reference(target, training, mask)

    def test_float32_median_is_computed_after_float64_conversion(self):
        # The exact even-column median is not representable in float32.
        training = np.array([[100000000., 1.], [100000008., 2.]], dtype=np.float32)
        target = np.array([np.nan, 100000000.])
        self.assert_reference(target, training, np.ones(2, dtype=bool))

    def test_imputation_uses_training_medians_only_and_all_missing_fills_zero(self):
        training = np.array([[1., np.nan, np.nan, 100.], [3., 8., np.nan, 200.],
                             [np.nan, 2., np.nan, 300.], [11., 4., np.nan, 400.]])
        target = np.array([np.nan, 1000., np.nan, -999.])
        mask = np.array([True, True, True, False])
        actual, _ = self.assert_reference(target, training, mask)
        imputed = np.array([[1., 4., 0.], [3., 8., 0.], [3., 2., 0.], [11., 4., 0.]])
        vector = np.array([3., 1000., 0.])
        manual = (imputed @ vector) / (np.linalg.norm(imputed, axis=1) * np.linalg.norm(vector))
        np.testing.assert_allclose(actual, manual, rtol=5e-14, atol=5e-15)

    def test_zero_norms_and_identical_orthogonal_antiparallel_rows(self):
        training = np.tile([[1., 0., np.nan], [0., 1., np.nan], [-1., 0., np.nan],
                            [0., 0., np.nan]], (5, 1))
        mask = np.ones(3, dtype=bool)
        actual, _ = self.assert_reference([1., 0., np.nan], training, mask)
        np.testing.assert_array_equal(actual, np.tile([1., 0., -1., 0.], 5))
        actual, _ = self.assert_reference([0., 0., np.nan], training, mask)
        np.testing.assert_array_equal(actual, np.zeros(len(training)))
        actual, _ = self.assert_reference([np.nan, np.nan], np.full((9, 2), np.nan), [True, True])
        np.testing.assert_array_equal(actual, np.zeros(9))

    def test_fixed_mask_preserves_zero_bits_and_excludes_process_and_inventory(self):
        names = [f"linker_fp_{index}" for index in range(129)] + ["proc_raw:temperature_k", "inventory_count"]
        groups = ["Linker Morgan FP"] * 129 + ["Process Variables (raw)", "Inventory"]
        mask = chemistry_feature_mask({"feature_names": names, "feature_groups": groups})
        np.testing.assert_array_equal(mask, np.r_[np.ones(129, dtype=bool), False, False])
        target = np.r_[1., np.zeros(128), np.inf, -np.inf]
        training = np.array([np.r_[np.ones(129), -np.inf, np.inf],
                             np.r_[np.zeros(129), 1.e100, -1.e100]])
        actual, _ = self.assert_reference(target, training, mask)
        np.testing.assert_allclose(actual, [1 / np.sqrt(129), 0.], rtol=5e-14, atol=5e-15)

    def test_selected_infinities_rejected_even_with_zero_target_and_in_last_block(self):
        for place in ("training", "target"):
            for value in (np.inf, -np.inf):
                with self.subTest(place=place, value=value):
                    training = np.zeros((17, 259))
                    target = np.zeros(259)
                    if place == "training":
                        training[-1, -1] = value
                    else:
                        target[-1] = value
                    with self.assertRaisesRegex(ValueError, "Infinite chemical descriptors"):
                        chemistry_cosine_similarities(target, training, np.ones(259, dtype=bool))

    def test_large_feature_count_matches_reference_and_preserves_resolved_ranking(self):
        rng = np.random.RandomState(421)
        training = rng.normal(size=(33, 32771))
        training[:, 6] = np.nan
        training[::5, 129::257] = np.nan
        training[:, 2::1031] *= 1.e4
        target = rng.normal(size=training.shape[1])
        target[2::1031] *= 1.e4
        target[5::43] = np.nan
        mask = np.arange(training.shape[1]) % 11 != 0
        actual, expected = self.assert_reference(target, training, mask)
        # These scores have resolved gaps; no arbitrary near-tie ordering claim.
        self.assertGreater(np.min(np.diff(np.sort(expected))), 1.e-8)
        np.testing.assert_array_equal(np.argsort(actual, kind="stable"), np.argsort(expected, kind="stable"))

    def test_strided_readonly_inputs_preserve_row_and_selected_column_order(self):
        rng = np.random.RandomState(54)
        backing = rng.normal(size=(51, 1030))
        backing[::9, 13] = np.nan
        training = backing[::-2, ::-2]
        training.flags.writeable = False
        target = rng.normal(size=training.shape[1])
        target[::29] = np.nan
        mask = np.arange(training.shape[1]) % 3 != 0
        self.assert_reference(target, training, mask)
        self.assertFalse(training.flags.writeable)

    def test_schema_and_empty_input_errors_remain_explicit(self):
        cases = [([1., 2.], np.zeros(2), [True, True]),
                 ([1.], np.zeros((2, 2)), [True, True]),
                 ([1., 2.], np.zeros((2, 2)), [True]),
                 ([1., 2.], np.zeros((2, 2)), [False, False]),
                 ([1., 2.], np.zeros((0, 2)), [True, True])]
        for target, training, mask in cases:
            with self.subTest(shape=np.shape(training), target=target, mask=mask):
                with self.assertRaises(ValueError):
                    chemistry_cosine_similarities(target, training, mask)

    def test_readonly_wide_memmaps_avoid_full_cast_or_selected_training_copy(self):
        # A full float64 cast or selected-matrix copy alone costs 64 MiB.
        # The replacement must stay below 8 MiB of tracked temporary heap.
        shape = (257, 32769)
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "synthetic_descriptors.npy"
                writer = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
                rng = np.random.RandomState(83)
                for start in range(0, len(writer), 16):
                    writer[start:start+16] = rng.normal(size=(min(16, len(writer)-start), shape[1]))
                writer[:, 1] = np.nan
                writer[::7, 2] = np.nan
                writer.flush()
                del writer
                digest_before = file_digest(path)
                training = np.load(path, mmap_mode="r")
                target = rng.normal(size=shape[1])
                target[::17] = np.nan
                mask = np.ones(shape[1], dtype=bool)
                tracemalloc.start()
                try:
                    actual = chemistry_cosine_similarities(target, training, mask)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                self.assertLess(peak, 8 * 1024 * 1024, f"Tracked heap peak was {peak:,} bytes")
                self.assertEqual(actual.shape, (shape[0],))
                self.assertTrue(np.isfinite(actual).all())
                self.assertFalse(training.flags.writeable)
                self.assertEqual(file_digest(path), digest_before)
                # A small frozen-reference check also exercises the map dtype.
                expected_subset = dense_reference(target, training, mask)
                np.testing.assert_allclose(actual, expected_subset, rtol=5e-14, atol=5e-15)


if __name__ == "__main__":
    unittest.main()
