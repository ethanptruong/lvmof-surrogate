"""Synthetic parity and allocation contracts for opt-in raw feature assembly."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import feature_assembly as assembly
import featurization
from data_processing import build_inventory, fix_missingness, merge_data
from scientific_provenance import native


class MemoryCache:
    def __init__(self): self.values = {}
    def get(self, namespace, key): return self.values.get((namespace, key))
    def set(self, namespace, key, value): self.values[(namespace, key)] = value


class DiskWriterTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='bounded-feature-test-', dir=Path.cwd())
        self.addCleanup(self.directory.cleanup)

    def writer(self, rows, budget=80):
        return assembly._RawFeatureDiskWriter(rows, scratch_dir=self.directory.name, block_bytes=budget)

    def test_streamed_columns_match_eager_float64_and_nonfinite_cleanup(self):
        first = np.array([[1., np.nan, np.inf], [-0., -np.inf, 2.], [3., 4., 5.]], dtype=np.float32)
        second = np.arange(12, dtype=np.int8).reshape(3, 4)
        aggregate = np.array([[np.inf], [-np.inf], [np.nan]])
        first.flags.writeable = False
        expected = np.concatenate([first, second], axis=1).astype(float)
        expected[~np.isfinite(expected)] = np.nan
        expected = np.column_stack([expected, aggregate])
        with self.writer(3) as writer:
            shape = writer.append(first)
            self.assertEqual(shape.shape, first.shape)
            with self.assertRaises(TypeError): np.asarray(shape)
            writer.append(np.empty((3, 0)))
            writer.append(second)
            writer.append(aggregate, normalize_nonfinite=False)
            result = writer.finish()
        self.addCleanup(result._mmap.close)
        self.assertIsInstance(result, np.memmap)
        self.assertEqual(result.dtype, np.dtype(float))
        self.assertTrue(result.flags.f_contiguous)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(np.signbit(result), np.signbit(expected))
        self.assertTrue(np.isinf(first[0, 2]))
        self.assertFalse(list(Path(self.directory.name).iterdir()))

    def test_column_larger_than_budget_streams_rows_in_fortran_order(self):
        source = np.arange(77, dtype=float).reshape(11, 7)
        with self.writer(11, budget=24) as writer:
            writer.append(source)
            result = writer.finish()
        self.addCleanup(result._mmap.close)
        np.testing.assert_array_equal(result, source)

    def test_ligand_fingerprint_provider_matches_original_presence_and_count_arithmetic(self):
        fingerprints = np.vstack([np.arange(2048) % 2, (np.arange(2048) + 1) % 2]).astype(np.int8)
        counts = np.array([[2., 0.], [np.nan, 1.], [-0., -2.], [np.inf, np.nan]])
        expanded = ((counts > 0) | np.isnan(counts)).astype(float)[:, :, None] * fingerprints[None, :, :]
        reference = np.concatenate([expanded, counts[:, :, None]], axis=2).reshape(4, -1)
        provider = assembly._LigandFingerprintColumns(fingerprints, counts, len(counts))
        with self.assertRaises(TypeError): np.asarray(provider)
        for rows, columns in ((slice(None), slice(2046, 2053)), (slice(1, 4), slice(0, 9)),
                              (slice(0, 2), slice(4088, 4098))):
            np.testing.assert_array_equal(provider[rows, columns], reference[rows, columns])
        with self.writer(4, budget=8192) as writer:
            writer.append(provider)
            result = writer.finish()
        self.addCleanup(result._mmap.close)
        reference[~np.isfinite(reference)] = np.nan
        np.testing.assert_array_equal(result, reference)

    def test_disk_space_and_shape_failures_leave_no_artifact(self):
        with self.writer(3) as writer:
            with patch('shutil.disk_usage', return_value=SimpleNamespace(free=0)):
                with self.assertRaisesRegex(OSError, 'Insufficient disk space'):
                    writer.append(np.ones((3, 4)))
            self.assertEqual(writer.width, 0)
            with self.assertRaisesRegex(ValueError, 'Descriptor block rows'):
                writer.append(np.ones((2, 4)))
        self.assertFalse(list(Path(self.directory.name).iterdir()))

    def test_ram_backed_scratch_and_invalid_budgets_are_rejected(self):
        with patch('pathlib.Path.read_text', return_value='1 0 0:1 / / rw - tmpfs tmpfs rw\n'):
            with self.assertRaisesRegex(OSError, 'disk-backed'):
                self.writer(3)
        for budget in (0, 7, True, 8.5):
            with self.assertRaises(ValueError): self.writer(3, budget)

    def test_full_logical_training_shape_never_materializes_a_full_matrix(self):
        rows, columns, budget = 754, 152866, 8 * 1024 * 1024
        requests = []

        class LogicalColumns:
            shape = (rows, columns)
            def __array__(self, *args, **kwargs):
                raise AssertionError('Full raw feature materialization attempted')
            def __getitem__(self, key):
                row_slice, column_slice = key
                nr = len(range(*row_slice.indices(rows)))
                nc = len(range(*column_slice.indices(columns)))
                requests.append((nr, nc))
                return np.broadcast_to(np.arange(nr, dtype=float)[:, None], (nr, nc))

        class CountingFile:
            def __init__(self): self.written = 0; self.maximum_write = 0; self.closed = False
            def fileno(self): return 123
            def truncate(self, size): self.size = size
            def seek(self, offset): self.position = offset
            def flush(self): pass
            def close(self): self.closed = True
            def write(self, view):
                self.written += len(view)
                self.maximum_write = max(self.maximum_write, len(view))
                # The emitted sequence is column-major, with all rows in order.
                assert struct.unpack_from('d', view, 0)[0] == 0.
                assert struct.unpack_from('d', view, (rows - 1) * 8)[0] == rows - 1
                return len(view)

        sink = CountingFile()
        sentinel = SimpleNamespace(shape=(rows, columns), dtype=np.dtype(float))
        with patch('tempfile.TemporaryFile', return_value=sink), \
             patch('os.posix_fallocate', create=True), \
             patch('shutil.disk_usage', return_value=SimpleNamespace(free=10**12)), \
             patch.object(assembly._RawFeatureDiskWriter, '_release_written_pages'), \
             patch.object(assembly.np, 'memmap', return_value=sentinel) as mapping:
            with self.writer(rows, budget) as writer:
                writer.append(LogicalColumns())
                self.assertIs(writer.finish(), sentinel)
        self.assertTrue(sink.closed)
        self.assertEqual(sink.written, rows * columns * 8)
        self.assertLessEqual(sink.maximum_write, budget)
        self.assertGreater(len(requests), 1)
        self.assertTrue(all(nr * nc * 8 <= budget and nc < columns for nr, nc in requests))
        self.assertEqual(mapping.call_args.kwargs['shape'], (rows, columns))
        self.assertEqual(mapping.call_args.kwargs['order'], 'F')


class RawAssemblyParityTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = self.stack.enter_context(tempfile.TemporaryDirectory(prefix='bounded-assembly-test-', dir=Path.cwd()))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.stack.enter_context(patch('smiles_cache.get_smiles_cache', return_value=MemoryCache()))

        def metal(symbol):
            return {name: float(index) for index, name in enumerate(assembly._METAL_DESC_NAMES)}
        def bert(values):
            return np.array([[len(value or '') + index / 100 for index in range(assembly.BERT_DIM)] for value in values])
        def soap(frame, column):
            base = np.arange(len(frame) * 5, dtype=np.float32).reshape(len(frame), 5)
            base[0, 1] = np.nan
            return base, base + 0.25, ['unused'] * 10

        self.stack.enter_context(patch.object(assembly, 'chemberta_batch', side_effect=bert))
        self.stack.enter_context(patch.object(assembly, 'build_soap_block', side_effect=soap))
        self.stack.enter_context(patch.object(assembly, 'get_tepid_value', return_value=(np.nan, 1.)))
        self.stack.enter_context(patch.object(assembly, 'get_phosphine_sterics', return_value=(np.nan, np.nan)))
        self.stack.enter_context(patch.object(featurization, 'get_phosphine_sterics', return_value=(np.nan, np.nan)))
        self.stack.enter_context(patch.object(featurization, 'get_metal_descriptors', side_effect=metal))
        self.stack.enter_context(patch.object(assembly, 'get_metal_descriptors', side_effect=metal))
        self.frame = pd.DataFrame({
            'experiment_id': ['synthetic-a', 'synthetic-b', 'synthetic-c', 'synthetic-d'],
            'smiles_precursor': ['Cl[Au]P(C)(C)C'] * 3 + ['Br[Au]P(C)(C)C'],
            'smiles_linker_1': ['CCO', 'CCN', 'CCO', 'CCN'], 'smiles_linker_2': [None] * 4,
            'smiles_modulator': ['CO', 'CO', 'CO', None], 'equivalents': [2., 0., np.nan, 0.],
            'metal_over_linker_ratio': [2., 1., 0., 1.], 'reaction_hours': [72., np.nan, 24., np.inf],
            'temperature_k': [300., 320., -np.inf, 360.],
            'precursor_iupac_standardized': ['gold(I)'] * 4}, index=[8, 2, 5, 0])

    def inputs(self, frame=None):
        frame = self.frame if frame is None else frame
        inventory = build_inventory(frame)
        return fix_missingness(merge_data(frame, inventory)), inventory

    def assert_metadata_equal(self, first, second):
        self.assertEqual(native(first), native(second))
        self.assertEqual(second['discrete_mask'].dtype, np.dtype(bool))

    def test_eager_and_bounded_full_values_schema_mutations_and_legacy_values(self):
        merged, inventory = self.inputs()
        original_merged, original_inventory = merged.copy(deep=True), inventory.copy(deep=True)
        eager, expected_metadata = assembly.assemble_features(merged, inventory, return_metadata=True)
        snapshots = {index: value.copy() for index, value in enumerate(eager) if isinstance(value, np.ndarray)}
        raw, bounded_records, metadata = assembly.assemble_raw_features_bounded(
            merged, inventory, scratch_dir=self.directory, block_bytes=8192)
        self.addCleanup(raw._mmap.close)
        self.assertIsInstance(raw, np.memmap)
        self.assertEqual(raw.dtype, eager[0].dtype)
        np.testing.assert_array_equal(raw, eager[0])
        np.testing.assert_array_equal(np.signbit(raw), np.signbit(eager[0]))
        pd.testing.assert_frame_equal(bounded_records, eager[1])
        self.assert_metadata_equal(expected_metadata, metadata)
        pd.testing.assert_frame_equal(merged, original_merged)
        pd.testing.assert_frame_equal(inventory, original_inventory)
        for index, original in snapshots.items():
            np.testing.assert_array_equal(eager[index], original)
            self.assertEqual(eager[index].dtype, original.dtype)
        names = metadata['feature_names']
        self.assertTrue(metadata['discrete_mask'][names.index('linker_conformer_failed')])
        self.assertTrue(metadata['discrete_mask'][names.index('prec_metal_center_18')])
        self.assertFalse(metadata['discrete_mask'][names.index('inventory_aggregate_count')])
        self.assertTrue(np.isnan(raw[-1, names.index('proc_raw:reaction_hours')]))
        process_index = eager[7].index('reaction_hours')
        self.assertTrue(np.isinf(eager[8][-1, process_index]))

    def test_frozen_inventory_new_ligand_aggregate_and_zero_width_blocks(self):
        training, inventory = self.inputs(self.frame.iloc[[0]])
        _, schema = assembly.assemble_features(training, inventory, return_metadata=True)
        target = self.frame.iloc[[3]].copy()
        target['experiment_id'] = 'synthetic-new-target'
        merged, inventory = self.inputs(target)
        eager, expected = assembly.assemble_features(merged, inventory, schema=schema, return_metadata=True)
        raw, records, metadata = assembly.assemble_raw_features_bounded(
            merged, inventory, schema=schema, scratch_dir=self.directory, block_bytes=4104)
        self.addCleanup(raw._mmap.close)
        np.testing.assert_array_equal(raw, eager[0])
        pd.testing.assert_frame_equal(records, eager[1])
        self.assert_metadata_equal(expected, metadata)
        self.assertEqual(metadata['feature_names'], schema['feature_names'])
        self.assertEqual(metadata['inventory_columns'], schema['inventory_columns'])
        self.assertEqual(eager[13].shape[1], 0)

    def test_aggregate_append_retains_eager_nonfinite_boundary(self):
        original = assembly.build_inventory_aggregate
        def aggregate(*args, **kwargs):
            values = original(*args, **kwargs)
            values[0, -1] = np.inf
            return values
        merged, inventory = self.inputs(self.frame.iloc[[0]])
        with patch.object(assembly, 'build_inventory_aggregate', side_effect=aggregate):
            eager, expected = assembly.assemble_features(merged, inventory, return_metadata=True)
            raw, _, metadata = assembly.assemble_raw_features_bounded(
                merged, inventory, scratch_dir=self.directory, block_bytes=8192)
        self.addCleanup(raw._mmap.close)
        np.testing.assert_array_equal(raw, eager[0])
        self.assertTrue(np.isinf(raw[0, -1]))
        self.assert_metadata_equal(expected, metadata)

    def test_catalogue_receives_only_shapes_after_blocks_are_written(self):
        catalogue = assembly.build_feature_catalog
        mask = assembly.build_discrete_mask
        calls = []
        def checked(function, **kwargs):
            for key, value in kwargs.items():
                if key.startswith('X') or key == 'mod_eq':
                    self.assertIsInstance(value, assembly._FeatureShape)
                    with self.assertRaises(TypeError): np.asarray(value)
            calls.append(function.__name__)
            return function(**kwargs)
        merged, inventory = self.inputs(self.frame.iloc[[0]])
        with patch.object(assembly, 'build_feature_catalog', side_effect=lambda **kwargs: checked(catalogue, **kwargs)), \
             patch.object(assembly, 'build_discrete_mask', side_effect=lambda **kwargs: checked(mask, **kwargs)):
            raw, _, metadata = assembly.assemble_raw_features_bounded(
                merged, inventory, scratch_dir=self.directory, block_bytes=8192)
        self.addCleanup(raw._mmap.close)
        self.assertEqual(calls, ['build_feature_catalog', 'build_discrete_mask'])
        self.assertEqual(raw.shape[1], len(metadata['feature_names']))


if __name__ == '__main__':
    unittest.main()
