"""Synthetic preservation checks for the explicit analysis precision policy."""

from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data_processing import (
    SOLVENT_FRACTION_PRECISION_POLICY,
    add_solvent_cosmo_features,
    canonicalize_solvent_components,
    merge_data,
    reconcile_solvent_fraction_precision,
)
from scientific_provenance import (SCIENCE_VERSION, digest_json, file_digest,
                                   provenance_for_request, validated_feature_bundle)


def record(**changes):
    row = {'experiment_id': 'SYNTHETIC-ROUNDING', 'pxrd_score': 5.,
           'reaction_hours': 6., 'solvent_1': 'B', 'solvent_2': 'A',
           'solvent_3': None, 'solvent_1_fraction': .3333,
           'solvent_2_fraction': .6666, 'solvent_3_fraction': np.nan,
           'solvent_1_volume_ml': 1., 'solvent_2_volume_ml': 2.,
           'solvent_3_volume_ml': np.nan, 'total_solvent_volume_ml': 3.}
    return {**row, **changes}


class SolventFractionPrecisionTests(unittest.TestCase):
    def analysis(self, frame):
        reconciled, receipt = reconcile_solvent_fraction_precision(frame)
        return canonicalize_solvent_components(reconciled), receipt

    def test_bounded_binary_and_ternary_truncation_preserve_source(self):
        frame = pd.DataFrame([
            record(experiment_id='SYNTHETIC-ONE'),
            record(experiment_id='SYNTHETIC-TWO', solvent_1_fraction=1 / 3,
                   solvent_2_fraction=.666),
            record(experiment_id='SYNTHETIC-THREE', solvent_1_fraction=.333,
                   solvent_2_fraction=.666),
            record(experiment_id='SYNTHETIC-FOUR', solvent_3='C',
                   solvent_1_fraction=.333, solvent_2_fraction=.333,
                   solvent_3_fraction=.333, solvent_2_volume_ml=1.,
                   solvent_3_volume_ml=1.),
        ], index=[8, 2, 91, 20])
        original = frame.copy(deep=True)
        repaired, receipt = reconcile_solvent_fraction_precision(frame)
        unchanged = [column for column in frame if not column.endswith('_fraction')]
        pd.testing.assert_frame_equal(repaired[unchanged], original[unchanged])
        pd.testing.assert_frame_equal(frame, original)
        canonical = canonicalize_solvent_components(repaired)
        np.testing.assert_allclose(canonical.loc[[8, 2, 91], 'solvent_1_fraction'], 2 / 3)
        np.testing.assert_allclose(canonical.loc[20, ['solvent_1_fraction',
                                   'solvent_2_fraction', 'solvent_3_fraction']].astype(float), 1 / 3)
        self.assertEqual(receipt['rows_reconciled'], 4)
        self.assertEqual(receipt['fraction_cells_reconciled'], 8)
        self.assertEqual(receipt['policy'], SOLVENT_FRACTION_PRECISION_POLICY)
        self.assertFalse(receipt['source_records_modified'])
        self.assertEqual(receipt['changes'][0]['row_position'], 0)
        self.assertEqual(receipt['changes'][0]['components'][0]['recorded_fraction'], .3333)
        self.assertEqual(receipt['changes'][0]['components'][0]['analysis_fraction'], 1 / 3)
        json.dumps(receipt, allow_nan=False)

    def test_strict_canonicalizer_does_not_silently_reconcile(self):
        with self.assertRaisesRegex(ValueError, 'do not sum to one'):
            canonicalize_solvent_components(pd.DataFrame([record()]))

    def test_per_component_and_sum_bounds_are_independent(self):
        cases = [
            record(solvent_1_fraction=.3, solvent_2_fraction=.7),
            record(solvent_1_fraction=1 / 3 + .0011,
                   solvent_2_fraction=2 / 3 - .0011),
            record(solvent_3='C', solvent_1_fraction=1 / 3 + .0007,
                   solvent_2_fraction=1 / 3 + .0007,
                   solvent_3_fraction=1 / 3 + .0007,
                   solvent_2_volume_ml=1., solvent_3_volume_ml=1.),
        ]
        for row in cases:
            with self.subTest(row=row):
                frame = pd.DataFrame([row])
                repaired, receipt = reconcile_solvent_fraction_precision(frame)
                pd.testing.assert_frame_equal(repaired, frame)
                self.assertEqual(receipt['rows_reconciled'], 0)
                with self.assertRaises(ValueError):
                    canonicalize_solvent_components(repaired)

    def test_recorded_total_and_volumes_are_never_reconciled(self):
        for changes in ({'total_solvent_volume_ml': 3.01},
                        {'solvent_2_volume_ml': 2.01},
                        {'total_solvent_volume_ml': 0.},
                        {'solvent_2_volume_ml': -2.}):
            with self.subTest(changes=changes):
                frame = pd.DataFrame([record(**changes)])
                repaired, receipt = reconcile_solvent_fraction_precision(frame)
                pd.testing.assert_frame_equal(repaired, frame)
                self.assertEqual(receipt['rows_reconciled'], 0)
                with self.assertRaises(ValueError):
                    canonicalize_solvent_components(repaired)

    def test_missing_measurements_are_not_filled(self):
        for changes in ({'total_solvent_volume_ml': np.nan},
                        {'solvent_1_fraction': np.nan},
                        {'solvent_2_volume_ml': np.nan}):
            with self.subTest(changes=changes):
                frame = pd.DataFrame([record(**changes)])
                repaired, receipt = reconcile_solvent_fraction_precision(frame)
                pd.testing.assert_frame_equal(repaired, frame)
                self.assertEqual(receipt['rows_reconciled'], 0)

    def test_invalid_identities_and_quantities_still_fail(self):
        cases = [record(solvent_1_name='CONFLICT'), record(solvent_1=None),
                 record(solvent_3_fraction='bad'), record(solvent_1_volume_ml=float('inf')),
                 record(solvent_1_fraction=-.001), record(solvent_1_fraction=0.),
                 record(solvent_3='C', solvent_3_volume_ml=0., solvent_3_fraction=.0001)]
        for row in cases:
            with self.subTest(row=row):
                repaired, _ = reconcile_solvent_fraction_precision(pd.DataFrame([row]))
                with self.assertRaises(ValueError):
                    canonicalize_solvent_components(repaired)

    def test_name_aliases_and_metadata_follow_canonical_order(self):
        frame = pd.DataFrame([record(solvent_1=None, solvent_2=None,
                                    solvent_1_name=' b ', solvent_2_name='a',
                                    solvent_1_density=9., solvent_2_density=7.)])
        result, receipt = self.analysis(frame)
        self.assertEqual(receipt['rows_reconciled'], 1)
        self.assertEqual(result.loc[0, 'solvent_1'], 'A')
        self.assertEqual(result.loc[0, 'solvent_1_name'], 'A')
        self.assertEqual(result.loc[0, 'solvent_1_density'], 7.)
        self.assertEqual(result.loc[0, 'solvent_1_volume_ml'], 2.)
        self.assertEqual(result.loc[0, 'solvent_1_fraction'], 2 / 3)

    def test_duplicate_and_explicit_absent_components_remain_safe(self):
        frame = pd.DataFrame([record(solvent_1='A', solvent_2='A', solvent_3='B',
                                    solvent_1_fraction=.333, solvent_2_fraction=.333,
                                    solvent_3_fraction=.333, solvent_2_volume_ml=1.,
                                    solvent_3_volume_ml=1.)])
        result, _ = self.analysis(frame)
        self.assertEqual(result.loc[0, 'solvent_1_fraction'], 2 / 3)
        self.assertEqual(result.loc[0, 'solvent_1_volume_ml'], 2.)
        self.assertEqual(result.loc[0, 'solvent_2_fraction'], 1 / 3)
        for fraction, volume in ((0., 0.), (0., np.nan), (np.nan, 0.)):
            frame = pd.DataFrame([record(solvent_3='ABSENT', solvent_3_fraction=fraction,
                                        solvent_3_volume_ml=volume)])
            result, receipt = self.analysis(frame)
            self.assertEqual(receipt['rows_reconciled'], 1)
            self.assertIsNone(result.loc[0, 'solvent_3'])

    def test_idempotence_and_existing_valid_fractions_stay_exact(self):
        frame = pd.DataFrame([record()])
        first, first_receipt = reconcile_solvent_fraction_precision(frame)
        second, second_receipt = reconcile_solvent_fraction_precision(first)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first_receipt['rows_reconciled'], 1)
        self.assertEqual(second_receipt['rows_reconciled'], 0)
        valid = pd.DataFrame([record(solvent_1_fraction=1 / 3 + 1e-9,
                                    solvent_2_fraction=2 / 3 - 1e-9)])
        result, receipt = reconcile_solvent_fraction_precision(valid)
        pd.testing.assert_frame_equal(result, valid)
        self.assertEqual(receipt['rows_reconciled'], 0)

    def test_sum_boundary_accepts_binary_float_representation_only(self):
        frame = pd.DataFrame([record(solvent_1_fraction=.4995, solvent_2_fraction=.4995,
                                    solvent_1_volume_ml=1., solvent_2_volume_ml=1.,
                                    total_solvent_volume_ml=2.)])
        result, receipt = self.analysis(frame)
        self.assertEqual(receipt['rows_reconciled'], 1)
        self.assertEqual(result.loc[0, 'solvent_1_fraction'], .5)
        too_far = frame.assign(solvent_1_fraction=.4995 - 1e-8)
        repaired, receipt = reconcile_solvent_fraction_precision(too_far)
        self.assertEqual(receipt['rows_reconciled'], 0)
        with self.assertRaises(ValueError):
            canonicalize_solvent_components(repaired)

    def test_enrichment_preserves_unknowns_and_private_receipt_through_merge(self):
        from cosmo_features import COSMO_COLS
        unknown = {key: np.nan for key in record() if key.startswith('solvent_')}
        unknown.update(experiment_id='SYNTHETIC-UNKNOWN', total_solvent_volume_ml=np.nan)
        frame = pd.DataFrame([record(), record(**unknown)])
        original = frame.copy(deep=True)
        for column in COSMO_COLS:
            frame[column] = 999.
        index = ({'A': 1, 'B': 2}, {}, {'A': 1., 'B': 1.}, {'A': 2., 'B': 4.})

        def profile(index, folder):
            return pd.DataFrame({'sigma': np.linspace(-.025, .025, 51),
                                 'area': np.full(51, float(index))})

        stdout = io.StringIO()
        with patch('cosmo_features.load_cosmo_index', return_value=index), \
             patch('cosmo_features.load_sigma_profile', side_effect=profile), \
             redirect_stdout(stdout):
            result = add_solvent_cosmo_features(frame)
        self.assertNotIn('SYNTHETIC-', stdout.getvalue())
        self.assertTrue(result.loc[1, COSMO_COLS].isna().all())
        self.assertTrue(np.isnan(result.loc[1, 'total_solvent_volume_ml']))
        self.assertEqual(result.attrs['solvent_fraction_precision']['rows_reconciled'], 1)
        pd.testing.assert_frame_equal(frame[original.columns], original)
        inventory = pd.DataFrame({'experiment_id': frame['experiment_id'], 'Total_C': [1., 1.]})
        merged = merge_data(result, inventory)
        self.assertEqual(merged.attrs, result.attrs)
        merged.attrs['solvent_fraction_precision']['changes'].clear()
        self.assertEqual(len(result.attrs['solvent_fraction_precision']['changes']), 1)


class AnalysisReceiptIntegrityTests(unittest.TestCase):
    def fixture(self):
        from training_eligibility import training_eligibility_view

        source = pd.DataFrame([
            record(experiment_id='SYNTHETIC-A', pxrd_score=0.),
            record(experiment_id='SYNTHETIC-B', pxrd_score=8.,
                   solvent_1_fraction=1 / 3, solvent_2_fraction=2 / 3),
            record(experiment_id='SYNTHETIC-C', pxrd_score=np.nan,
                   solvent_1_fraction=1 / 3, solvent_2_fraction=2 / 3),
        ]).assign(smiles_precursor='[Zn+2]', smiles_linker_1='CCO',
                  smiles_linker_2=None, smiles_modulator=None, equivalents=0.)
        eligible, eligibility = training_eligibility_view(source)
        analysis, precision = reconcile_solvent_fraction_precision(eligible)
        merged = canonicalize_solvent_components(analysis)
        schema = {'feature_names': ['synthetic_chemistry', 'synthetic_condition'],
                  'feature_groups': ['chemistry', 'process'],
                  'discrete_mask': np.array([True, False]),
                  'process_columns': ['synthetic_condition']}
        identity = {'science_version': SCIENCE_VERSION, 'data_sha256': 'synthetic-source',
                    'code_files': {'training_eligibility.py': 'synthetic-policy'},
                    'code_sha256': 'synthetic-code'}
        receipt = {'schema_version': 1, 'source_data_sha256': identity['data_sha256'],
                   'training_eligibility': eligibility, 'solvent_fraction_precision': precision,
                   'analysis_records': 3, 'scored_records': 2,
                   'analysis_record_ids_sha256': digest_json(merged['experiment_id'].tolist())}
        return {'schema': SCIENCE_VERSION, 'bundle_version': 1, 'provenance': identity,
                'X_cv': np.array([[0., 300.], [1., 310.]]),
                'y_raw': np.array([0., 8.]), 'y_remapped': np.array([0, 2]),
                'df_merged': merged, 'df_inventory': merged[['experiment_id']].copy(),
                'mask': np.array([True, True, False]), 'feature_schema': schema,
                'feature_schema_sha256': digest_json(schema),
                'analysis_receipt': receipt, 'analysis_receipt_sha256': digest_json(receipt)}

    def test_current_bundle_requires_private_analysis_and_precision_receipts(self):
        bundle = self.fixture()
        self.assertIs(validated_feature_bundle(bundle, provenance=bundle['provenance']), bundle)
        for missing in ('analysis_receipt', 'solvent_fraction_precision'):
            with self.subTest(missing=missing):
                invalid = copy.deepcopy(bundle)
                if missing == 'analysis_receipt':
                    invalid.pop('analysis_receipt')
                else:
                    invalid['analysis_receipt']['solvent_fraction_precision'] = None
                    invalid['analysis_receipt_sha256'] = digest_json(invalid['analysis_receipt'])
                with self.assertRaises(ValueError):
                    validated_feature_bundle(invalid, provenance=invalid['provenance'])

    def test_receipt_digest_and_source_identity_cannot_describe_other_inputs(self):
        for rehash in (False, True):
            with self.subTest(rehash=rehash):
                invalid = self.fixture()
                invalid['analysis_receipt']['source_data_sha256'] = 'other-source'
                if rehash:
                    invalid['analysis_receipt_sha256'] = digest_json(invalid['analysis_receipt'])
                with self.assertRaisesRegex(ValueError, 'analysis receipt'):
                    validated_feature_bundle(invalid, provenance=invalid['provenance'])
        invalid = self.fixture()
        invalid['analysis_receipt']['analysis_record_ids_sha256'] = digest_json(
            invalid['df_merged']['experiment_id'].tolist()[::-1])
        invalid['analysis_receipt_sha256'] = digest_json(invalid['analysis_receipt'])
        with self.assertRaisesRegex(ValueError, 'analysis receipt'):
            validated_feature_bundle(invalid, provenance=invalid['provenance'])

    def test_rehashed_receipts_still_require_conserved_counts_and_exact_policy(self):
        changes = [
            ('analysis_records', None, 4), ('scored_records', None, 3),
            ('training_eligibility', 'source_records', 4),
            ('training_eligibility', 'eligible_records', True),
            ('training_eligibility', 'selection_used_outcomes', True),
            ('training_eligibility', 'raw_records_preserved', False),
            ('solvent_fraction_precision', 'policy', 'unapproved-policy'),
            ('solvent_fraction_precision', 'source_records_modified', True),
            ('solvent_fraction_precision', 'maximum_absolute_fraction_delta', .01),
            ('solvent_fraction_precision', 'maximum_absolute_fraction_sum_delta', .01),
            ('solvent_fraction_precision', 'rows_examined', 4),
            ('solvent_fraction_precision', 'rows_reconciled', 2),
            ('solvent_fraction_precision', 'fraction_cells_reconciled', 1),
        ]
        for section, key, value in changes:
            with self.subTest(section=section, key=key):
                invalid = self.fixture()
                receipt = invalid['analysis_receipt']
                if key is None:
                    receipt[section] = value
                else:
                    receipt[section][key] = value
                invalid['analysis_receipt_sha256'] = digest_json(receipt)
                with self.assertRaises(ValueError):
                    validated_feature_bundle(invalid, provenance=invalid['provenance'])

    def test_request_rejects_midrun_workbook_change_even_with_same_stat_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'synthetic.xlsx'
            source.write_bytes(b'synthetic-workbook-A')
            receipt = {'source_data_sha256': file_digest(source)}
            original_stat = source.stat()
            with patch('scientific_provenance.code_identity', return_value={'science.py': 'fixture'}), \
                 patch('scientific_provenance.environment_identity', return_value={'runtime': 'fixture'}), \
                 patch('scientific_provenance.external_resource_identity', return_value={'resource': 'fixture'}):
                provenance = provenance_for_request(source, {'feature_names': ['synthetic']},
                    {'surrogate': 'rf_mi'}, training_ids=['SYNTHETIC-A'], analysis_receipt=receipt)
                self.assertEqual(provenance['data_sha256'], receipt['source_data_sha256'])
                self.assertEqual(provenance['analysis_receipt_sha256'], digest_json(receipt))
                self.assertEqual(provenance['validation_status'], 'unvalidated_current_serving_model')
                source.write_bytes(b'synthetic-workbook-B')
                os.utime(source, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
                self.assertEqual(source.stat().st_size, original_stat.st_size)
                self.assertEqual(source.stat().st_mtime_ns, original_stat.st_mtime_ns)
                with self.assertRaisesRegex(ValueError, 'changed during recommendation'):
                    provenance_for_request(source, {'feature_names': ['synthetic']},
                        {'surrogate': 'rf_mi'}, training_ids=['SYNTHETIC-A'], analysis_receipt=receipt)


if __name__ == '__main__':
    unittest.main()
