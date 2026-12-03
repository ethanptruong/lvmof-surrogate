"""Repeated raw inputs must retain exact rows without repeated descriptor work."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import feature_assembly as assembly
import featurization
from data_processing import build_inventory, fix_missingness, merge_data


class MemoryCache:
    def __init__(self):
        self.values = {}

    def get(self, namespace, key):
        return self.values.get((namespace, key))

    def set(self, namespace, key, value):
        self.values[(namespace, key)] = value


def input_label(value):
    if isinstance(value, str):
        return ("text", value)
    return (type(value).__name__, "missing" if pd.isna(value) else value)


class DescriptorDeduplicationTests(unittest.TestCase):
    def setUp(self):
        self.cache = MemoryCache()
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch("smiles_cache.get_smiles_cache", return_value=self.cache))
        self.stack.enter_context(patch.object(assembly, "descriptor_cache_namespace", side_effect=lambda name: name))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def install_chemberta_stubs(self):
        self.calls = {"bert": []}
        specifications = [
            ("get_ext_rdkit", len(assembly._EXT_RDKIT_BASE_NAMES)),
            ("get_3d_shape", len(assembly.SHAPE_3D_NAMES)),
            ("get_vsa_descriptors", len(assembly.VSA_NAMES)),
            ("get_composition", len(assembly.COMPOSITION_NAMES)),
            ("get_maccs", len(assembly.MACCS_NAMES)),
            ("get_key_fragments", len(assembly.FRAGMENT_NAMES)),
        ]

        def vector(value, width, offset):
            if not isinstance(value, str) or not value.strip():
                result = np.full(width, np.nan)
                if offset == 2:
                    result[-1] = -1.
                return result
            result = sum(map(ord, value)) + offset + np.arange(width) / 100.
            if offset == 2:
                result[-1] = 0.
            return result

        def bert(values):
            self.calls["bert"].append([input_label(value) for value in values])
            return np.stack([vector(value, assembly.BERT_DIM, 0) for value in values])

        self.stack.enter_context(patch.object(assembly, "chemberta_batch", side_effect=bert))
        for offset, (name, width) in enumerate(specifications, start=1):
            self.calls[name] = []

            def descriptor(value, name=name, width=width, offset=offset):
                self.calls[name].append(input_label(value))
                return vector(value, width, offset)

            self.stack.enter_context(patch.object(assembly, name, side_effect=descriptor))

        def expected(values):
            return np.stack([np.concatenate(
                [vector(value, assembly.BERT_DIM, 0)]
                + [vector(value, width, offset)
                   for offset, (_, width) in enumerate(specifications, start=1)])
                for value in values])

        return expected

    def test_chemberta_exact_row_mapping_cross_role_reuse_and_warm_cache(self):
        expected = self.install_chemberta_stubs()
        frame = pd.DataFrame({"linker": ["CCO", "CCN", "CCO", "CCN", "CCO"],
                              "mod": ["CCN", "CO", "CO", "CCO", "CCN"]},
                             index=[7, 2, 7, 0, 4])
        original = frame.copy(deep=True)
        matrix, names = assembly.build_chemberta_block(frame, "linker", "mod")
        reference = np.column_stack([expected(frame.linker), expected(frame["mod"])])
        np.testing.assert_array_equal(matrix, reference)
        self.assertEqual(matrix.shape[1], len(names))
        self.assertEqual(self.calls["bert"], [[("text", "CCO"), ("text", "CCN")], [("text", "CO")]])
        for name, calls in self.calls.items():
            if name != "bert":
                self.assertEqual(calls, [("text", "CCO"), ("text", "CCN"), ("text", "CO")])
        before = {name: list(values) for name, values in self.calls.items()}
        matrix[:] = -999.  # Returned arrays must not overwrite reusable cache rows.
        again, again_names = assembly.build_chemberta_block(frame, "linker", "mod")
        np.testing.assert_array_equal(again, reference)
        self.assertEqual(names, again_names)
        self.assertEqual(self.calls, before)
        pd.testing.assert_frame_equal(frame, original)

    def test_chemberta_partial_cache_and_row_permutation(self):
        expected = self.install_chemberta_stubs()
        assembly.build_chemberta_block(pd.DataFrame({"linker": ["CCO"], "mod": ["CO"]}), "linker", "mod")
        for values in self.calls.values():
            values.clear()
        frame = pd.DataFrame({"linker": ["CCN", "CCO", "CCN", "CCC"],
                              "mod": ["CO", "CCC", "CCN", "CO"]})
        matrix, names = assembly.build_chemberta_block(frame, "linker", "mod")
        np.testing.assert_array_equal(matrix, np.column_stack([expected(frame.linker), expected(frame["mod"])]))
        self.assertEqual(self.calls["bert"], [[("text", "CCN"), ("text", "CCC")]])
        permutation = [3, 0, 2, 1]
        permuted, permuted_names = assembly.build_chemberta_block(frame.iloc[permutation], "linker", "mod")
        np.testing.assert_array_equal(permuted, matrix[permutation])
        self.assertEqual(names, permuted_names)
        self.assertEqual(self.calls["bert"], [[("text", "CCN"), ("text", "CCC")]])

    def test_blank_and_unknown_inputs_remain_missing_with_stable_typed_keys(self):
        expected = self.install_chemberta_stubs()
        inputs = ["CCO", None, float("nan"), "", "CCO", None, float("nan"), pd.NA, pd.NA, " "]
        frame = pd.DataFrame({"linker": pd.Series(inputs, dtype=object), "mod": [None] * len(inputs)})
        matrix, names = assembly.build_chemberta_block(frame, "linker", "mod")
        np.testing.assert_array_equal(matrix, np.column_stack([expected(inputs), expected(frame["mod"])]))
        unique_labels = [input_label(value) for value in inputs[:4]] + [input_label(pd.NA), ("text", " ")]
        self.assertEqual(self.calls["bert"], [unique_labels])
        self.assertEqual(self.calls["get_3d_shape"], unique_labels)
        missing = [1, 2, 3, 5, 6, 7, 8, 9]
        self.assertTrue(np.isnan(matrix[missing, names.index("linker_bert_0")]).all())
        np.testing.assert_array_equal(matrix[missing, names.index("linker_conformer_failed")], -np.ones(len(missing)))
        again, _ = assembly.build_chemberta_block(frame.copy(), "linker", "mod")
        np.testing.assert_array_equal(again, matrix)
        self.assertEqual(self.calls["bert"], [unique_labels])

    def test_drfp_unique_reactions_retain_exact_fingerprints_and_absent_roles(self):
        frame = pd.DataFrame({"smiles_precursor": ["[Au+].[Cl-]"] * 4 + [None] * 2,
                              "smiles_linker_1": ["CCO", "CCN", "CCO", "CCN", "", None],
                              "smiles_linker_2": [None, "CO", None, "CO", None, pd.NA],
                              "smiles_modulator": [None] * 6})
        reactions = ["[Au+].[Cl-].CCO>>", "[Au+].[Cl-].CCN.CO>>", "[Au+].[Cl-].CCO>>",
                     "[Au+].[Cl-].CCN.CO>>", ">>", ">>"]
        reference = np.array([assembly.encode_graph_reaction(value) for value in reactions], dtype=np.float32)
        with patch.object(assembly, "encode_graph_reaction", wraps=assembly.encode_graph_reaction) as encoder:
            matrix, names = assembly.build_drfp_block(frame)
            self.assertEqual([call.args[0] for call in encoder.call_args_list], list(dict.fromkeys(reactions)))
            np.testing.assert_array_equal(matrix, reference)
            self.assertEqual(matrix.shape, (6, 2048))
            self.assertEqual(len(names), 2048)
            self.assertFalse(matrix[-1].any())
            again, again_names = assembly.build_drfp_block(frame.iloc[::-1])
            np.testing.assert_array_equal(again, reference[::-1])
            self.assertEqual(names, again_names)
            self.assertEqual(encoder.call_count, 3)

    def test_soap_unique_input_mapping_missing_flags_and_role_namespaces(self):
        calls = []

        def soap(role, values):
            calls.append((role, [input_label(value) for value in values]))
            rows = [[float(len(value)), 1.] if isinstance(value, str) and value.strip() else [0., 0.]
                    for value in values]
            return np.array(rows, dtype=np.float32), [f"soap_{role}_0", f"soap_{role}_available"]

        values = pd.Series(["CCO", "CCN", "CCO", None, "", None, float("nan"), float("nan")],
                           index=[8, 2, 8, 3, 1, 0, 0, 0], dtype=object)
        expected = np.array([[3., 1.], [3., 1.], [3., 1.], [0., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 0.]], dtype=np.float32)
        unique = [("text", "CCO"), ("text", "CCN"), ("NoneType", "missing"), ("text", ""), ("float", "missing")]
        with patch.object(assembly, "run_soap_block", side_effect=soap):
            matrix, names = assembly._soap_with_cache("linker", values)
            np.testing.assert_array_equal(matrix, expected)
            self.assertEqual(calls, [("linker", unique)])
            self.assertEqual(names, ["soap_linker_0", "soap_linker_available"])
            again, again_names = assembly._soap_with_cache("linker", values.iloc[::-1])
            np.testing.assert_array_equal(again, expected[::-1])
            self.assertEqual(again_names, names)
            self.assertEqual(len(calls), 1)
            precursor, precursor_names = assembly._soap_with_cache("precursor", values)
            np.testing.assert_array_equal(precursor, expected)
            self.assertEqual(calls, [("linker", unique), ("precursor", unique)])
            self.assertEqual(precursor_names, ["soap_precursor_0", "soap_precursor_available"])

    def test_conformer_and_metal_indicators_are_discrete_in_the_operative_schema(self):
        self.install_chemberta_stubs()
        frame = pd.DataFrame({"experiment_id": ["synthetic-a"],
                              "smiles_precursor": ["Cl[Au]P(C)(C)C"],
                              "smiles_linker_1": ["CCO"], "smiles_linker_2": [None],
                              "smiles_modulator": ["CO"], "equivalents": [2.],
                              "metal_over_linker_ratio": [2.], "reaction_hours": [24.],
                              "temperature_k": [300.], "precursor_iupac_standardized": ["gold(I)"]})

        def metal(symbol):
            return {name: float(index) for index, name in enumerate(assembly._METAL_DESC_NAMES)}

        self.stack.enter_context(patch.object(assembly, "build_soap_block", side_effect=lambda data, col:
            (np.zeros((len(data), 3)), np.zeros((len(data), 3)), ["unused"] * 6)))
        self.stack.enter_context(patch.object(assembly, "get_tepid_value", return_value=(np.nan, 1.)))
        self.stack.enter_context(patch.object(assembly, "get_phosphine_sterics", return_value=(np.nan, np.nan)))
        self.stack.enter_context(patch.object(featurization, "get_phosphine_sterics", return_value=(np.nan, np.nan)))
        self.stack.enter_context(patch.object(featurization, "get_metal_descriptors", side_effect=metal))
        self.stack.enter_context(patch.object(assembly, "get_metal_descriptors", side_effect=metal))
        inventory = build_inventory(frame)
        merged = fix_missingness(merge_data(frame, inventory))
        result, schema = assembly.assemble_features(merged, inventory, return_metadata=True)
        for role in ("linker", "mod"):
            index = schema["feature_names"].index(f"{role}_conformer_failed")
            self.assertTrue(schema["discrete_mask"][index])
            self.assertEqual(result[0][0, index], 0.)
            for descriptor in ("PMI1", "RadiusOfGyration"):
                self.assertFalse(schema["discrete_mask"][schema["feature_names"].index(f"{role}_{descriptor}")])
        binary_slots = {18, 19, 20, 25, 26, 27, 28, 29, 30, 31}
        for slot in range(assembly.METAL_BLOCK_DIM):
            index = schema["feature_names"].index(f"prec_metal_center_{slot}")
            self.assertEqual(bool(schema["discrete_mask"][index]), slot in binary_slots)
        # Constant flags in a one-row fixture retain their declared type.
        # Atomic number, period, group, oxidation and counts retain the
        # continuous policy; integer-valued data do not trigger relabeling.
        for slot in (0, 1, 2, 16, 17, 21):
            self.assertFalse(schema["discrete_mask"][schema["feature_names"].index(f"prec_metal_center_{slot}")])
        repeated, frozen = assembly.assemble_features(merged, inventory, schema=schema, return_metadata=True)
        np.testing.assert_array_equal(repeated[0], result[0])
        self.assertEqual(frozen["feature_names"], schema["feature_names"])
        np.testing.assert_array_equal(frozen["discrete_mask"], schema["discrete_mask"])


if __name__ == "__main__":
    unittest.main()
