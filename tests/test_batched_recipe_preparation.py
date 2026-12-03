"""Exact recipe preparation and rejection order with bounded canonicalization."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import bo_featurize
import recipe_contract
from cosmo_features import CosmoMixer


class SyntheticMixer(CosmoMixer):
    """Real mixture arithmetic with invented profiles and missing profiles."""

    def __init__(self):
        sigma = np.linspace(-.025, .025, 51)
        self._cache, self.index_map, self.vcosmo_map, self.lnpvap_map = {}, {}, {}, {}
        self.calls = []
        for index, name in enumerate(("A_SOLVENT", "B_SOLVENT", "C_SOLVENT")):
            area = .5 + (index + 1) * np.exp(-((sigma - index * .003) / .012) ** 2)
            self._cache[name] = sigma.copy(), area
            self.vcosmo_map[name] = float(75 + index * 25)
            self.lnpvap_map[name] = float(3 - index)

    def compute(self, first, second=None, phi_1=1.):
        self.calls.append((first, second, float(phi_1)))
        return super().compute(first, second, phi_1)


def make_builder(defaults=None, *, modulator=True, cosmo=True, names=None, cache_bytes=None):
    names = list(names or ["proc_raw:temperature_k"])
    schema = {"feature_names": names,
              "process_columns": [name[9:] for name in names if name.startswith("proc_raw:")],
              "inventory_basis": "per_precursor_molecule",
              "ratio_basis": "precursor_molecule_per_linker"}
    return bo_featurize.TargetRecipeFeaturizer(
        "[Au]Cl", "CC", "P" if modulator else None,
        pd.DataFrame(), pd.DataFrame(), schema=schema,
        process_values=dict(defaults or {}),
        cosmo_mixer=SyntheticMixer() if cosmo else None, cache_bytes=cache_bytes)


def source_fixture(count=109):
    rng = np.random.default_rng(20261203)
    pairs = [(" a_solvent ", "B_SOLVENT", .3), ("C_SOLVENT", "b_solvent", .6),
             ("A_SOLVENT", None, 1.), ("C_SOLVENT", "Z_MISSING", .5),
             ("0_MISSING", "A_SOLVENT", .4), ("B_SOLVENT", "B_SOLVENT", .7),
             ("A_SOLVENT", "C_SOLVENT", 0.), ("B_SOLVENT", "C_SOLVENT", 1.)]
    rows = []
    for index in range(count):
        first, second, fraction = pairs[index % len(pairs)]
        rows.append({"temperature_k": float(rng.integers(300, 401)),
                     "reaction_hours": float(rng.choice([24, 48, 72, 96])),
                     "equivalents": float(rng.integers(0, 40)),
                     "linker_conc": float(rng.integers(1, 2001)) / 100,
                     "metal_over_linker_ratio": float(rng.choice([.5, 1., 1.5, 2.])),
                     "total_solvent_volume_ml": float(rng.choice([2., 4.])),
                     "solvent_1": first, "solvent_2": second, "phi_1": fraction,
                     "optional_measurement": np.nan if index % 3 == 0 else float(index),
                     "optional_text": None if index % 2 == 0 else "synthetic",
                     "smiles_modulator": "P"})
    result = recipe_contract.canonicalize_recipes(
        pd.DataFrame(rows), modulator_present=True, deduplicate=False)
    result["temperature_k_missing"] = 1.
    result["reaction_hours_missing"] = np.nan
    result.index = ["duplicate" if index % 2 == 0 else str(count - index) for index in range(count)]
    return result


def singleton_values(builder, recipes):
    for _, recipe in recipes.iterrows():
        yield builder._recipe_values(recipe.to_dict())


class BatchedRecipePreparationTests(unittest.TestCase):
    def assert_records_exact(self, left, right):
        self.assertEqual(len(left), len(right))
        for offset, (a, b) in enumerate(zip(left, right)):
            self.assertEqual(list(a), list(b))
            for name in a:
                with self.subTest(row=offset, column=name):
                    x, y = a[name], b[name]
                    if x is None or y is None or x is pd.NA or y is pd.NA:
                        self.assertIs(x, y)
                    elif isinstance(x, (float, np.floating)) and isinstance(y, (float, np.floating)):
                        self.assertEqual(np.float64(x).view(np.uint64), np.float64(y).view(np.uint64))
                    else:
                        self.assertIs(type(x), type(y))
                        self.assertEqual(x, y)

    def trace(self, recipes, *, batched, defaults=None, **builder_options):
        builder = make_builder(defaults, **builder_options)
        before, default_before = recipes.copy(deep=True), dict(builder.defaults)
        output, error, counts = [], None, []
        original = recipe_contract.canonicalize_recipes

        def observed(frame, **kwargs):
            self.assertIs(kwargs["deduplicate"], False)
            counts.append(len(frame))
            return original(frame, **kwargs)

        with patch.object(recipe_contract, "canonicalize_recipes", side_effect=observed):
            try:
                for values in builder._recipe_values_batch(recipes) if batched else singleton_values(builder, recipes):
                    output.append(values)
            except Exception as exc:
                error = type(exc), str(exc)
        pd.testing.assert_frame_equal(recipes, before, check_exact=True)
        self.assert_records_exact([default_before], [builder.defaults])
        return {"output": output, "error": error, "counts": counts,
                "cosmo_calls": builder.cosmo_mixer.calls if builder.cosmo_mixer else [],
                "cosmo_keys": list(builder._cosmo), "cosmo_values": list(builder._cosmo.values())}

    def compare(self, frame, *, invalid=False, defaults=None, **options):
        old = self.trace(frame, batched=False, defaults=defaults, **options)
        new = self.trace(frame, batched=True, defaults=defaults, **options)
        self.assert_records_exact(old["output"], new["output"])
        self.assertEqual(old["error"], new["error"])
        self.assertEqual(bool(new["error"]), invalid)
        self.assertEqual(old["cosmo_calls"], new["cosmo_calls"])
        self.assertEqual(old["cosmo_keys"], new["cosmo_keys"])
        self.assert_records_exact(old["cosmo_values"], new["cosmo_values"])
        self.assertTrue(all(rows <= 54 for rows in new["counts"]))
        return old, new

    def test_boundaries_order_duplicates_nullable_values_and_condition_flags(self):
        fixture = source_fixture()
        for length in (0, 1, 53, 54, 55, 108, 109):
            with self.subTest(rows=length):
                old, new = self.compare(fixture.iloc[:length, ::-1])
                self.assertEqual(len(old["counts"]), length)
                self.assertEqual(new["counts"], [min(54, length - start) for start in range(0, length, 54)])
                for row in new["output"]:
                    self.assertEqual(row["temperature_k_missing"], 0.)
                    self.assertEqual(row["reaction_hours_missing"], 0.)
        nullable = fixture.iloc[:8].copy()
        nullable["passthrough_nullable"] = pd.Series(
            [None, 1., pd.NA, np.nan, -0., 4., "unknown", None], index=nullable.index, dtype=object)
        self.compare(nullable)
        self.compare(fixture.iloc[:55].assign(Mix_Vcosmo=np.nan), cosmo=False)

    def test_absent_fields_and_modulator_use_existing_defaults(self):
        compact = pd.DataFrame({"temperature_k": [330., 350., 370.],
            "linker_conc": [1.23, 4.56, 7.89], "solvent_1": ["A_SOLVENT", "B_SOLVENT", "C_SOLVENT"],
            "optional_missing": [np.nan, np.nan, np.nan]})
        defaults = {"reaction_hours": 72., "metal_over_linker_ratio": 1.5, "equivalents": 3.,
                    "temperature_k_missing": 1., "reaction_hours_missing": np.nan, "optional_text": None}
        self.compare(compact, defaults=defaults)
        without_modulator = {key: value for key, value in defaults.items() if key != "equivalents"}
        self.compare(compact, defaults=without_modulator, modulator=False)
        self.compare(compact.assign(reaction_hours=np.nan), defaults=defaults, invalid=True)
        self.compare(compact.drop(columns="temperature_k"), defaults=defaults, invalid=True)
        self.compare(compact.assign(equivalents=1.), defaults=without_modulator, modulator=False, invalid=True)
        self.compare(compact.assign(solvent_3="C_SOLVENT"), defaults=defaults, invalid=True)
        self.compare(compact.assign(solvent_3="C_SOLVENT", solvent_3_fraction=0.), defaults=defaults)

    def test_invalid_inputs_preserve_exact_first_exception_and_valid_prefix(self):
        cases = [("temperature_k", np.nan), ("temperature_k", np.inf), ("temperature_k", None),
                 ("temperature_k", "unknown"), ("reaction_hours", 0.), ("reaction_hours", np.nan),
                 ("equivalents", -1.), ("metal_over_linker_ratio", 0.),
                 ("total_solvent_volume_ml", 0.), ("phi_1", -.1), ("phi_1", 1.1),
                 ("phi_1", .23), ("temperature_k", 330.2), ("equivalents", 1.25),
                 ("linker_conc", 1.234), ("umol_linker", 999.), ("umol_modulator", np.nan),
                 ("solvent_1", ""), ("solvent_3_fraction", .1), ("solvent_3_volume_ml", .1)]
        fixture = source_fixture(55).reset_index(drop=True)
        for index, (column, value) in enumerate(cases):
            with self.subTest(column=column, value=value):
                frame = fixture.copy()
                offset = (0, 17, 53, 54)[index % 4]
                frame[column] = frame[column].astype(object)
                frame.at[offset, column] = value
                old, _ = self.compare(frame, invalid=True)
                self.assertEqual(len(old["output"]), offset)
        mixed = fixture.iloc[:6].copy()
        mixed.at[1, "temperature_k"] = 330.2
        mixed.at[4, "reaction_hours"] = np.nan
        old, _ = self.compare(mixed, invalid=True)
        self.assertIn("arithmetic", old["error"][1])
        self.assertEqual(len(old["output"]), 1)

    def test_cosmo_fifo_eviction_and_revisits_match_singleton_order(self):
        fixture = pd.concat([source_fixture(1)] * 518, ignore_index=True)
        sequence = list(range(514)) + [0, 513, 100, 500]
        fixture["solvent_1"] = [f"MISSING_SYNTHETIC_{index:04}" for index in sequence]
        fixture["solvent_2"], fixture["phi_1"] = "", 1.
        fixture = recipe_contract.canonicalize_recipes(fixture, modulator_present=True, deduplicate=False)
        _, result = self.compare(fixture)
        self.assertEqual(len(result["cosmo_keys"]), 512)

    def test_changed_canonical_row_count_fails_before_any_row_or_cache_side_effect(self):
        builder = make_builder()
        fixture = source_fixture(3)
        with patch.object(recipe_contract, "canonicalize_recipes", return_value=fixture.iloc[:2]), \
             self.assertRaisesRegex(AssertionError, "recipe count changed"):
            list(builder._recipe_values_batch(fixture))
        self.assertEqual(builder.cosmo_mixer.calls, [])


if __name__ == "__main__":
    unittest.main()
