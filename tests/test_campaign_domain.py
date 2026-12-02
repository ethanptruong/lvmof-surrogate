"""Campaign domain and completed-result isolation on synthetic laboratory rows."""

import copy
import unittest

import pandas as pd

from bo_core import TrustRegion
from campaign_state import (
    assimilate_completed_results,
    campaign_identity,
    canonical_target,
    linked_result_fields,
    matches_solvent_domain,
    new_campaign,
    search_domain_descriptor,
    validate_region_domain,
)
from recipe_contract import canonicalize_recipes


class CampaignDomainTests(unittest.TestCase):
    def setUp(self):
        self.bounds = {"temperature_k": (300.0, 360.0), "equivalents": (0.0, 10.0),
                       "linker_conc": (5.0, 12.5), "phi_1": (0.0, 1.0)}
        self.pairs = [{"solvent_1": "WATER", "solvent_2": "ETHANOL"},
                      {"solvent_1": "DMF", "solvent_2": "WATER"}]
        self.domain = search_domain_descriptor(self.bounds, self.pairs)
        self.target = canonical_target("[Zn+2]", "CCO")
        self.policy = {"search_domain": self.domain, "reaction_hours": 72.0,
                       "total_volume_ml": 2.0, "include_metal_ratio": False,
                       "metal_over_linker": 1.0}
        self.identity, descriptor = campaign_identity(self.target, policy=self.policy)
        self.state = new_campaign(self.identity, descriptor)
        self.candidate = {"recipe_id": "synthetic-recipe", "temperature_k": 330.0}
        self.request = {"request_id": "synthetic-request", "campaign_id": self.identity,
                        "top_candidates": [self.candidate], "preview": False}
        self.row = {
            **self.target, "smiles_linker_2": "", "experiment_id": "synthetic-result",
            "temperature_k": 330.0, "equivalents": 0.0, "linker_conc": 8.0,
            "reaction_hours": 72.0, "total_solvent_volume_ml": 2.0,
            "metal_over_linker_ratio": 1.0, "solvent_1": "WATER",
            "solvent_1_fraction": 1.0, "solvent_2": "", "solvent_2_fraction": 0.0,
            "solvent_3": "", "solvent_3_fraction": 0.0, "pxrd_score": 7,
            **linked_result_fields(self.request, self.candidate, {}),
        }
        self.region = TrustRegion(
            {name: (lo + hi) / 2 for name, (lo, hi) in self.bounds.items()}, self.bounds)

    def assimilate(self, rows, state=None, preview=False):
        return assimilate_completed_results(self.state if state is None else state,
                                            rows, [self.request], self.region, preview=preview)

    def test_numeric_bounds_and_solvent_inventory_change_campaign_identity(self):
        changed_bounds = {**self.bounds, "temperature_k": (300.0, 350.0)}
        changed_pairs = self.pairs[:1]
        for domain in (search_domain_descriptor(changed_bounds, self.pairs),
                       search_domain_descriptor(self.bounds, changed_pairs)):
            identity, _ = campaign_identity(self.target, policy={**self.policy, "search_domain": domain})
            self.assertNotEqual(identity, self.identity)

    def test_domain_identity_is_invariant_to_pair_order_and_inactive_names(self):
        pairs = [{"solvent_1": "water", "solvent_2": "dmf"},
                 {"solvent_1": "ethanol", "solvent_2": "water"},
                 {"solvent_1": "DMF", "solvent_2": "WATER"}]
        domain = search_domain_descriptor(dict(reversed(list(self.bounds.items()))), pairs)
        self.assertEqual(domain, self.domain)
        self.assertEqual(search_domain_descriptor(self.bounds, [{"solvent_1": "WATER", "solvent_2": None}]),
                         search_domain_descriptor(self.bounds, [{"solvent_1": " water ", "solvent_2": "nan"}]))

    def test_descriptor_is_immutable_from_the_callers_mutable_policy(self):
        identity, descriptor = campaign_identity(self.target, policy=self.policy)
        before = copy.deepcopy(descriptor)
        self.policy["search_domain"]["bounds"]["temperature_k"][0] = 200.0
        self.policy["candidate_seed"] = 999
        self.assertEqual(descriptor, before)
        self.assertEqual(identity, self.identity)

    def test_saved_region_with_different_bounds_is_rejected_before_updates(self):
        self.region.full_bounds["temperature_k"] = (280.0, 380.0)
        before = self.region.to_dict()
        with self.assertRaisesRegex(ValueError, "Saved campaign bounds"):
            self.assimilate([self.row])
        self.assertEqual(self.region.to_dict(), before)
        with self.assertRaises(ValueError):
            validate_region_domain(self.region, self.domain)

    def test_extra_linker_is_a_different_executed_chemistry(self):
        before = self.region.to_dict()
        state, events = self.assimilate([{**self.row, "smiles_linker_2": "CCN"}])
        self.assertEqual(events, [])
        self.assertEqual(state["consumed_results"], {})
        self.assertEqual(self.region.to_dict(), before)
        self.assertEqual(state["excluded_result_links"][0]["reason"],
                         "executed_chemistry_outside_single_linker_campaign")

    def test_adding_linker_to_consumed_result_requires_reset(self):
        state, _ = self.assimilate([self.row])
        before = self.region.to_dict()
        with self.assertRaisesRegex(ValueError, "changed or was removed"):
            self.assimilate([{**self.row, "smiles_linker_2": "CCN"}], state)
        self.assertEqual(self.region.to_dict(), before)

    def test_unknown_solvent_disallowed_pair_and_ternary_are_not_assimilated(self):
        cases = [
            {"solvent_1": "METHANOL"},
            {"solvent_1": "ETHANOL", "solvent_1_fraction": 0.5,
             "solvent_2": "DMF", "solvent_2_fraction": 0.5},
            {"solvent_1_fraction": 0.4, "solvent_2": "DMF", "solvent_2_fraction": 0.3,
             "solvent_3": "ETHANOL", "solvent_3_fraction": 0.3},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                before = self.region.to_dict()
                state, events = self.assimilate([{**self.row, **changes}])
                self.assertEqual(events, [])
                self.assertEqual(self.region.to_dict(), before)
                self.assertIn("solvent_composition", state["excluded_result_links"][0]["fields"])

    def test_zero_fraction_identity_and_duplicate_slots_preserve_composition(self):
        for changes in (
            {"solvent_1": "METHANOL", "solvent_1_fraction": 0.0,
             "solvent_2": "WATER", "solvent_2_fraction": 1.0},
            {"solvent_1_fraction": 0.4, "solvent_2": "WATER", "solvent_2_fraction": 0.6},
        ):
            state, events = self.assimilate([{**self.row, **changes}])
            self.assertEqual(len(events), 1)
            self.assertEqual(state["excluded_result_links"], [])

    def test_allowed_pair_ignores_slot_permutation(self):
        for first, second, phi in (("DMF", "WATER", 0.3), ("WATER", "DMF", 0.7)):
            row = {**self.row, "solvent_1": first, "solvent_2": second,
                   "solvent_1_fraction": phi, "solvent_2_fraction": 1 - phi}
            _, events = self.assimilate([row])
            self.assertEqual(len(events), 1)

    def test_invalid_or_incomplete_fractions_are_not_guessed(self):
        cases = [{"solvent_1_fraction": 0.8}, {"solvent_1_fraction": float("nan")},
                 {"solvent_1_fraction": -0.1}, {"solvent_1_fraction": float("inf")},
                 {"solvent_1_fraction": 0.5, "solvent_2": "", "solvent_2_fraction": 0.5}]
        for changes in cases:
            _, events = self.assimilate([{**self.row, **changes}])
            self.assertEqual(events, [])

    def test_fraction_constraints_follow_the_canonical_component(self):
        self.bounds["phi_1"] = (0.2, 0.4)
        domain = search_domain_descriptor(self.bounds, [{"solvent_1": "WATER", "solvent_2": "DMF"}])
        identity, descriptor = campaign_identity(self.target, policy={**self.policy, "search_domain": domain})
        self.state = new_campaign(identity, descriptor)
        self.request["campaign_id"] = identity
        self.region.full_bounds = dict(self.bounds)
        row = {**self.row, "campaign_id": identity, "solvent_1": "DMF", "solvent_1_fraction": 0.7,
               "solvent_2": "WATER", "solvent_2_fraction": 0.3}
        self.assertEqual(len(self.assimilate([row])[1]), 1)
        outside = {**row, "solvent_1_fraction": 0.3, "solvent_2_fraction": 0.7}
        self.assertEqual(self.assimilate([outside])[1], [])

    def test_bench_rounding_cannot_escape_the_canonical_fraction_domain(self):
        bounds = {**self.bounds, "phi_1": (0.25, 0.36)}
        domain = search_domain_descriptor(bounds, [{"solvent_1": "WATER", "solvent_2": "DMF"}])
        rows = pd.DataFrame([{**self.row, "solvent_1": "WATER", "solvent_2": "DMF", "phi_1": phi}
                             for phi in (0.25, 0.30, 0.36)])
        rounded = canonicalize_recipes(rows, modulator_present=False, deduplicate=False)
        accepted = [matches_solvent_domain(row, domain) for row in rounded.to_dict("records")]
        self.assertEqual(accepted, [False, True, False])
        self.assertEqual(rounded["solvent_1"].tolist(), ["DMF"] * 3)
        reverse_domain = search_domain_descriptor({**bounds, "phi_1": (0.64, 0.75)},
            [{"solvent_1": "DMF", "solvent_2": "WATER"}])
        self.assertEqual([matches_solvent_domain(row, reverse_domain)
                          for row in rounded.to_dict("records")], accepted)

    def test_repeated_requests_do_not_change_real_trust_region(self):
        state, events = self.assimilate([self.row])
        self.assertEqual(len(events), 1)
        before = self.region.to_dict()
        for _ in range(5):
            state, events = self.assimilate([self.row], state)
            self.assertEqual(events, [])
            self.assertEqual(self.region.to_dict(), before)
        preview, events = self.assimilate([{**self.row, "experiment_id": "not-consumed"}], state, preview=True)
        self.assertEqual(preview, state)
        self.assertEqual(events, [])
        self.assertEqual(self.region.to_dict(), before)

    def test_consumed_solvent_override_change_requires_reset(self):
        state, _ = self.assimilate([self.row])
        with self.assertRaisesRegex(ValueError, "changed or was removed"):
            self.assimilate([{**self.row, "solvent_1": "METHANOL"}], state)


if __name__ == "__main__":
    unittest.main()
