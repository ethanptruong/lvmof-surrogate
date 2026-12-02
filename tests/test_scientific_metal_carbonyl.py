"""Recorded metal-carbonyl connectivity without charge or bond correction."""
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from scientific_contracts import (
    canonical_molecular_identity,
    parse_molecular_graph,
    precursor_graph,
)


def graph_signature(molecule):
    return (
        [(a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope())
         for a in molecule.GetAtoms()],
        [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType()))
         for b in molecule.GetBonds()],
    )


class RecordedMetalCarbonylTests(unittest.TestCase):
    def test_supported_carbonyl_keeps_recorded_atoms_bonds_and_charges(self):
        for smiles in ('[Rh]C#O', '[Rh](Cl)(C#O)C#O', '[Rh]C#O.[Cl-]'):
            with self.subTest(smiles=smiles):
                raw = Chem.MolFromSmiles(smiles, sanitize=False)
                molecule, quality = parse_molecular_graph(smiles)
                self.assertEqual(graph_signature(molecule), graph_signature(raw))
                self.assertEqual(quality['status'], 'coordination_valence')
                self.assertTrue(quality['connectivity_preserved'])
                self.assertIn('metal_carbonyl_terminal_oxygen', quality['valence_exception_reasons'])
                self.assertGreaterEqual(quality['nonstandard_valence_atom_count'], 1)

    def test_quality_reason_is_absent_for_ordinary_valid_graph(self):
        _, quality = parse_molecular_graph('CCO')
        self.assertEqual(quality['status'], 'fully_sanitized')
        self.assertEqual(quality['valence_exception_reasons'], [])
        self.assertEqual(quality['nonstandard_valence_atom_count'], 0)

    def test_canonical_identity_roundtrip_keeps_the_carbonyl_reason(self):
        first, quality = canonical_molecular_identity('[Rh](Cl)(C#O)C#O')
        second, repeated = canonical_molecular_identity(first)
        self.assertEqual(first, second)
        self.assertEqual(quality['valence_exception_reasons'], repeated['valence_exception_reasons'])

    def test_detached_fragments_keep_parent_graphs_and_multiplicity(self):
        graph = precursor_graph('[Rh](Cl)(C#O)C#O')
        self.assertEqual(set(graph['ligands']), set(graph['ligand_graphs']))
        carbonyls = [(token, fragment) for token, fragment in graph['ligand_graphs'].items()
                     if sorted(a.GetSymbol() for a in fragment.GetAtoms()) == ['C', 'O']]
        self.assertEqual(len(carbonyls), 1)
        token, carbonyl = carbonyls[0]
        self.assertEqual(graph['ligands'][token], 2)
        self.assertEqual(carbonyl.GetBondBetweenAtoms(0, 1).GetBondType(), Chem.BondType.TRIPLE)
        self.assertEqual(sum(a.GetFormalCharge() for a in carbonyl.GetAtoms()), 0)
        with self.assertRaises(ValueError):
            parse_molecular_graph(token)

    def test_coligand_counts_use_parent_fragments_without_reparsing(self):
        import featurization
        with patch('featurization.molecular_graph', side_effect=AssertionError('detached graph reparsed')):
            features = featurization.get_coligand_block('[Rh](Cl)(C#O)C#O')
        self.assertEqual(features[5], 2.)
        self.assertEqual(features[14], 2.)
        self.assertEqual(features[10], 1.)
        self.assertEqual(features[3], 0.)
        self.assertEqual(features[22], 1.)
        self.assertTrue(np.isnan(features[0]))

    def test_isolated_and_unrelated_carbonyl_like_encodings_still_fail(self):
        for smiles in ('C#O', '[C]#O', 'CC#O', '[Rh].C#O', '[Rh]CC#O',
                       '[Rh]OC#O', '[Rh]C(#O)C', '[Mn]C#O', '[Rh]C#[OH]'):
            with self.subTest(smiles=smiles), self.assertRaises(ValueError):
                parse_molecular_graph(smiles)

    def test_supported_carbonyl_does_not_hide_an_unrelated_organic_error(self):
        with self.assertRaises(ValueError):
            parse_molecular_graph('[Rh]C#O.CN(C)(C)C')

    def test_neutral_tetrafluoroborate_is_not_newly_accepted(self):
        for smiles in ('[Rh]FB(F)(F)F', '[Rh].B(F)(F)(F)F', '[Rh](C#O)FB(F)(F)F'):
            with self.subTest(smiles=smiles), self.assertRaises(ValueError):
                parse_molecular_graph(smiles)


if __name__ == '__main__':
    unittest.main()
