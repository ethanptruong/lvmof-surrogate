import ast
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from science_inventory import remote_inventory


class FreezeInputTests(unittest.TestCase):
    def test_documented_curation_preserves_original_and_exports_no_identifiers(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); source=root/'input.xlsx'; output=root/'outputs'
            df=pd.DataFrame({'experiment_id':['synthetic-a','synthetic-b','synthetic-c'],
                'pxrd_score':[7,7,0], 'smiles_precursor':['[Au]','[Pd]','[Rh]'],
                'smiles_linker_1':['P(C)(C)C']*3,'smiles_linker_2':['']*3,
                'smiles_modulator':['']*3,'reaction_hours':[72,24,48]})
            df.to_excel(source,index=False); original=source.read_bytes()
            digest=hashlib.sha256(original).hexdigest()
            mapping={'/data/data/Experiments_with_Calculated_Properties_no_linker.xlsx':str(source),
                     '/data/publication-validation':str(output),'/data':str(root)}
            class Replace(ast.NodeTransformer):
                def visit_Constant(self,node):
                    if isinstance(node.value,str) and node.value in mapping:
                        node.value=mapping[node.value]
                    return node
            tree=ast.fix_missing_locations(Replace().visit(ast.parse(inspect.getsource(remote_inventory))))
            scope={};exec(compile(tree,'inventory-fixture','exec'),scope)
            corrections=[{'normalized_id_sha256':hashlib.sha256(x.upper().encode()).hexdigest(),
                          'expected_before':7,'after':6} for x in ['synthetic-a','synthetic-b']]
            request={'tag':'science-1-1','curation':{'schema':1,'source_sha256':digest,
                'authority':'synthetic test','corrections':corrections}}
            with patch('os.path.ismount',return_value=True):
                result=scope['remote_inventory'](request)
            self.assertEqual(source.read_bytes(),original)
            self.assertEqual(result['curation']['documented_corrections'],2)
            self.assertEqual(result['curation']['score_histogram']['6'],2)
            self.assertEqual(result['score_histogram']['7'],2)
            self.assertNotIn('synthetic-a',json.dumps(result))
            self.assertEqual(pd.read_excel(output/'science-1-1'/'curated-input.xlsx')['pxrd_score'].tolist(),[6,6,0])
            with patch('os.path.ismount',return_value=True):
                second=scope['remote_inventory'](request)
            self.assertEqual(result['curation']['curated_sha256'],second['curation']['curated_sha256'])


if __name__=='__main__': unittest.main()
