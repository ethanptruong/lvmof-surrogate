"""Freeze one private workbook on Fly and export aggregate validation metadata.

No workbook, row identifiers, structures, source text, model bytes, or credentials
leave Fly. The only production write is a new private, read-back-verified copy
and its manifest. Application data and model state are never modified.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy_compass import api, ssh, emit, RepairError


def remote_inventory(request):
    import contextlib
    import hashlib
    import importlib.metadata
    import io
    import json
    import os
    from pathlib import Path
    import re
    import tempfile

    try:
        tag = request['tag']
        if not re.fullmatch(r'science-[0-9]{1,20}-[0-9]{1,4}', tag):
            raise ValueError('invalid_inventory_tag')
        source = Path('/data/data/Experiments_with_Calculated_Properties_no_linker.xlsx')
        destination = Path('/data/publication-validation') / tag
        if not os.path.ismount('/data') or source.is_symlink():
            raise ValueError('invalid_data_mount')
        result = {'schema': 1, 'status': 'inventory_failed'}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from filelock import FileLock
            import numpy as np
            import pandas as pd
            from rdkit import Chem, rdBase
            rdBase.DisableLog('rdApp.*')
            with FileLock(str(source) + '.lock', timeout=10):
                before = source.stat()
                if not 0 < before.st_size <= 128 * 1024 * 1024:
                    raise ValueError('workbook_size')
                data = source.read_bytes()
                after = source.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError('source_changed')
            digest = hashlib.sha256(data).hexdigest()
            destination.mkdir(mode=0o700, parents=True, exist_ok=True)
            frozen = destination / 'frozen-input.xlsx'
            if frozen.exists():
                if hashlib.sha256(frozen.read_bytes()).hexdigest() != digest:
                    raise ValueError('frozen_input_conflict')
            else:
                with open(frozen, 'xb') as handle:
                    os.chmod(frozen, 0o600)
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
            if hashlib.sha256(frozen.read_bytes()).hexdigest() != digest:
                raise ValueError('freeze_readback_failed')
            df = pd.read_excel(io.BytesIO(data))
            df.columns = [str(c).strip() for c in df.columns]
            curation = request.get('curation')
            corrected = df.copy(deep=True)
            applied = []
            if curation:
                if curation.get('schema') != 1 or curation.get('source_sha256') != digest:
                    raise ValueError('curation_source_mismatch')
                normalized = df['experiment_id'].astype('string').str.strip().str.upper()
                hashed = normalized.map(lambda x: hashlib.sha256(x.encode()).hexdigest())
                compact = normalized.map(lambda x: re.sub(r'[^A-Z0-9]', '', x))
                compact_hashed = compact.map(lambda x: hashlib.sha256(x.encode()).hexdigest())
                for correction in curation['corrections']:
                    chosen = hashed.eq(correction['normalized_id_sha256'])
                    if int(chosen.sum()) == 0 and correction.get('alphanumeric_id_sha256'):
                        chosen = compact_hashed.eq(correction['alphanumeric_id_sha256'])
                    if int(chosen.sum()) == 0:
                        raise ValueError('curation_record_missing')
                    if int(chosen.sum()) != 1:
                        raise ValueError('curation_record_ambiguous')
                    if float(df.loc[chosen,'pxrd_score'].iloc[0]) != correction['expected_before']:
                        raise ValueError('curation_record_prior_score_differs')
                    corrected.loc[chosen,'pxrd_score'] = correction['after']
                    applied.append({'experiment_id':str(normalized[chosen].iloc[0]), **correction})
                curated = destination / 'curated-input.xlsx'
                if curated.exists():
                    previous = pd.read_excel(curated)
                    if not previous.equals(corrected): raise ValueError('curated_input_conflict')
                else:
                    corrected.to_excel(curated,index=False)
                    os.chmod(curated,0o600)
                if not pd.read_excel(curated).equals(corrected):
                    raise ValueError('curated_readback_failed')
                private_log = destination / 'curation.json'
                private_log.write_text(json.dumps({'authority':curation['authority'], 'source_sha256':digest,
                    'curated_sha256':hashlib.sha256(curated.read_bytes()).hexdigest(),'corrections':applied},indent=2)+'\n')
                os.chmod(private_log,0o600)
                result['curation'] = {'documented_corrections':len(applied),
                    'curated_sha256':hashlib.sha256(curated.read_bytes()).hexdigest(),
                    'score_histogram':{str(i):int((corrected['pxrd_score']==i).sum()) for i in range(10)}}
            expected = ['experiment_id', 'pxrd_score', 'smiles_precursor', 'smiles_linker_1', 'smiles_linker_2', 'smiles_modulator']
            result.update(status='inventory_complete', frozen_tag=tag,
                          workbook_sha256=digest, workbook_bytes=len(data),
                          rows=int(len(df)), columns=int(len(df.columns)),
                          missing_expected_columns=[x for x in expected if x not in df.columns],
                          duplicate_column_count=int(pd.Index(df.columns).duplicated().sum()))
            if 'experiment_id' in df:
                ids = df['experiment_id'].astype('string').str.strip().str.upper()
                result['missing_ids'] = int((ids.isna() | ids.eq('')).sum())
                result['duplicate_normalized_ids'] = int(ids.duplicated(keep=False).sum())
            score = pd.to_numeric(df.get('pxrd_score', pd.Series(np.nan, index=df.index)), errors='coerce')
            finite = np.isfinite(score.to_numpy(dtype=float))
            valid = finite & score.between(0, 9).to_numpy() & np.equal(score, np.floor(score)).to_numpy()
            result.update(scored_rows=int(valid.sum()), missing_or_nonnumeric_scores=int((~finite).sum()),
                          invalid_numeric_scores=int((finite & ~valid).sum()),
                          score_histogram={str(i): int((score[valid] == i).sum()) for i in range(10)})
            metals = {'Pd','Rh','Pt','Ag','Ir','Au','Cu','Co','Ni','Fe','Ru','Os'}
            invalid = {name: 0 for name in ['smiles_precursor','smiles_linker_1','smiles_linker_2']}
            parsing = {'strict_success':0,'syntax_failure':0,'metal_present_partial_success':0,
                       'nonmetal_partial_success':0,'partial_sanitization_failure':0}
            problem_types = {}
            pair_keys, metal_keys = [], []
            for _, row in df.iterrows():
                components, metal_symbols = {}, ()
                for name in invalid:
                    value = row.get(name)
                    text = '' if pd.isna(value) else str(value).strip()
                    if text.lower() in {'','nan','none','n/a'}:
                        components[name] = ''
                        if name != 'smiles_linker_2': invalid[name] += 1
                        continue
                    mol = Chem.MolFromSmiles(text)
                    if mol is None:
                        invalid[name] += 1; components[name] = None
                        if name == 'smiles_precursor':
                            graph = Chem.MolFromSmiles(text,sanitize=False)
                            if graph is None: parsing['syntax_failure'] += 1
                            else:
                                try:
                                    for problem in Chem.DetectChemistryProblems(graph):
                                        key = problem.GetType()
                                        problem_types[key] = problem_types.get(key,0) + 1
                                    graph.UpdatePropertyCache(strict=False)
                                    ops = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
                                    result_flag = Chem.SanitizeMol(graph,sanitizeOps=ops,catchErrors=True)
                                    if result_flag == Chem.SanitizeFlags.SANITIZE_NONE:
                                        has_metal = any(a.GetSymbol() in metals for a in graph.GetAtoms())
                                        parsing['metal_present_partial_success' if has_metal else 'nonmetal_partial_success'] += 1
                                    else: parsing['partial_sanitization_failure'] += 1
                                except Exception: parsing['partial_sanitization_failure'] += 1
                    else:
                        components[name] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                        if name == 'smiles_precursor':
                            parsing['strict_success'] += 1
                            metal_symbols = tuple(sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() in metals}))
                links = tuple(sorted(x for key,x in components.items() if key != 'smiles_precursor' and x))
                eligible = bool(components.get('smiles_precursor') and components.get('smiles_linker_1')) and all(x is not None for x in components.values())
                pair_keys.append((components['smiles_precursor'], links) if eligible else None)
                metal_keys.append((metal_symbols, links) if eligible and metal_symbols else None)
            from collections import Counter
            pairs = Counter(k for k, keep in zip(pair_keys, valid) if keep and k is not None)
            targets = Counter(k for k, keep in zip(metal_keys, valid) if keep and k is not None)
            result.update(invalid_or_missing_structures=invalid, canonical_precursor_linker_groups=len(pairs),
                          metal_linker_targets=len(targets),
                          precursor_linker_group_sizes=sorted(pairs.values()),
                          metal_linker_target_sizes=sorted(targets.values()))
            result['precursor_parsing'] = parsing
            result['precursor_sanitization_problem_types'] = problem_types
            times = {}
            for name in ['reaction_hours','temperature_k','equivalents','metal_over_linker_ratio','linker_conc','total_solvent_volume_ml']:
                if name in df:
                    vals = pd.to_numeric(df[name], errors='coerce')
                    times[name] = {'missing': int(vals.isna().sum()), 'negative': int((vals < 0).sum()),
                                   'zero': int((vals == 0).sum())}
            result['process_missingness'] = times
            result['packages'] = {}
            for name in ['numpy','pandas','scipy','scikit-learn','torch','xgboost','rdkit','transformers','mendeleev','mordred','drfp','lightgbm','morfeus-ml','dscribe','ase','umap-learn','imbalanced-learn']:
                try: result['packages'][name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError: result['packages'][name] = None
            external = {}
            for key, path in [('tep_model',Path('/app/LGBMReg_model.pkl')),('tep_model_data',Path('/data/LGBMReg_model.pkl'))]:
                if path.is_file():
                    external[key] = {'bytes':path.stat().st_size, 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            hub = Path('/data/.hf_cache/hub/models--DeepChem--ChemBERTa-77M-MTR')
            refs = []
            for ref in sorted((hub/'refs').glob('*')):
                if ref.is_file() and ref.stat().st_size <= 100:
                    value = ref.read_text().strip()
                    if re.fullmatch(r'[a-f0-9]{40,64}',value): refs.append(value)
            external['chemberta_revisions'] = sorted(set(refs))
            result['external_models'] = external
            manifest = destination / 'inventory.json'
            manifest.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
            os.chmod(manifest,0o600)
        return result
    except Exception as exc:
        allowed = {'invalid_inventory_tag', 'curation_record_mismatch', 'curation_record_missing', 'curation_record_ambiguous', 'curation_record_prior_score_differs', 'curated_readback_failed', 'invalid_data_mount', 'frozen_input_conflict', 'workbook_size', 'source_changed', 'curated_input_conflict', 'freeze_readback_failed', 'curation_source_mismatch'}
        code = str(exc) if isinstance(exc, ValueError) and str(exc) in allowed else type(exc).__name__
        return {'schema':1,'status':'inventory_failed','error_code':code}


def main():
    tag = 'science-' + os.environ['GITHUB_RUN_ID'] + '-' + os.environ.get('GITHUB_RUN_ATTEMPT','1')
    machines = api('GET','/machines')
    live = [m for m in machines if m.get('id') == '78410e9cee7928' and m.get('state') == 'started']
    if len(live) != 1: raise RepairError('production_selection_failed')
    mounts = live[0].get('config',{}).get('mounts',[])
    if not any(m.get('path')=='/data' and m.get('volume')=='vol_491x968wyd7y8k5r' for m in mounts):
        raise RepairError('production_mount_changed')
    curation = None  # Record-level curation configuration stays private.
    result = ssh(live[0]['id'], remote_inventory, {'tag':tag,'curation':curation}, timeout=180)
    if result.get('status') != 'inventory_complete':
        print(json.dumps(result,sort_keys=True),flush=True)
        raise RepairError('inventory_failed')
    print(json.dumps(result,sort_keys=True),flush=True)


if __name__=='__main__':
    try: main()
    except Exception as exc:
        emit('science_inventory_failed',error_type=type(exc).__name__)
        sys.exit(1)
