import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).with_name('confirm_compass_restart.py')
spec=importlib.util.spec_from_file_location('confirm',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class ConfirmationTests(unittest.TestCase):
    def inspect_fixture(self, *, mismatch=False, multiple_active=False, cancelled=False):
        real_path=Path
        with tempfile.TemporaryDirectory() as directory:
            base=real_path(directory); root=base/'jobs'; root.mkdir(); backups=base/'backups'; backups.mkdir()
            owner='d'*32; operation=backups/('recommend-restart-'+owner); operation.mkdir()
            names=['a'*32,'b'*32,'c'*32]
            original={'kind':'recommend','args':{'bo_acquisition':'lfbo_ssl','bo_batch_size':3,'bo_linker':'PRIVATE_SMILES','bo_surrogate':'rf_cl_mi'}}
            fields=real_path(f'/proc/{os.getpid()}/stat').read_text().rpartition(')')[2].split()
            token=real_path('/proc/sys/kernel/random/boot_id').read_text().strip()+':'+fields[19]
            now=time.time()
            for index,name in enumerate(names):
                job=root/name;job.mkdir()
                request=json.loads(json.dumps(original))
                if index: request['args']['bo_acquisition']='lfbo'
                if index==2 and mismatch:request['args']['bo_batch_size']=5
                state={'kind':'recommend','running':index==2 and not cancelled or multiple_active and index==1,
                       'started_at':now-300+index*50,'finished_at':None,'result':None,'error':None,
                       'pid':os.getpid(),'process_token':token,'cancelled':index<2 or cancelled,'cancel_requested':index<2 or cancelled,
                       'exit_code':143 if index<2 or cancelled else None}
                if index==0:state['restarted_as']=names[1]
                if index<2 or cancelled:(job/'cancel.json').write_text('{}')
                (job/'status.json').write_text(json.dumps(state));(job/'request.json').write_text(json.dumps(request))
                (job/'output.log').write_text('PRIVATE_LOG\n[recommend_resource] time=1 phase=acquisition_classifier_fit rows=15 columns=16447 private=PRIVATE\n')
            digest=hashlib.sha256(json.dumps(original,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            (operation/'operation.json').write_text(json.dumps({'schema_version':1,'owner':owner,'job_id':names[0],'restarted_as':names[1],'request':original,'request_sha256':digest}))
            before={str(p):p.read_bytes() for p in base.rglob('*') if p.is_file()}
            def mapped(value):return {'/data/checkpoints/jobs':root,'/data/backups':backups}.get(str(value),real_path(value))
            output=io.StringIO()
            with patch('pathlib.Path',side_effect=mapped),patch('urllib.request.urlopen',side_effect=OSError()),contextlib.redirect_stdout(output):
                report=module.remote_probe(owner,timeout_seconds=0)
            after={str(p):p.read_bytes() for p in base.rglob('*') if p.is_file()}
            self.assertEqual(before,after)
            first=json.loads(output.getvalue().split(module.MARKER,1)[1])
            serialized=json.dumps([first,report])
            self.assertNotIn('PRIVATE',serialized)
            for name in names:self.assertNotIn(name,serialized)
            self.assertNotIn('"pid"',serialized)
            return first,report

    def test_confirms_cancelled_records_and_preserves_active_request(self):
        first,last=self.inspect_fixture()
        self.assertEqual(first['active_jobs'],1)
        self.assertTrue(first['request_matches_pinned_except_acquisition'])
        self.assertTrue(first['original_links_to_automated_replay'])
        self.assertFalse(first['selected_is_automated_replay'])
        self.assertEqual(first['jobs'][1]['exit_code'],143)
        self.assertTrue(first['jobs'][1]['cancelled'])
        self.assertTrue(first['jobs'][1]['cancel_record_present'])
        self.assertEqual(last['status'],'watch_timeout')

    def test_changed_settings_are_reported_without_overriding_or_aborting(self):
        first,last=self.inspect_fixture(mismatch=True)
        self.assertFalse(first['request_matches_pinned_except_acquisition'])
        self.assertEqual(last['status'],'watch_timeout')

    def test_multiple_active_jobs_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'active_job_ambiguous'):
            self.inspect_fixture(multiple_active=True)

    def test_cancelled_latest_returns_terminal_without_app_imports(self):
        first,last=self.inspect_fixture(cancelled=True)
        self.assertEqual(first['active_jobs'],0)
        self.assertEqual(last['status'],'terminal')
        self.assertTrue(last['cancelled'])
        self.assertEqual(last['exit_code'],143)

    def test_terminal_acquisition_exports_only_method_names(self):
        import ast
        tree=ast.parse(SOURCE.read_text())
        outer=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='remote_probe')
        function=next(node for node in outer.body if isinstance(node,ast.FunctionDef) and node.name=='final_acquisition')
        namespace={'acquisitions':{'lfbo','lfbo_ssl','ei','pi','ucb','random','consensus'}}
        exec(compile(ast.Module(body=[function],type_ignores=[]),'<test>','exec'),namespace)
        state={'result':{'csv_path':'PRIVATE_PATH','meta':{'acq_fallback':{'primary':'lfbo','final':'ei','triggered':True,'tau':'PRIVATE_THRESHOLD','chain':[{'name':'lfbo','max':'PRIVATE_SCORE'},{'name':'ei','range':'PRIVATE_SCORE'}]}}}}
        result=namespace['final_acquisition'](state)
        self.assertEqual(result,{'available':True,'requested':'lfbo','final':'ei','triggered':True,'chain':['lfbo','ei']})
        self.assertNotIn('PRIVATE',json.dumps(result))
        state['result']['meta']['acq_fallback']['final']='PRIVATE_MODE'
        self.assertEqual(namespace['final_acquisition'](state),{'available':False})

if __name__=='__main__':unittest.main(verbosity=2)
