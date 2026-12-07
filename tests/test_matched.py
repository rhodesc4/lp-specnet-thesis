import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from lpspecnet import matched as m
from lpspecnet.matched_analysis import analyze, load_study, paired_interval

spec=importlib.util.spec_from_file_location('transfer',m.REPO/'tools/transfer_matched.py')
transfer=importlib.util.module_from_spec(spec);spec.loader.exec_module(transfer)


def fixture(root):
    root.mkdir();(root/'images').mkdir()
    rng=np.random.default_rng(9)
    (root/'classes.txt').write_text('2\nalpha 0 0\nbeta 1 0\n')
    rows={'train':[],'test':[]};defs=[]
    for label in range(2):
        for index in range(6):
            split='train' if index<4 else 'test'
            name=f'{label}_{index}.bmp';angle=0 if split=='train' else 5
            image=rng.integers(0,256,(32,32),dtype=np.uint8)
            Image.fromarray(image).save(root/'images'/name)
            rows[split].append(f'{name} {label}');defs.append(f'{name} 0 100 {angle}')
    for split in rows:(root/f'{split}.txt').write_text(str(len(rows[split]))+'\n'+'\n'.join(rows[split])+'\n')
    (root/'defs.txt').write_text(str(len(defs))+'\n'+'\n'.join(defs)+'\n')


def smoke_config(path):
    config=m.read_json(m.REPO/'configs/matched_outex.json')
    config.update(seeds=[42],image_size=32,epochs=2,batch_size=4,
                  rotation_degrees=[0,45,90],translations=[[0,0],[2,0]],exact_roll_bins=[0,1,8,16])
    m.write_json(path,config)
    return config


class MatchedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_transfer_cli_without_package_path(self):
        with tempfile.TemporaryDirectory() as temp:
            result=subprocess.run([sys.executable,'-I',str(m.REPO/'tools/transfer_matched.py'),'--help'],
                                  cwd=temp,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('pack',result.stdout)
            self.assertIn('import',result.stdout)

    def test_transform_and_information_controls(self):
        image=np.arange(32*32,dtype=np.float32).reshape(32,32)%256
        np.testing.assert_array_equal(m.physical_transform(image,0,0,0),image)
        np.testing.assert_allclose(m.physical_transform(image,90,0,0),np.rot90(image),atol=1e-6)
        np.testing.assert_array_equal(m.represent(image,'fourier_logpolar'),m.logpolar_fft(image,32,32))
        yy,xx=np.mgrid[:32,:32];u=2*np.pi*3*xx/32;v=2*np.pi*5*yy/32
        a=.5+.1*(np.cos(u)+np.cos(v)+np.cos(u+v))
        b=.5+.1*(np.cos(u)+np.cos(v)+np.cos(u+v+1.2))
        np.testing.assert_allclose(m.represent(a,'fourier_logpolar'),m.represent(b,'fourier_logpolar'),atol=1e-6)
        self.assertGreater(np.linalg.norm(m.represent(a,'spatial_logpolar')-m.represent(b,'spatial_logpolar')),1)
        hashes=[]
        for representation in m.REPRESENTATIONS:
            torch.manual_seed(42);hashes.append(m.model_digest(m.build_model(representation,2)))
        self.assertEqual(len(set(hashes)),1)

    def test_convergence_measurement_preserves_training_state(self):
        config=m.read_json(m.REPO/'configs/matched_outex_150.json')
        expected=m.read_json(m.REPO/'configs/matched_outex.json')
        expected.update(epochs=150,representations=['spatial_logpolar','fourier_logpolar'])
        self.assertEqual(config,expected)
        m.validate_config(config)
        model=m.build_model('spatial_logpolar',2).train()
        inputs=np.random.default_rng(1).normal(size=(4,32,32)).astype(np.float32)
        before=m.model_digest(model);rng=torch.get_rng_state().clone()
        metrics=m.training_metrics(model,inputs,[0,1,0,1],'cpu',2)
        self.assertTrue(model.training)
        self.assertEqual(before,m.model_digest(model))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(np.isfinite(metrics['eval_train_loss']))

    def test_data_leak_and_config_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture(root/'data');config=smoke_config(root/'config.json')
            m.inspect_data(root/'data',smoke=True)
            with self.assertRaisesRegex(ValueError,'TC10-r'):m.inspect_data(root/'data')
            (root/'data/images/0_4.bmp').write_bytes((root/'data/images/0_0.bmp').read_bytes())
            with self.assertRaisesRegex(ValueError,'cross'):m.inspect_data(root/'data',smoke=True)
            invalid=copy.deepcopy(config);invalid['seeds']=[42,42]
            with self.assertRaises(ValueError):m.validate_config(invalid)
            invalid=copy.deepcopy(config);invalid['rotation_degrees']=[1,45]
            with self.assertRaises(ValueError):m.validate_config(invalid)
            with self.assertRaises(ValueError):m.safe_name('../escape')

    def test_end_to_end_resume_import_analysis_and_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture(root/'data');smoke_config(root/'config.json')
            protocol,manifest,jobs=m.prepare(root,'smoke',root/'data',root/'config.json',smoke=True)
            with self.assertRaises(FileExistsError):m.prepare(root,'smoke',root/'data',root/'config.json',smoke=True)
            with self.assertRaisesRegex(ValueError,'Missing/incomplete'):load_study(root/'results/smoke')
            for job in jobs:m.run(root,'smoke',job['index'],root/'data','cpu')
            _,_,runs=load_study(root/'results/smoke')
            diagnostic=root/'results/smoke/checkpoint_evaluation/v1'
            subprocess.run([sys.executable,str(m.REPO/'tools/evaluate_training_checkpoints.py'),
                            '--root',str(root),'--study','smoke','--data-root',str(root/'data'),
                            '--output',str(diagnostic),'--device','cpu'],check=True,
                           env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            import csv
            with (diagnostic/'training_checkpoint_metrics.csv').open() as f:diagnostics=list(csv.DictReader(f))
            self.assertEqual(len(diagnostics),2)
            for row in diagnostics:
                with (root/'runs/smoke'/row['run_id']/'history.csv').open() as f:last=list(csv.DictReader(f))[-1]
                self.assertAlmostEqual(float(last['eval_train_loss']),float(row['eval_train_loss']),places=5)
                self.assertAlmostEqual(float(last['eval_train_accuracy']),float(row['eval_train_accuracy']),places=6)
            self.assertTrue((diagnostic/'complete.json').exists())

            with self.assertRaises(FileExistsError):m.run(root,'smoke',0,root/'data','cpu',resume=True)
            m.prepare(root,'resume',root/'data',root/'config.json',smoke=True)
            real_save=m.save_checkpoint
            def interrupt_after_checkpoint(path,state):
                real_save(path,state)
                raise RuntimeError('simulated interruption')
            with patch.object(m,'save_checkpoint',side_effect=interrupt_after_checkpoint):
                with self.assertRaisesRegex(RuntimeError,'simulated'):m.run(root,'resume',0,root/'data','cpu')
            recovery=root/'runs/resume'/jobs[0]['run_id']/'last.pt'
            original_recovery=recovery.read_bytes()
            state=torch.load(recovery,weights_only=True);state['job']=jobs[1];torch.save(state,recovery)
            with self.assertRaisesRegex(ValueError,'different seed/representation'):m.run(root,'resume',0,root/'data','cpu',resume=True)
            recovery.write_bytes(original_recovery)
            m.run(root,'resume',0,root/'data','cpu',resume=True)
            recovered=m.read_json(root/'results/resume'/jobs[0]['run_id']/'metadata.json')
            self.assertEqual(recovered['final_state_sha256'],runs[0]['metadata']['final_state_sha256'])
            source_hashes={str(p):m.digest(p.read_bytes()) for p in (root/'results/smoke').rglob('*') if p.is_file()}
            archive=root/'study.tar.gz';transfer.pack(root,'smoke',archive)
            self.assertEqual(source_hashes,{str(p):m.digest(p.read_bytes()) for p in (root/'results/smoke').rglob('*') if p.is_file()})
            with tarfile.open(archive) as bundle:
                self.assertFalse(any(Path(n).suffix in transfer.CHECKPOINT_SUFFIXES for n in bundle.getnames()))
            local=root/'copied_back';transfer.import_study(local,archive)
            self.assertFalse(list(local.rglob('*.pt')))
            _,_,compact_runs=load_study(local/'results/smoke')
            for original,compact in zip(runs,compact_runs):
                for suite in original['suites']:
                    for metric in ('predicted','balanced','consistency','class_accuracy','correct'):
                        np.testing.assert_array_equal(original['suites'][suite][metric],compact['suites'][suite][metric])
                marker=m.read_json(local/'results/smoke'/original['job']['run_id']/'complete.json')
                self.assertEqual(marker['compaction']['source_complete_sha256'],original['completion_sha256'])
            with self.assertRaises(FileExistsError):transfer.import_study(local,archive)
            full_archive=root/'full.tar.gz';transfer.pack(root,'smoke',full_archive,include_checkpoints=True,keep_logits=True)
            full_local=root/'full_copy';transfer.import_study(full_local,full_archive)
            self.assertEqual(len(list(full_local.rglob('last.pt'))),len(jobs))
            # Previous archives have no transfer marker and must still require checkpoints.
            legacy=root/'legacy.tar.gz'
            with tarfile.open(full_archive) as source,tarfile.open(legacy,'w:gz') as target:
                for member in source.getmembers():
                    if member.name!='runs/smoke/transfer.json':target.addfile(member,source.extractfile(member))
            transfer.import_study(root/'legacy_copy',legacy)
            checkpoint=full_local/'runs/smoke'/jobs[0]['run_id']/'last.pt'
            original_checkpoint=checkpoint.read_bytes();checkpoint.write_bytes(b'corrupt checkpoint')
            with self.assertRaisesRegex(ValueError,'Checkpoint checksum'):transfer.pack(full_local,'smoke',root/'corrupt.tar.gz',include_checkpoints=True)
            self.assertFalse((root/'corrupt.tar.gz').exists())
            checkpoint.write_bytes(original_checkpoint)
            checkpoint.unlink()
            with self.assertRaises(FileNotFoundError):transfer.validate_bundle(full_local,'smoke')
            output=analyze(local/'results/smoke')
            self.assertEqual(len(list((output/'figures').glob('*.png'))),8)
            self.assertEqual(len(list((output/'figures').glob('*.pdf'))),8)
            self.assertIn('SYNTHETIC SMOKE',(output/'SUMMARY.md').read_text())
            with self.assertRaises(FileExistsError):analyze(local/'results/smoke')
            # Check independently calculated accuracy matches analysis output.
            with np.load(local/'results/smoke'/jobs[0]['run_id']/'physical.npz') as archive:
                self.assertNotIn('logits',archive.files)
                self.assertEqual(archive['predictions'].dtype,np.uint8)
                measured=float((archive['predictions'][0]==archive['labels']).mean())
            self.assertAlmostEqual(measured,runs[0]['suites']['physical']['balanced'][0])
            # Even a rehashed transfer with mismatched source identities must be rejected.
            directory=local/'results/smoke'/jobs[0]['run_id'];path=directory/'physical.npz'
            with np.load(path,allow_pickle=False) as archive:arrays={k:archive[k] for k in archive.files}
            arrays['source_ids']=arrays['source_ids'][::-1];np.savez_compressed(path,**arrays)
            complete=m.read_json(directory/'complete.json');complete['artifacts']['physical.npz']=m.digest(path.read_bytes())
            m.write_json(directory/'complete.json',complete)
            with self.assertRaisesRegex(ValueError,'source order'):load_study(local/'results/smoke')
            # Editing a frozen protocol must be detected before another GPU fit starts.
            old=m.read_json(root/'runs/resume/protocol.json');old['config']['epochs']=3
            m.write_json(root/'runs/resume/protocol.json',old)
            with self.assertRaises(ValueError):m.run(root,'resume',1,root/'data','cpu')
            # Keep one visual QA copy outside temp cleanup when requested by the developer.
            if os.environ.get('LP_TEST_PREVIEW_DIR'):
                shutil.copytree(output,Path(os.environ['LP_TEST_PREVIEW_DIR']),dirs_exist_ok=True)

    def test_slurm_submission_without_a_real_scheduler(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);project=root/'project with spaces';project.mkdir()
            shutil.copytree(m.REPO/'slurm',project/'slurm')
            (project/'data').mkdir();study=project/'runs/smoke';study.mkdir(parents=True)
            m.write_json(study/'jobs.json',[{'run_id':'job0'},{'run_id':'job1'}])
            binary=root/'bin';binary.mkdir();(binary/'python').symlink_to(sys.executable)
            fake=binary/'sbatch';capture=root/'submitted.json'
            fake.write_text(f'#!{sys.executable}\nimport json,os,sys\nfrom pathlib import Path\nPath(os.environ["TEST_CAPTURE"]).write_text(json.dumps(sys.argv[1:]))\nprint("12345")\n')
            fake.chmod(0o755)
            environment={**os.environ,'PATH':str(binary)+os.pathsep+os.environ['PATH'],
                         'TEST_CAPTURE':str(capture),'LP_MAX_PARALLEL':'1','LP_EXCLUDE':'testnode'}
            def submit(*args):
                return subprocess.run(['bash',str(project/'slurm/submit_matched.sh'),'smoke',str(project/'data'),*args],
                                      env=environment,capture_output=True,text=True)
            preview=submit('--dry-run')
            self.assertEqual(preview.returncode,0,preview.stderr)
            self.assertIn('--array=0-1%1',preview.stdout)
            self.assertFalse(capture.exists());self.assertFalse((study/'slurm').exists())
            environment.update(LP_GRES='shard:1',LP_CPUS='4',LP_MEM='8G')
            shared=submit('--dry-run')
            self.assertIn('--gres=shard:1',shared.stdout)
            self.assertIn('--cpus-per-task=4',shared.stdout)
            self.assertIn('--mem=8G',shared.stdout)
            environment['LP_GRES']='invalid;exit'
            self.assertNotEqual(submit('--dry-run').returncode,0)
            environment['LP_GRES']='shard:1'
            result=submit('--indices','1')
            self.assertEqual(result.returncode,0,result.stderr)
            args=json.loads(capture.read_text())
            self.assertIn('--array=1%1',args);self.assertIn('--exclude=testnode',args)
            self.assertEqual(args[-4:],[str(project),'smoke',str(project/'data'),'false'])
            self.assertIn('12345',(study/'submissions.tsv').read_text())
            for indices in ('2','1-0','0,0','0;exit'):
                self.assertNotEqual(submit('--indices',indices).returncode,0)
            (study/'job0').mkdir();m.write_json(study/'job0/status.json',{'state':'failed'})
            self.assertNotEqual(submit('--indices','0').returncode,0)
            self.assertEqual(submit('--indices','0','--resume').returncode,0)
            m.write_json(study/'job0/status.json',{'state':'complete'})
            self.assertNotEqual(submit('--indices','0','--resume').returncode,0)

    def test_archive_traversal_and_statistics(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=root/'bad.tar.gz'
            with tarfile.open(path,'w:gz') as archive:
                entry=tarfile.TarInfo('../escape');entry.size=1;archive.addfile(entry,io.BytesIO(b'x'))
            with self.assertRaises(ValueError):transfer.import_study(root/'import',path)
            self.assertFalse((root/'escape').exists())
        a=np.zeros((3,4,5));b=np.ones((3,4,5))
        np.testing.assert_array_equal(paired_interval(a,b,worst=True),[1,1])
        np.testing.assert_array_equal(paired_interval(a,a),[0,0])


if __name__=='__main__':unittest.main()
