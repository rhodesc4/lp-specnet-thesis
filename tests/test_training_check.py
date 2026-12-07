import csv
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from lpspecnet import matched as m, training_check as c
from lpspecnet.matched_analysis import load_study, analyze
from test_matched import fixture, transfer


class TrainingCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_split_budget_and_guardrails(self):
        config=m.read_json(m.REPO/'configs/matched_outex_training_check.json');c.validate_protocol(config)
        jobs=m.study_jobs(config)
        self.assertEqual(len(jobs),12);self.assertEqual([j['phase'] for j in jobs],['pilot']*6+['final']*6)
        self.assertTrue(all(j['circular'] and not j['blurpool'] for j in jobs))
        with self.assertRaises(ValueError):m.validate_config(dict(config,learning_rates=[.01]))
        with self.assertRaises(ValueError):c.validate_protocol(dict(config,epochs=150))
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);fixture(root/'data');manifest=m.inspect_data(root/'data',True)
            split=c.pilot_manifest(manifest,2026)
            self.assertEqual(split,c.pilot_manifest(manifest,2026))
            official_test={r['id'] for r in manifest['records'] if r['split']=='test'}
            self.assertFalse(official_test & {r['id'] for r in split['records']})
            self.assertEqual([sum(r['split']==s for r in split['records']) for s in ('train','test')],[6,2])
            self.assertEqual(m.job_manifest(manifest,jobs[6]),manifest)
            config.update(epochs=2,batch_size=2,rotation_degrees=[0,90],translations=[[0,0]],exact_roll_bins=[0,1])
            m.write_json(root/'config.json',config)
            p,_,_=m.prepare(root,'check',root/'data',root/'config.json',True)
            with self.assertRaises(FileNotFoundError):m.run(root,'check',6,root/'data','cpu')
            self.assertFalse((root/'runs/check'/jobs[6]['run_id']).exists())
            with patch.object(m,'evaluate',side_effect=AssertionError('Pilot touched official test evaluator')):
                for j in jobs[:6]:m.run(root,'check',j['index'],root/'data','cpu')
            p,_,pilots=load_study(root/'results/check',phase='pilot')
            expected=c.selection_from_runs(p,pilots)
            # Selection ignores any external test metrics; deterministic ties choose lower LR.
            fake=[]
            for r in pilots:
                v=dict(r);v['history']=[dict(r['history'][-1],val_loss=.1)]
                v['suites']={'validation':{'balanced':np.array([.5])}};fake.append(v)
            self.assertEqual(set(c.selection_from_runs(p,fake)['selected_learning_rates'].values()),{.0001})
            self.assertEqual(c.select(root,'check'),expected)
            self.assertEqual(c.select(root,'check'),expected)
            original_selection=(root/'runs/check/selection.json').read_bytes()
            broken=dict(expected,selected_learning_rates={b:.2 for b in c.BACKBONES})
            m.write_json(root/'runs/check/selection.json',broken)
            with self.assertRaisesRegex(ValueError,'Selection provenance'):m.run(root,'check',6,root/'data','cpu')
            (root/'runs/check/selection.json').write_bytes(original_selection)
            for j in jobs[6:]:m.run(root,'check',j['index'],root/'data','cpu')
            _,_,runs=load_study(root/'results/check');self.assertEqual(len(runs),12)
            archive=root/'check.tar.gz';transfer.pack(root,'check',archive);transfer.import_study(root/'mac',archive)
            self.assertFalse(list((root/'mac').rglob('*.pt')))
            from matplotlib.axes import Axes
            original_plot=Axes.plot
            def numeric_epochs(ax, xs, *args, **kwargs):
                self.assertTrue(np.issubdtype(np.asarray(xs).dtype, np.number), 'Epochs must not become categorical CSV strings')
                return original_plot(ax, xs, *args, **kwargs)
            with patch.object(Axes, 'plot', numeric_epochs):
                output=analyze(root/'mac/results/check')
            self.assertEqual(len(list((output/'figures').glob('*.png'))),8)
            with (output/'final_metrics.csv').open() as f:finals=list(csv.DictReader(f))
            self.assertEqual(len(finals),6)
            self.assertTrue(all(float(r['learning_rate'])==expected['selected_learning_rates'][r['backbone']] for r in finals))
            with self.assertRaises(FileExistsError):analyze(root/'mac/results/check')
            # End-to-end resume at a selected LR reproduces the uninterrupted final fit.
            m.prepare(root,'resume',root/'data',root/'config.json',True)
            # Pilot artifacts are protocol-bound, so train this tiny synthetic pilot set again.
            for j in jobs[:6]:m.run(root,'resume',j['index'],root/'data','cpu')
            c.select(root,'resume');real_save=m.save_checkpoint
            def interrupt(path,state):real_save(path,state);raise RuntimeError('simulated interruption')
            with patch.object(m,'save_checkpoint',side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError,'simulated'):m.run(root,'resume',9,root/'data','cpu')
            m.run(root,'resume',9,root/'data','cpu',resume=True)
            recovered=m.read_json(root/'results/resume'/jobs[9]['run_id']/'metadata.json')
            self.assertEqual(recovered['final_state_sha256'],runs[9]['metadata']['final_state_sha256'])

    def test_submission_dependencies_without_cluster(self):
        with tempfile.TemporaryDirectory() as t:
            import shutil
            root=Path(t);project=root/'project';project.mkdir();(project/'slurm/jobs').mkdir(parents=True)
            for name in ('submit_training_check.sh','submit_inference_timing.sh','jobs/inference_timing.slurm','jobs/matched_outex.slurm','jobs/select_training_check.slurm'):
                shutil.copy2(m.REPO/'slurm'/name,project/'slurm'/name)
            shutil.copytree(m.REPO/'src',project/'src');shutil.copytree(m.REPO/'configs',project/'configs')
            config=m.read_json(project/'configs/matched_outex_training_check.json')
            # Compute the fake project's source hash in that project, not the real checkout.
            env=dict(os.environ,PYTHONPATH=str(project/'src'),PYTHONDONTWRITEBYTECODE='1')
            out=subprocess.run([str(Path(os.sys.executable)),'-c','from lpspecnet import matched as m; print(m.digest(m.canonical(m.source_manifest())))'],env=env,cwd=project,capture_output=True,text=True,check=True)
            run=project/'runs/check';run.mkdir(parents=True);(project/'data').mkdir()
            m.write_json(run/'protocol.json',{'config':config,'source_sha256':out.stdout.strip()});m.write_json(run/'jobs.json',m.study_jobs(config))
            fakebin=root/'bin';fakebin.mkdir();log=root/'submissions.txt';counter=root/'counter'
            python=fakebin/'python';python.symlink_to(os.sys.executable)
            sbatch=fakebin/'sbatch';sbatch.write_text('#!/usr/bin/env python3\nfrom pathlib import Path\nimport os,sys\np=Path(os.environ["COUNTER"]);n=int(p.read_text())+1 if p.exists() else 100\np.write_text(str(n))\nwith open(os.environ["SUBMIT_LOG"],"a") as f:f.write(" ".join(sys.argv[1:])+"\\n")\nprint(n)\n');sbatch.chmod(0o755)
            env.update(PATH=str(fakebin)+os.pathsep+os.environ['PATH'],COUNTER=str(counter),SUBMIT_LOG=str(log))
            command=['bash',str(project/'slurm/submit_training_check.sh'),'check',str(project/'data')]
            dry=subprocess.run(command+['--dry-run'],env=env,capture_output=True,text=True)
            self.assertEqual(dry.returncode,0,dry.stderr);self.assertIn('0-5%6',dry.stdout);self.assertIn('6-11%6',dry.stdout);self.assertFalse(log.exists())
            submitted=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertEqual(submitted.returncode,0,submitted.stderr)
            lines=log.read_text().splitlines();self.assertEqual(len(lines),3)
            self.assertIn('--dependency=afterok:100',lines[1]);self.assertIn('--dependency=afterok:101',lines[2])
            again=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertNotEqual(again.returncode,0);self.assertEqual(len(log.read_text().splitlines()),3)
            timing=project/'runs/timing';timing.mkdir()
            m.write_json(timing/'protocol.json',{'kind':'inference_timing','source_sha256':out.stdout.strip()})
            command=['bash',str(project/'slurm/submit_inference_timing.sh'),'timing',str(project/'data')]
            dry=subprocess.run(command+['--dry-run'],env=env,capture_output=True,text=True)
            self.assertEqual(dry.returncode,0,dry.stderr);self.assertEqual(len(log.read_text().splitlines()),3)
            submitted=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertEqual(submitted.returncode,0,submitted.stderr);self.assertEqual(len(log.read_text().splitlines()),4)
            again=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertNotEqual(again.returncode,0);self.assertEqual(len(log.read_text().splitlines()),4)
            self.assertIn('#SBATCH --exclusive',(project/'slurm/jobs/inference_timing.slurm').read_text())


if __name__=='__main__':unittest.main()
