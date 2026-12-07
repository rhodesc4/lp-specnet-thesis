import copy
import csv
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from lpspecnet import matched as m, kth_blurpool as k
from lpspecnet.matched_analysis import analyze, load_study
from lpspecnet.squeezenet_ablation import parameter_digest
from test_kth_polar import fixture
from test_matched import transfer


class KTHBlurPoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_budget_recipe_and_initialization(self):
        config = m.read_json(m.REPO/"configs/matched_kth_blurpool_224.json")
        k.validate_protocol(config)
        baseline = m.read_json(m.REPO/"configs/matched_kth_backbone_224.json")
        self.assertEqual(config, dict(baseline, experiment=k.EXPERIMENT))
        jobs = m.study_jobs(config)
        self.assertEqual(len(jobs), 8)
        self.assertEqual(len({j["run_id"] for j in jobs}), 8)
        self.assertTrue(all(j["circular"] and j["blurpool"] for j in jobs))
        for key, value in (("epochs", 150), ("seeds", [42, 43]), ("image_size", 200),
                           ("learning_rate", .0003), ("rotation_augmentation", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                k.validate_protocol(dict(config, **{key: value}))
        for new, old in zip(jobs[:2], m.study_jobs(baseline)[:2]):
            torch.manual_seed(42); a = m.build_job_model(new, 11)
            torch.manual_seed(42); b = m.build_job_model(old, 11)
            self.assertEqual(parameter_digest(a), parameter_digest(b))
            self.assertEqual(sum(p.numel() for p in a.parameters()), sum(p.numel() for p in b.parameters()))
            self.assertNotEqual(m.model_digest(a), m.model_digest(b))
            self.assertEqual(tuple(a(torch.randn(2, 1, 224, 224)).shape), (2, 11))

    def test_reference_guards_eight_fits_transfer_and_analysis(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); fixture(root/"data")
            config = m.read_json(m.REPO/"configs/matched_kth_backbone_224.json")
            config.update(epochs=2, batch_size=4, rotation_degrees=[0, 90])
            m.write_json(root/"baseline.json", config)
            _, manifest, old_jobs = m.prepare(root, k.REFERENCE, root/"data", root/"baseline.json", True)
            for job in old_jobs:
                m.run(root, k.REFERENCE, job["index"], root/"data", "cpu")
            reference = root/"results"/k.REFERENCE
            original, _, old_runs = load_study(reference)
            config["experiment"] = k.EXPERIMENT
            m.write_json(root/"new.json", config)
            with self.assertRaisesRegex(ValueError, "datasets differ"):
                k.prepare_reference(root, dict(manifest, classes=["wrong"]), config, True)
            with self.assertRaisesRegex(ValueError, "settings differ"):
                k.prepare_reference(root, manifest, dict(config, epochs=3), True)
            local_runtime = m.runtime(torch.device("cpu"))
            with patch.object(m, "runtime", return_value=dict(local_runtime, torch="wrong")):
                with self.assertRaisesRegex(ValueError, "Preparation software"):
                    k.prepare_reference(root, manifest, config, True)
            # The source check allows registration and the guard, but not altered numerical helpers.
            k.compatible_source(reference)
            other = root/"altered"; shutil.copytree(m.REPO/"src", other/"src")
            path = other/"src/lpspecnet/matched.py"
            path.write_text(path.read_text().replace("drop_last=True", "drop_last=False"))
            with patch.object(m, "REPO", other), self.assertRaisesRegex(ValueError, "implementation changed"):
                k.compatible_source(reference)
            protocol, _, jobs = m.prepare(root, k.EXPERIMENT, root/"data", root/"new.json", True)
            self.assertEqual(protocol["augmentation"], "none")
            self.assertEqual(len(protocol["blurpool_control"]["reference"]["runs"]), 8)
            shutil.copytree(m.REPO/"slurm", root/"slurm")
            dry = subprocess.run(["bash", str(root/"slurm/submit_matched.sh"), k.EXPERIMENT,
                                  str(root/"data"), "--dry-run"], capture_output=True, text=True,
                                 env=dict(os.environ, LP_MAX_PARALLEL="8"))
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertIn("--array=0-7%8", dry.stdout)
            for job in jobs:
                m.run(root, k.EXPERIMENT, job["index"], root/"data", "cpu")
            results = root/"results"/k.EXPERIMENT
            _, _, runs = load_study(results)
            self.assertEqual(len(k.comparison_runs(protocol, manifest, runs, reference)), 16)
            with self.assertRaisesRegex(ValueError, "reference-results"):
                analyze(results)
            for key, value in (("initial_parameters_sha256", "wrong"), ("parameters", -1)):
                bad = copy.deepcopy(runs[0]["metadata"]); bad[key] = value
                with self.assertRaisesRegex(ValueError, "initialization"):
                    k.validate_metadata(protocol, bad)
            bad = copy.deepcopy(runs[0]["metadata"]); bad["runtime"]["torchvision"] = "wrong"
            with self.assertRaisesRegex(ValueError, "software/device"):
                k.validate_metadata(protocol, bad)
            with self.assertRaisesRegex(ValueError, "Missing frozen"):
                k.validate_metadata({}, runs[0]["metadata"])
            # Compact both studies; the frozen identity uses predictions, not NPZ representation.
            for study in (k.REFERENCE, k.EXPERIMENT):
                archive = root/f"{study}.tar.gz"
                transfer.pack(root, study, archive)
                transfer.import_study(root/"mac", archive)
            self.assertFalse(list((root/"mac").rglob("*.pt")))
            copied = root/"mac/results"
            output = analyze(copied/k.EXPERIMENT, reference_results=copied/k.REFERENCE)
            self.assertEqual(len(list((output/"figures").glob("*.png"))), 6)
            self.assertEqual(len(list((output/"figures").glob("*.pdf"))), 6)
            with (output/"convergence.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 16)
            for path in output.glob("confusion_*.csv"):
                self.assertEqual(np.loadtxt(path, delimiter=",").sum(), 16)
            with self.assertRaises(FileExistsError):
                analyze(copied/k.EXPERIMENT, reference_results=copied/k.REFERENCE)
            # Known asymmetric BP effects catch reversed signs and incorrect averaging.
            controlled = copy.deepcopy(old_runs + runs)
            for run in controlled:
                right = run["job"]["blurpool"] == (run["job"]["fold"] != "d")
                run["suites"]["physical"]["balanced"][:] = float(right)
            with patch.object(k, "comparison_runs", return_value=controlled):
                known = k.analyze(results, "known", protocol, manifest, runs, reference)
            with (known/"paired_differences.csv").open() as f:
                paired = list(csv.DictReader(f))
            self.assertEqual([float(r["native_BP_on_minus_off_pp"]) for r in paired],
                             [100., 100., 100., -100.]*2)
            self.assertIn("+50.00", (known/"SUMMARY.md").read_text())
            # Even rehashed edits to the reference history must break the frozen pairing.
            directory = copied/k.REFERENCE/old_jobs[0]["run_id"]
            history = directory/"history.csv"; text = history.read_text()
            lines = text.splitlines(); cells = lines[1].split(","); cells[1] = "9.123"
            lines[1] = ",".join(cells); history.write_text("\n".join(lines)+"\n")
            complete = m.read_json(directory/"complete.json")
            complete["artifacts"]["history.csv"] = m.digest(history.read_bytes())
            m.write_json(directory/"complete.json", complete)
            with self.assertRaisesRegex(ValueError, "frozen BlurPool contract"):
                k.comparison_runs(protocol, manifest, runs, copied/k.REFERENCE)
            if os.environ.get("LP_KTH_BLURPOOL_PREVIEW"):
                shutil.copytree(output, Path(os.environ["LP_KTH_BLURPOOL_PREVIEW"]), dirs_exist_ok=True)


if __name__ == "__main__":
    unittest.main()
