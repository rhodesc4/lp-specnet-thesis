"""Frozen, paired Outex and KTH experiments. Run python -m lpspecnet.matched --help."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from collections import Counter
from datetime import datetime, timezone

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from lpspecnet.data.outex import load_outex, parse_defs, _locate
from lpspecnet.data.uiuc import load_gray_square
from lpspecnet.features.logpolar import cartesian_fft, logpolar_fft, _normalize
from lpspecnet.models.lpspecnet import TextureClassifier

REPO = Path(__file__).resolve().parents[2]
REPRESENTATIONS = ("spatial_logpolar", "fourier_logpolar", "spatial_cartesian", "fourier_cartesian", "spatial_linearpolar", "spatial_ordinarypolar", "fourier_ordinarypolar")
SOURCE_PATHS = ("src", "tools", "configs", "slurm", "tests", "docs", "reproduce")
SCHEMA = 1


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def safe_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise ValueError("Study/analysis names must be 1–80 letters, digits, underscores or hyphens.")
    return value


def source_files():
    files = []
    for directory in SOURCE_PATHS:
        files.extend(p for p in (REPO / directory).rglob("*")
                     if p.is_file() and p.suffix in {".py", ".json", ".sh", ".slurm", ".md"}
                     and "__pycache__" not in p.parts)
    files.extend(REPO / f for f in ("pyproject.toml", "requirements.txt", "README.md", ".gitignore"))
    return sorted(set(p for p in files if p.exists()))


def source_manifest():
    return {str(p.relative_to(REPO)): digest(p.read_bytes()) for p in source_files()}


def git_info():
    def command(*args):
        p = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    return {"commit": command("rev-parse", "HEAD"), "status": command("status", "--porcelain")}


def experiment_module(config):
    if config.get("experiment") == "kth_flp_ablation_224_v1":
        from lpspecnet import kth_flp_ablation
        return kth_flp_ablation
    if config.get("experiment") == "kth_squeezenet_flp_components_224_v1":
        from lpspecnet import kth_squeezenet_flp
        return kth_squeezenet_flp
    if config.get("experiment") == "kth_flp_components_224_v1":
        from lpspecnet import kth_flp_components
        return kth_flp_components
    if config.get("experiment") in {"outex_lpspecnet_representations_224_v1", "kth_lpspecnet_representations_224_v1"}:
        from lpspecnet import representation_backbones
        return representation_backbones
    if config.get("experiment") in {"outex_representations_224_v1", "kth_representations_224_v1"}:
        from lpspecnet import representation_comparison
        return representation_comparison
    if config.get("experiment") == "kth_blurpool_224_v1":
        from lpspecnet import kth_blurpool
        return kth_blurpool
    if config.get("experiment") == "kth_backbone_224_v1":
        from lpspecnet import kth_backbone
        return kth_backbone
    if config.get("experiment") == "outex_training_check_v1":
        from lpspecnet import training_check
        return training_check
    from lpspecnet import squeezenet_ablation
    return squeezenet_ablation


def validate_config(config):
    expected = {"dataset", "representations", "seeds", "image_size", "epochs", "batch_size",
                "learning_rate", "weight_decay", "rotation_degrees", "translations", "exact_roll_bins"}
    if "experiment" in config:
        expected.add("experiment")
        if config["experiment"] == "outex_training_check_v1":
            expected.update({"learning_rates", "validation_seed"})
        experiment_module(config).validate_config(config)
    if config.get("dataset") == "kth_tips2b":
        expected.add("folds")
    if set(config) != expected:
        raise ValueError(f"Config keys differ: {set(config) ^ expected}")
    if config["dataset"] not in {"outex_tc10_r", "kth_tips2b"}:
        raise ValueError("Supported protocols: Outex TC10-r and KTH-TIPS2-b.")
    reps = config["representations"]
    if len(reps) != len(set(reps)) or not set(reps) <= set(REPRESENTATIONS):
        raise ValueError("Invalid/duplicate representations.")
    kth = config["dataset"] == "kth_tips2b"
    kth_reps = ["spatial_linearpolar"] if config.get("experiment") in {"kth_backbone_224_v1", "kth_blurpool_224_v1"} else ["spatial_linearpolar", "spatial_logpolar"]
    if config.get("experiment") in {"kth_representations_224_v1", "kth_lpspecnet_representations_224_v1"}:
        from lpspecnet.representation_comparison import REPRESENTATIONS as comparison_reps
        kth_reps = list(comparison_reps)
    if config.get("experiment") in {"kth_flp_components_224_v1", "kth_squeezenet_flp_components_224_v1", "kth_flp_ablation_224_v1"}:
        kth_reps = ["fourier_logpolar"]
    if kth and (reps != kth_reps or config["folds"] != list("abcd") or config["seeds"] != [42]):
        raise ValueError("KTH requires the registered representations, four specimen folds a–d and seed 42.")
    if not kth and reps != ["spatial_linearpolar"] and not {"spatial_logpolar", "fourier_logpolar"} <= set(reps):
        raise ValueError("Require the original LP pair or the registered single-arm linear-polar control.")
    for key in ("image_size", "epochs", "batch_size"):
        if type(config[key]) is not int or config[key] < {"image_size": 32, "epochs": 1, "batch_size": 2}[key]:
            raise ValueError(f"Invalid {key}.")
    if config["image_size"] % 2:
        raise ValueError("Use an even image size to retain the audited FFT centering convention.")
    for key in ("learning_rate", "weight_decay"):
        if not np.isfinite(config[key]) or config[key] < 0 or (key == "learning_rate" and config[key] == 0):
            raise ValueError(f"Invalid {key}.")
    seeds = config["seeds"]
    if not seeds or len(seeds) != len(set(seeds)) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Seeds must be distinct integers in [0, 2**32).")
    for key, maximum in (("rotation_degrees", 180), ("exact_roll_bins", config["image_size"] // 2)):
        values = config[key]
        if not values or values[0] != 0 or len(values) != len(set(values)) or any(type(x) is not int or not 0 <= x <= maximum for x in values):
            raise ValueError(f"Invalid {key}; must start at zero and contain unique integer values.")
    translations = config["translations"]
    if not translations or translations[0] != [0, 0]:
        raise ValueError("Translations must start with [0, 0].")
    if any(len(t) != 2 or any(type(x) is not int or abs(x) >= config["image_size"] // 2 for x in t) for t in translations):
        raise ValueError("Invalid finite translations.")
    if len({tuple(t) for t in translations}) != len(translations):
        raise ValueError("Duplicate translations.")


def study_jobs(config):
    if "experiment" in config:
        return experiment_module(config).study_jobs(config)
    jobs = []
    for fold in config.get("folds", [None]):
        for seed in config["seeds"]:
            for rep in config["representations"]:
                job = {"index": len(jobs), "representation": rep, "seed": seed,
                       "run_id": f"{rep}__seed-{seed:010d}"}
                if fold is not None:
                    job.update(fold=fold, run_id=f"{rep}__fold-{fold}__seed-{seed:010d}")
                jobs.append(job)
    return jobs


def job_manifest(manifest, job):
    if job.get("phase") == "pilot":
        from lpspecnet.training_check import pilot_manifest
        return pilot_manifest(manifest, job["validation_seed"])
    if "fold" not in job:
        return manifest
    return {**manifest, "records": [dict(r, split="test" if r["specimen"] == job["fold"] else "train")
                                    for r in manifest["records"]]}


def inspect_study_data(data_root, config, smoke):
    if config["dataset"] == "kth_tips2b":
        from lpspecnet.kth_polar import inspect_data as inspect_kth
        return inspect_kth(data_root, smoke)
    return inspect_data(data_root, smoke)


def inspect_data(data_root, smoke=False):
    root = Path(data_root).resolve()
    names, train, test, test_angles = load_outex(root)
    angle_map = parse_defs(_locate(root, "defs.txt"))
    records, seen_ids, split_hashes, hash_labels = [], set(), {"train": set(), "test": set()}, {}
    for split, items in (("train", train), ("test", test)):
        for path, label in items:
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f"Image escapes the dataset root: {path}")
            identity = str(resolved.relative_to(root))
            if identity in seen_ids or not 0 <= label < len(names):
                raise ValueError(f"Duplicate image ID or invalid label: {identity}")
            seen_ids.add(identity)
            sha = digest(resolved.read_bytes())
            if not smoke:
                with Image.open(resolved) as image:
                    if image.size != (128, 128) or image.mode != "L":
                        raise ValueError(f"Expected a 128x128 grayscale TC10-r image: {identity}")
            if sha in hash_labels and hash_labels[sha] != label:
                raise ValueError(f"Identical image bytes have conflicting labels: {identity}")
            hash_labels[sha] = label
            split_hashes[split].add(sha)
            records.append({"id": identity, "label": label, "class_name": names[label],
                            "split": split, "acquisition_angle": angle_map[path.name], "sha256": sha})
    if split_hashes["train"] & split_hashes["test"]:
        raise ValueError("Byte-identical images cross the train/test split.")
    if any(r["acquisition_angle"] != 0 for r in records if r["split"] == "train"):
        raise ValueError("Training images must all have native angle zero.")
    if not train or not test or not names or any(n is None for n in names):
        raise ValueError("Dataset has empty splits or invalid classes.")
    counts = {s: Counter(r["label"] for r in records if r["split"] == s) for s in ("train", "test")}
    if any(set(counts[s]) != set(range(len(names))) for s in counts):
        raise ValueError("Every class must occur in both splits.")
    if not smoke:
        if len(names) != 24 or set(counts["train"].values()) != {20} or set(counts["test"].values()) != {160}:
            raise ValueError("Expected TC10-r: 24 classes, 20 train and 160 test images/class.")
        if set(test_angles) != {5, 10, 15, 30, 45, 60, 75, 90}:
            raise ValueError("Unexpected TC10-r native test angles.")
        for label in range(24):
            angles = Counter(r["acquisition_angle"] for r in records if r["split"] == "test" and r["label"] == label)
            if set(angles.values()) != {20}:
                raise ValueError("Expected 20 test images per class/native angle.")
    return {"classes": names, "records": records,
            "duplicate_bytes_within_split": {s: sum(counts[s].values())-len(split_hashes[s]) for s in counts}}


def prepare(root, study, data_root, config_path, smoke=False):
    safe_name(study)
    root = Path(root)
    run_root, result_root = root / "runs" / study, root / "results" / study
    if run_root.exists() or result_root.exists():
        raise FileExistsError("Study already exists. Use a new study name; never overwrite a study.")
    config = read_json(config_path)
    validate_config(config)
    if "experiment" in config:
        experiment_module(config).validate_protocol(config, smoke)
    if config["dataset"] == "kth_tips2b" and "experiment" not in config:
        from lpspecnet.kth_polar import validate_protocol
        validate_protocol(config, smoke)
    manifest = inspect_study_data(data_root, config, smoke)
    jobs = study_jobs(config)
    if any(sum(r["split"] == "train" for r in job_manifest(manifest, job)["records"]) < config["batch_size"] for job in jobs):
        raise ValueError("Training set is smaller than one batch.")
    source = source_manifest()
    protocol = {"schema": SCHEMA, "study": study, "created_at": now(), "config": config,
                "synthetic_smoke": smoke, "manifest_sha256": digest(canonical(manifest)),
                "source_sha256": digest(canonical(source)), "git": git_info(),
                "selection": "fixed_final_epoch_no_validation_or_test_selection",
                "augmentation": "none", "model": "CNN-only; k3; circular theta for LP; BP stages; unfiltered stem",
                "normalization": "per-image min-max after representation; Fourier uses log1p magnitude",
                "lp_centers": "spatial: pixel center (N-1)/2; Fourier: DC index N//2; same OpenCV log(1+r) grid",
                "physical_transform": "translation then rotation, composed into one bilinear warp about pixel center; REFLECT_101",
                "test_sources": "every official test image; never training images"}
    if config["dataset"] == "kth_tips2b" and "experiment" not in config:
        from lpspecnet.polar_control import sampling_geometry
        protocol.update(test_sources="held-out specimen letter within every material; all acquisition scales retained",
                        lp_centers="both spatial arms: pixel center (N-1)/2; equal first/last sampled radius",
                        normalization="grayscale, center-square crop, bilinear resize; per-image representation min-max",
                        sampling_geometry=sampling_geometry(config["image_size"]),
                        primary_endpoint="mean native balanced accuracy across four fixed specimen folds",
                        difference="spatial_linearpolar minus spatial_logpolar",
                        decision_gate={"native_mean_gain_pp": 2, "positive_native_folds": 3, "maximum_worst_rotation_harm_pp": 1},
                        limitations="one seed; overlapping training folds; no held-out scales; no population confidence interval")
    if "experiment" in config:
        protocol.update(experiment_module(config).protocol_details(config))
        if config["experiment"] == "outex_training_check_v1":
            from lpspecnet.training_check import pilot_manifest
            protocol["pilot_split_sha256"] = digest(canonical(pilot_manifest(manifest, config["validation_seed"])))
    if config.get("experiment") == "kth_blurpool_224_v1":
        from lpspecnet.kth_blurpool import prepare_reference
        protocol["blurpool_control"] = prepare_reference(root, manifest, config, smoke)
    if config.get("experiment") in {"outex_lpspecnet_representations_224_v1", "kth_lpspecnet_representations_224_v1"}:
        from lpspecnet.representation_backbones import prepare_reference
        protocol["backbone_reference"] = prepare_reference(root, manifest, config, smoke)
    if config.get("experiment") == "kth_flp_components_224_v1":
        from lpspecnet.kth_flp_components import prepare_reference
        protocol["component_references"] = prepare_reference(root, manifest, config, smoke)
    if config.get("experiment") == "kth_squeezenet_flp_components_224_v1":
        from lpspecnet.kth_squeezenet_flp import prepare_reference
        protocol["squeezenet_component_references"] = prepare_reference(root, manifest, config, smoke)
    if config.get("experiment") == "kth_flp_ablation_224_v1":
        from lpspecnet.kth_flp_ablation import prepare_reference
        protocol["component_references"] = prepare_reference(root, manifest, config, smoke)
    run_root.mkdir(parents=True)
    provenance = result_root / "provenance"
    provenance.mkdir(parents=True)
    for name, obj in (("protocol.json", protocol), ("manifest.json", manifest), ("jobs.json", jobs), ("source_manifest.json", source)):
        write_json(run_root / name, obj)
        write_json(provenance / name, obj)
    with zipfile.ZipFile(provenance / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in source:
            archive.write(REPO / path, path)
    print(f"Prepared {study}: {len(jobs)} jobs; sources frozen; synthetic_smoke={smoke}")
    return protocol, manifest, jobs


def represent(image, representation):
    if representation == "fourier_logpolar":
        result = logpolar_fft(image, image.shape[0], image.shape[1])
    elif representation == "fourier_cartesian":
        result = cartesian_fft(image, image.shape[0])
    elif representation == "spatial_cartesian":
        result = _normalize(image)
    elif representation == "spatial_logpolar":
        n = image.shape[0]
        polar = cv2.warpPolar(image, (n, n), ((n-1)/2, (n-1)/2), n//2,
                              cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR)
        result = _normalize(polar)
    elif representation == "fourier_ordinarypolar":
        from lpspecnet.features.logpolar import compute_fft_magnitude
        from lpspecnet.polar_control import linear_radius
        n = image.shape[0]
        polar = cv2.warpPolar(compute_fft_magnitude(image, window=False), (n, n), (n//2, n//2),
                              linear_radius(n), cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR)
        result = _normalize(polar)
    elif representation in {"spatial_linearpolar", "spatial_ordinarypolar"}:
        from lpspecnet.polar_control import linear_radius
        n = image.shape[0]
        polar = cv2.warpPolar(image, (n, n), ((n-1)/2, (n-1)/2), linear_radius(n),
                              cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR)
        result = _normalize(polar)
    else:
        raise ValueError(representation)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite representation.")
    return np.ascontiguousarray(result, dtype=np.float32)


def physical_transform(image, angle, dx, dy):
    n = image.shape[0]
    rotation = cv2.getRotationMatrix2D(((n-1)/2, (n-1)/2), angle, 1.)
    translation = np.array([[1., 0., dx], [0., 1., dy], [0., 0., 1.]])
    matrix = rotation @ translation
    return cv2.warpAffine(image, matrix, (n, n), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def build_model(representation, n_classes):
    return TextureClassifier(num_classes=n_classes, use_dsp=False,
                             circular=representation.endswith("polar"), blurpool=True)


def build_job_model(job, n_classes):
    if "backbone" in job:
        from lpspecnet.squeezenet_ablation import build_model as build_ablation
        return build_ablation(job, n_classes)
    return build_model(job["representation"], n_classes)


def model_digest(model):
    # Parameter names differ between wrapped and ordinary convolutions; values are the pairing contract.
    sha = hashlib.sha256()
    for tensor in model.state_dict().values():
        array = tensor.detach().cpu().contiguous().numpy()
        sha.update(str(array.shape).encode()); sha.update(array.tobytes())
    return sha.hexdigest()


def runtime(device):
    return {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "numpy": np.__version__, "opencv": cv2.__version__, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID")}


def save_checkpoint(path, obj):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def write_history(path, history):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_accuracy", "learning_rate", "seconds", "eval_train_loss", "eval_train_accuracy"] + (["val_loss", "val_accuracy"] if history and "val_loss" in history[0] else []))
        writer.writeheader(); writer.writerows(history)
    temporary.replace(path)


def load_images(root, records, size):
    return np.stack([load_gray_square(Path(root)/r["id"], size) for r in records])


@torch.no_grad()
def predict(model, arrays, device, batch_size):
    outputs = []
    for start in range(0, len(arrays), batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(arrays[start:start+batch_size, None])).to(device)
        outputs.append(model(batch).cpu().numpy())
    logits = np.concatenate(outputs)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite predictions.")
    return logits


def training_metrics(model, inputs, labels, device, batch_size):
    was_training = model.training
    model.eval()
    try:
        logits = torch.from_numpy(predict(model, inputs, device, batch_size))
        labels = torch.as_tensor(labels, dtype=torch.long).cpu()
        return {"eval_train_loss": float(torch.nn.functional.cross_entropy(logits, labels)),
                "eval_train_accuracy": float((logits.argmax(1) == labels).float().mean())}
    finally:
        model.train(was_training)


def evaluate(model, data_root, manifest, config, representation, device, destination):
    model.eval()
    records = [r for r in manifest["records"] if r["split"] == "test"]
    images = load_images(data_root, records, config["image_size"])
    base = np.stack([represent(im, representation) for im in images])
    baseline = predict(model, base, device, config["batch_size"])
    labels = np.array([r["label"] for r in records], dtype=np.int64)
    ids = np.array([r["id"] for r in records])
    native_angles = np.array([r["acquisition_angle"] for r in records])
    destination.mkdir(parents=True, exist_ok=True)
    summaries = {}
    suites = ["physical"] + (["exact_roll"] if representation.endswith("polar") else [])
    for suite in suites:
        conditions = ([{"angle": a, "dx": dx, "dy": dy} for dx,dy in config["translations"] for a in config["rotation_degrees"]]
                      if suite == "physical" else [{"roll_bins": k} for k in config["exact_roll_bins"]])
        all_logits, discrepancies = [], []
        for index, condition in enumerate(conditions):
            if suite == "physical":
                transformed = np.stack([represent(physical_transform(im, **condition), representation) for im in images])
            else:
                transformed = np.roll(base, condition["roll_bins"], axis=1)
            logits = predict(model, transformed, device, config["batch_size"])
            if index == 0 and not np.array_equal(logits, baseline):
                if not np.allclose(logits, baseline, atol=1e-6, rtol=1e-6):
                    raise ValueError("Zero transformation disagrees with native predictions.")
            all_logits.append(logits)
            # This is raw input discrepancy, not rotation-aligned equivariance error.
            numerator = np.linalg.norm((transformed-base).reshape(len(base), -1), axis=1)
            denominator = np.maximum(np.linalg.norm(base.reshape(len(base), -1), axis=1), 1e-12)
            discrepancies.append(numerator/denominator)
            if index % 10 == 0:
                print(f"  {suite} {index+1}/{len(conditions)}", flush=True)
        logits = np.stack(all_logits)
        predicted = logits.argmax(-1)
        accuracy = (predicted == labels).mean(axis=1)
        consistency = (predicted == baseline.argmax(-1)).mean(axis=1)
        per_class = np.stack([(predicted[:, labels == c] == c).mean(axis=1) for c in range(len(manifest["classes"]))], axis=1)
        np.savez_compressed(destination / f"{suite}.npz", logits=logits, labels=labels, source_ids=ids,
                            native_angles=native_angles, input_relative_l2=np.stack(discrepancies))
        write_json(destination / f"{suite}_conditions.json", conditions)
        summaries[suite] = {"conditions": conditions, "accuracy": accuracy.tolist(),
                            "balanced_accuracy": per_class.mean(axis=1).tolist(),
                            "prediction_consistency": consistency.tolist(),
                            "minimum_balanced_accuracy": float(per_class.mean(axis=1).min()),
                            "always_correct_fraction": float((predicted == labels).all(axis=0).mean())}
    summaries["native_accuracy"] = float((baseline.argmax(-1) == labels).mean())
    summaries["native_balanced_accuracy"] = float(np.mean([(baseline.argmax(-1)[labels == c] == c).mean() for c in range(len(manifest["classes"]))]))
    write_json(destination / "metrics.json", summaries)
    return summaries


def run(root, study, job_index, data_root, device_name="cuda", resume=False, num_workers=0):
    root = Path(root); safe_name(study)
    study_root = root / "runs" / study
    protocol = read_json(study_root / "protocol.json")
    manifest = read_json(study_root / "manifest.json")
    jobs = read_json(study_root / "jobs.json")
    for filename in ("protocol.json", "manifest.json", "jobs.json", "source_manifest.json"):
        if read_json(study_root / filename) != read_json(root / "results" / study / "provenance" / filename):
            raise ValueError(f"Frozen run/result provenance differs: {filename}")
    if not 0 <= job_index < len(jobs):
        raise ValueError("Job index outside frozen job manifest.")
    if digest(canonical(manifest)) != protocol["manifest_sha256"]:
        raise ValueError("Data manifest was edited after preparation.")
    if digest(canonical(source_manifest())) != protocol["source_sha256"]:
        raise ValueError("Source changed after preparation. Restore the frozen source or create a new study.")
    actual = inspect_study_data(data_root, protocol["config"], protocol["synthetic_smoke"])
    if actual != manifest:
        raise ValueError("Dataset differs from the frozen manifest.")
    job = jobs[job_index]; config = protocol["config"]
    if jobs != study_jobs(config):
        raise ValueError("Job manifest differs from frozen config.")
    selection_sha = None
    if "phase" in job:
        from lpspecnet.training_check import resolve_config
        config, selection_sha = resolve_config(root, study, job, protocol)
    run_id = job["run_id"]
    manifest = job_manifest(manifest, job)
    run_dir = study_root / run_id
    result_dir = root / "results" / study / run_id
    existed = run_dir.exists()
    if existed and not resume:
        raise FileExistsError(f"Run exists; inspect status and explicitly use --resume: {run_dir}")
    run_dir.mkdir(exist_ok=True)
    with (run_dir/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = run_dir/"status.json"
        if status_path.exists() and read_json(status_path)["state"] == "complete":
            raise FileExistsError("Run already complete; completed results are immutable.")
        try:
            device = torch.device(device_name)
            if device.type not in {"cpu", "cuda"}:
                raise ValueError("Use cpu for smoke checks or cuda for the registered experiment.")
            if device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; refusing an accidental CPU cluster run.")
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            cv2.setNumThreads(1)
            random.seed(job["seed"]); np.random.seed(job["seed"]); torch.manual_seed(job["seed"])
            if device.type == "cuda": torch.cuda.manual_seed_all(job["seed"])
            model = build_job_model(job, len(manifest["classes"]))
            initial_digest = model_digest(model)
            metadata = {"schema": SCHEMA, "job": job, "protocol": protocol,
                        "protocol_sha256": digest(canonical(protocol)), "initial_state_sha256": initial_digest,
                        "parameters": sum(p.numel() for p in model.parameters()), "runtime": runtime(device),
                        "data_root_on_execution_host": str(Path(data_root).resolve())}
            if "phase" in job:
                metadata.update(effective_learning_rate=config["learning_rate"], selection_sha256=selection_sha)
            if "backbone" in job:
                from lpspecnet.squeezenet_ablation import parameter_digest
                import torchvision
                metadata["initial_parameters_sha256"] = parameter_digest(model)
                metadata["runtime"]["torchvision"] = torchvision.__version__
            if config.get("experiment") == "kth_blurpool_224_v1":
                from lpspecnet.kth_blurpool import validate_metadata
                validate_metadata(protocol, metadata)
            if config.get("experiment") in {"outex_lpspecnet_representations_224_v1", "kth_lpspecnet_representations_224_v1"}:
                from lpspecnet.representation_backbones import validate_metadata
                validate_metadata(protocol, metadata)
            if config.get("experiment") == "kth_flp_ablation_224_v1":
                from lpspecnet.kth_flp_ablation import validate_metadata
                validate_metadata(protocol, metadata)
            if config.get("experiment") == "kth_flp_components_224_v1":
                from lpspecnet.kth_flp_components import validate_metadata
                validate_metadata(protocol, metadata)
            if config.get("experiment") == "kth_squeezenet_flp_components_224_v1":
                from lpspecnet.kth_squeezenet_flp import validate_metadata
                validate_metadata(protocol, metadata)
            if (run_dir/"metadata.json").exists():
                previous = read_json(run_dir/"metadata.json")
                for key in ("protocol_sha256", "initial_state_sha256") + (("effective_learning_rate", "selection_sha256") if "phase" in job else ()):
                    if previous[key] != metadata[key]: raise ValueError(f"Resume mismatch: {key}")
                for key in ("python", "torch", "numpy", "opencv", "device", "cuda", "cudnn", "gpu") + (("torchvision",) if "backbone" in job else ()):
                    if previous["runtime"][key] != metadata["runtime"][key]: raise ValueError(f"Resume runtime mismatch: {key}")
            else:
                write_json(run_dir/"metadata.json", metadata)
                freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
                (run_dir/"environment.txt").write_text(freeze.stdout)
            with (run_dir/"attempts.jsonl").open("a") as f:
                f.write(json.dumps({"started_at": now(), "resume": resume, "runtime": runtime(device)}) + "\n")
            write_json(status_path, {"state": "training", "updated_at": now()})
            model.to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
            generator = torch.Generator().manual_seed(job["seed"])
            history = []
            checkpoint_path = run_dir/"last.pt"
            if resume and checkpoint_path.exists():
                state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                if state["protocol_sha256"] != metadata["protocol_sha256"]: raise ValueError("Checkpoint protocol mismatch.")
                if state["job"] != job: raise ValueError("Checkpoint belongs to a different seed/representation.")
                model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"]); history = state["history"]
                torch.set_rng_state(state["torch_rng"]); generator.set_state(state["loader_rng"])
                if device.type == "cuda": torch.cuda.set_rng_state_all(state["cuda_rng"])
            if len(history) < config["epochs"]:
                training = [r for r in manifest["records"] if r["split"] == "train"]
                images = load_images(data_root, training, config["image_size"])
                inputs = np.stack([represent(im, job["representation"]) for im in images])
                labels = torch.tensor([r["label"] for r in training])
                loader = DataLoader(TensorDataset(torch.from_numpy(inputs[:, None]), labels),
                                    batch_size=config["batch_size"], shuffle=True, generator=generator,
                                    drop_last=True, num_workers=num_workers, pin_memory=device.type == "cuda")
                del images
                if job.get("phase") == "pilot":
                    validation = [r for r in manifest["records"] if r["split"] == "test"]
                    val_images = load_images(data_root, validation, config["image_size"])
                    val_inputs = np.stack([represent(im, job["representation"]) for im in val_images])
                    val_labels = [r["label"] for r in validation]
                    del val_images
                for epoch in range(len(history)+1, config["epochs"]+1):
                    model.train(); started=time.perf_counter(); loss_sum=0.; correct=0; count=0
                    lr = optimizer.param_groups[0]["lr"]
                    for x,y in loader:
                        x=x.to(device); y=y.to(device)
                        optimizer.zero_grad(set_to_none=True)
                        logits=model(x); loss=torch.nn.functional.cross_entropy(logits,y)
                        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite training loss; run stopped.")
                        loss.backward()
                        if not torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all():
                            raise FloatingPointError("Nonfinite gradient; run stopped.")
                        optimizer.step(); count+=len(y); loss_sum+=loss.item()*len(y)
                        correct+=int((logits.argmax(1)==y).sum())
                    scheduler.step()
                    eval_metrics = training_metrics(model, inputs, labels, device, config["batch_size"])
                    if job.get("phase") == "pilot":
                        val_metrics = training_metrics(model, val_inputs, val_labels, device, config["batch_size"])
                        eval_metrics.update(val_loss=val_metrics["eval_train_loss"], val_accuracy=val_metrics["eval_train_accuracy"])
                    history.append({"epoch": epoch,"train_loss":loss_sum/count,"train_accuracy":correct/count,
                                    "learning_rate":lr,"seconds":time.perf_counter()-started, **eval_metrics})
                    save_checkpoint(checkpoint_path, {"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                        "scheduler":scheduler.state_dict(),"history":history,"protocol_sha256":metadata["protocol_sha256"],"job":job,
                        "torch_rng":torch.get_rng_state(),"loader_rng":generator.get_state(),
                        "cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else []})
                    write_history(run_dir/"history.csv",history)
                    print(f"{run_id} epoch {epoch}/{config['epochs']} loss={loss_sum/count:.5f} train_acc={correct/count:.4f}",flush=True)
            write_history(run_dir/"history.csv",history)
            write_json(status_path,{"state":"evaluating","updated_at":now()})
            if job.get("phase") == "pilot":
                from lpspecnet.training_check import evaluate_validation
                evaluate_validation(model, data_root, manifest, config, device, result_dir)
            else:
                evaluate(model,data_root,manifest,config,job["representation"],device,result_dir)
            metadata["checkpoint_sha256"]=digest(checkpoint_path.read_bytes())
            metadata["final_state_sha256"]=model_digest(model)
            metadata["completed_at"]=now()
            write_json(result_dir/"metadata.json",metadata)
            for filename in ("history.csv","environment.txt","attempts.jsonl"):
                shutil.copy2(run_dir/filename,result_dir/filename)
            artifact_hashes={p.name:digest(p.read_bytes()) for p in result_dir.iterdir() if p.is_file() and p.name!="complete.json"}
            write_json(result_dir/"complete.json",{"state":"complete","artifacts":artifact_hashes,"completed_at":now()})
            write_json(status_path,{"state":"complete","updated_at":now()})
            print(f"Complete: {result_dir}",flush=True)
        except BaseException as error:
            write_json(status_path,{"state":"failed","updated_at":now(),"error":str(error)})
            (run_dir/"failure.txt").write_text(traceback.format_exc())
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    for name in ("prepare","run","status"):
        p=commands.add_parser(name);p.add_argument("--root",type=Path,default=REPO)
        p.add_argument("--study",required=True,type=safe_name)
        if name=="prepare":
            p.add_argument("--config",type=Path,default=REPO/"configs/matched_outex.json")
            p.add_argument("--data-root",type=Path,required=True)
            p.add_argument("--smoke",action="store_true",help="Synthetic fixtures only; outputs permanently labeled as smoke.")
        elif name=="run":
            p.add_argument("--data-root",type=Path,required=True);p.add_argument("--job-index",type=int,required=True)
            p.add_argument("--device",default="cuda");p.add_argument("--resume",action="store_true")
            p.add_argument("--num-workers",type=int,default=0)
    args=parser.parse_args()
    if args.command=="prepare":prepare(args.root,args.study,args.data_root,args.config,args.smoke)
    elif args.command=="run":run(args.root,args.study,args.job_index,args.data_root,args.device,args.resume,args.num_workers)
    else:
        for job in read_json(args.root/"runs"/args.study/"jobs.json"):
            path=args.root/"runs"/args.study/job["run_id"]/"status.json"
            print(job["index"],job["run_id"],read_json(path)["state"] if path.exists() else "not_started")


if __name__=="__main__":main()
