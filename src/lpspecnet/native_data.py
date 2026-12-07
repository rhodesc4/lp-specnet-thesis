"""Verified source images, frozen partitions and native-color representation tensors."""
from collections import Counter
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image
from lpspecnet import matched as m
from lpspecnet.data.uiuc import load_gray_square, load_rgb_square
from lpspecnet.features.logpolar import _normalize
from lpspecnet.polar_control import linear_radius
from lpspecnet.representation_comparison import REPRESENTATIONS


def validate_config(config, smoke=False):
    if config.get("experiment") == "remaining_components_v1":
        from lpspecnet.component_backfill import config as recipe
        if smoke or config != recipe(config["dataset"], config.get("backfill_scope", "full")):
            raise ValueError("Use the frozen component backfill recipe.")
        return
    if config.get("dataset") in ("ucmerced", "1200tex", "aid"):
        from lpspecnet import full_images
        return full_images.validate_config(config, smoke)
    if config.get("dataset") == "malwarebazaar":
        from lpspecnet import malware_matrix
        return malware_matrix.validate_config(config, smoke)
    if config.get("dataset") in ("eurosat", "cifar10"):
        from lpspecnet.eurosat import validate_config
        return validate_config(config, smoke)
    if config.get("experiment") in ("uiuc_polar_components_gray_224_v1", "kth_polar_components_rgb_224_v1", "dtd_polar_components_rgb_224_v1"):
        from lpspecnet.uiuc_components import validate_config as validate_components
        return validate_components(config, smoke)
    if config.get('dataset') not in ('outex', 'kth', 'uiuc', 'dtd'):
        raise ValueError('Unknown native-color dataset.')
    expected = m.read_json(m.REPO / f"configs/native_{config['dataset']}_224.json")
    if smoke:
        for key in ('epochs', 'image_size', 'batch_size', 'rotation_degrees'):
            expected[key] = config[key]
        if not (type(config['epochs']) is int and 1 <= config['epochs'] <= 3
                and type(config['image_size']) is int and config['image_size'] >= 32
                and config['image_size'] % 2 == 0 and type(config['batch_size']) is int
                and config['batch_size'] >= 2 and config['rotation_degrees'] == [0, 90]):
            raise ValueError('Smoke requires 1–3 epochs, even size >=32, batch >=2 and angles [0,90].')
    if config != expected:
        raise ValueError('Settings differ from the fixed native representation matrix.')


def study_jobs(config):
    if config.get("experiment") == "remaining_components_v1":
        from lpspecnet.component_backfill import study_jobs as backfill_jobs
        return backfill_jobs(config)
    if config.get("dataset") in ("ucmerced", "1200tex", "aid"):
        from lpspecnet import full_images
        return full_images.study_jobs(config)
    if config.get("dataset") == "malwarebazaar":
        from lpspecnet import malware_matrix
        return malware_matrix.study_jobs(config)
    if config["dataset"] in ("eurosat", "cifar10"):
        from lpspecnet.eurosat import study_jobs
        return study_jobs(config)
    groups = list('abcd') if config['dataset'] == 'kth' else (
        [str(i) for i in range(10)] if config['dataset'] == 'uiuc' else
        [str(i) for i in range(1, 11)] if config['dataset'] == 'dtd' else ['official'])
    jobs = []
    for group in groups:
        for seed in config['seeds']:
            for backbone in config['backbones']:
                for rep in config['representations']:
                    jobs.append(dict(index=len(jobs), backbone=backbone, representation=rep,
                                     partition=group, seed=seed, circular=False, blurpool=False,
                                     channels=3 if config['color_mode'] == 'rgb' else 1,
                                     run_id=f"{backbone}__{rep}__{config['color_mode']}__split-{group}__seed-{seed:010d}"))
    if config.get("experiment") in ("uiuc_polar_components_gray_224_v1", "kth_polar_components_rgb_224_v1", "dtd_polar_components_rgb_224_v1"):
        for job in jobs:
            job.update(circular=True, blurpool=True, component_package="uiuc_both_on" if config["dataset"] == "uiuc" else f"{config['dataset']}_rgb_both_on")
            job["run_id"] += "__circ-1__bp-1"
    return jobs


def safe_image(root, identity):
    path = root / identity
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f'Image missing or escapes dataset root: {identity}')
    return path


def screen_test(records, partition):
    identities = {r['id']: r['pixel_sha256'] for r in records}
    seen = {identities[p] for split in ('train', 'val') for p in partition[split]}
    kept = []
    for path in sorted(partition['test']):
        if identities[path] not in seen:
            kept.append(path)
            seen.add(identities[path])
    return kept


def validate_partitions(manifest):
    records = {r['id']: r for r in manifest['records']}
    if len(records) != len(manifest['records']):
        raise ValueError('Duplicate image paths.')
    classes = set(range(len(manifest['classes'])))
    for partition in manifest['partitions'].values():
        sets = {s: set(partition[s]) for s in ('train', 'val', 'test')}
        if any(len(sets[s]) != len(partition[s]) for s in sets):
            raise ValueError('Duplicate paths inside a partition.')
        if sets['train'] & sets['test'] or sets['train'] & sets['val'] or sets['val'] & sets['test']:
            raise ValueError('Overlapping partition filenames.')
        if set.union(*sets.values()) != set(records):
            raise ValueError('Partition does not cover the complete source collection.')
        if not partition['primary_test'] or not set(partition['primary_test']) <= sets['test']:
            raise ValueError('Invalid primary scoring subset.')
        for split in ('train', 'test', 'primary_test'):
            if {records[p]['label'] for p in partition[split]} != classes:
                raise ValueError('Class missing from a partition/scoring subset.')


def inspect_data(root, config, smoke=False):
    if config.get("dataset") in ("ucmerced", "1200tex", "aid"):
        from lpspecnet import full_images
        return full_images.inspect_data(root, config, smoke)
    if config.get("dataset") == "malwarebazaar":
        from lpspecnet import malware_matrix
        return malware_matrix.inspect_data(root, config, smoke)
    if config["dataset"] == "cifar10":
        from lpspecnet.cifar10 import inspect_data
        return inspect_data(root, config, smoke)
    if config["dataset"] == "eurosat":
        from lpspecnet.eurosat import inspect_data
        return inspect_data(root, config, smoke)
    root = Path(root).resolve()
    ds = config['dataset']
    registry = m.read_json(m.REPO/'configs/native_dataset_sources.json')[ds]
    legacy = None
    if ds in ('outex', 'kth'):
        if ds == 'outex':
            legacy = m.inspect_data(root, smoke)
        else:
            from lpspecnet.kth_polar import inspect_data as inspect_kth
            legacy = inspect_kth(root, smoke)
        names, records = legacy['classes'], legacy['records']
    else:
        image_root = root/'images' if ds == 'dtd' else root
        folders = sorted(p for p in image_root.iterdir() if p.is_dir()
                         and (ds == 'dtd' or (len(p.name) == 3 and p.name.startswith('T') and p.name[1:].isdigit())))
        names = [p.name for p in folders]
        records = [dict(id=p.relative_to(root).as_posix(), label=c, class_name=names[c], acquisition_angle=0)
                   for c, folder in enumerate(folders) for p in sorted(folder.iterdir())
                   if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')]
    if not records:
        raise ValueError('No images; use UIUC_original or the extracted DTD root containing images/ and labels/.')
    records = [dict(r) for r in records]
    for record in records:
        path = safe_image(root, record['id'])
        record['sha256'] = m.digest(path.read_bytes())
        with Image.open(path) as image:
            image.load()
            if image.getexif().get(274, 1) != 1 or getattr(image, 'n_frames', 1) != 1:
                raise ValueError('Unexpected image orientation or multiple frames.')
            if ds == 'uiuc' and not smoke and (image.mode != 'L' or image.size != (640, 480)):
                raise ValueError('Use the original 640x480 grayscale UIUC images, not UIUCTex_merged.')
            rgb = np.asarray(image.convert('RGB'))
            if config['color_mode'] == 'grayscale' and np.any(rgb.max(2) != rgb.min(2)):
                raise ValueError('Grayscale dataset contains actual color.')
            record['pixel_sha256'] = m.digest(str(rgb.shape).encode()+rgb.tobytes())
    identity = m.digest(m.canonical({r['id']: r['sha256'] for r in records}))
    if not smoke and (len(records) != registry['image_count'] or identity != registry['image_bytes_sha256']):
        raise ValueError('Dataset does not match the fully audited original source images.')
    partitions, label_hashes = {}, {}
    if ds == 'outex':
        partitions['official'] = {s: [r['id'] for r in records if r['split'] == s] for s in ('train', 'test')}
        partitions['official']['val'] = []
    elif ds == 'kth':
        for fold in 'abcd':
            partitions[fold] = dict(train=[r['id'] for r in records if r['specimen'] != fold], val=[],
                                    test=[r['id'] for r in records if r['specimen'] == fold])
    elif ds == 'uiuc':
        for split in range(10):
            rng, val_rng = random.Random(split), random.Random(1000+split)
            part = dict(train=[], val=[], test=[])
            for label in range(len(names)):
                paths = sorted(r['id'] for r in records if r['label'] == label)
                if not smoke and len(paths) != 40:
                    raise ValueError('UIUC needs 40 originals per class.')
                rng.shuffle(paths)
                pool_size, val_size = (20, 5) if not smoke else (len(paths)//2, 1)
                pool = paths[:pool_size]; val_rng.shuffle(pool)
                part['val'] += pool[:val_size]; part['train'] += pool[val_size:]; part['test'] += paths[pool_size:]
            partitions[str(split)] = {s: sorted(paths) for s, paths in part.items()}
    else:
        for split in range(1, 11):
            part = {}
            for name in ('train', 'val', 'test'):
                filename = f'{name}{split}.txt'
                data = (root/'labels'/filename).read_bytes()
                label_hashes[filename] = m.digest(data)
                if not smoke and label_hashes[filename] != registry['labels_sha256'][filename]:
                    raise ValueError(f'Official DTD partition file differs: {filename}')
                part[name] = ['images/'+p for p in data.decode().splitlines()]
            part['primary_test'] = screen_test(records, part)
            if not smoke and len(part['primary_test']) != registry['screened_test_counts'][split-1]:
                raise ValueError('DTD scoring mask differs from audited exclusions.')
            partitions[str(split)] = part
    for part in partitions.values():
        part.setdefault('primary_test', list(part['test']))
    manifest = dict(classes=names, records=records, partitions=partitions, label_hashes=label_hashes,
                    source_images_sha256=identity, legacy_manifest=legacy, color_mode=config['color_mode'])
    validate_partitions(manifest)
    return manifest


def verify_data(root, manifest):
    if manifest.get('dataset') == 'malwarebazaar':
        from lpspecnet.malware_matrix import validate_manifest
        validate_manifest(manifest, smoke=manifest.get('synthetic_smoke', False))
        if m.digest((Path(root)/'malwarebazaar_full/labels.csv').read_bytes()) != manifest['labels_file_sha256']:
            raise ValueError('Malware family labels changed.')
    if manifest.get('dataset') == 'cifar10':
        from lpspecnet.cifar10 import verify_data
        return verify_data(root, manifest)
    root = Path(root).resolve()
    for record in manifest['records']:
        if m.digest(safe_image(root, record['id']).read_bytes()) != record['sha256']:
            raise ValueError(f"Image bytes differ: {record['id']}")
    for filename, sha in manifest['label_hashes'].items():
        if m.digest((root/'labels'/filename).read_bytes()) != sha:
            raise ValueError(f'Partition file changed: {filename}')


def partition_records(manifest, job, split):
    indexed = {r['id']: r for r in manifest['records']}
    return [indexed[p] for p in manifest['partitions'][job['partition']][split]]


def represent(image, representation):
    if image.ndim == 2:
        return m.represent(image, representation)[None]  # Exact legacy grayscale arithmetic.
    if image.ndim != 3 or image.shape[2] != 3 or representation not in REPRESENTATIONS:
        raise ValueError('Expected HWC RGB and a registered representation.')
    n = image.shape[0]
    fourier = representation.startswith('fourier_')
    if fourier:
        scaled = image.astype(np.float32)/255. if image.max() > 1. else image
        values = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(scaled, axes=(0, 1)), axes=(0, 1))))
    else:
        values = image
    if not representation.endswith('cartesian'):
        log = representation.endswith('logpolar')
        center = (n//2, n//2) if fourier else ((n-1)/2, (n-1)/2)
        radius = n//2 if log else linear_radius(n)
        flags = (cv2.WARP_POLAR_LOG if log else cv2.WARP_POLAR_LINEAR)+cv2.INTER_LINEAR
        values = np.stack([cv2.warpPolar(values[:, :, c], (n, n), center, radius, flags) for c in range(3)], axis=2)
    result = np.ascontiguousarray(_normalize(values).transpose(2, 0, 1))
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite RGB representation.')
    return result


def load_image(root, record, config):
    if config.get("dataset") == "malwarebazaar":
        from lpspecnet import malware_matrix
        return malware_matrix.load_image(root, record, config)
    if config["dataset"] == "cifar10":
        from lpspecnet.cifar10 import load_image
        return load_image(root, record)
    if config["dataset"] == "eurosat":
        with Image.open(Path(root)/record["id"]) as image:
            if image.mode != "RGB" or image.size != (64, 64):
                raise ValueError("EuroSAT requires native RGB 64x64 images.")
            return np.asarray(image, dtype=np.float32)
    loader = load_rgb_square if config['color_mode'] == 'rgb' else load_gray_square
    return loader(Path(root)/record['id'], config['image_size'])


def inputs(root, records, config, representation):
    return np.stack([represent(load_image(root, r, config), representation) for r in records])
