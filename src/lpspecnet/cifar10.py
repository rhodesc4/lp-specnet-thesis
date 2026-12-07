"""Verified original CIFAR-10 binary records and one frozen stratified split."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from lpspecnet import matched as m, native_data as d

STUDY = 'cifar10_representations_rgb_32_v1'
SPLIT = 'official'
BATCHES = tuple(f'data_batch_{i}.bin' for i in range(1, 6)) + ('test_batch.bin',)
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
SPLIT_SALT = 'lpspecnet-cifar10-validation-v1:'


def registry():
    return m.read_json(m.REPO/'configs/native_dataset_sources.json')['cifar10']


@lru_cache(maxsize=6)
def batch(path):
    size = Path(path).stat().st_size
    if size == 0 or size % 3073:
        raise ValueError('CIFAR binary batch must contain complete 3073-byte records.')
    return np.memmap(path, dtype=np.uint8, mode='r', shape=(size//3073, 3073))


def load_image(root, record):
    filename, index = record['id'].split('/')
    if filename not in BATCHES or not index.isdecimal():
        raise ValueError('Invalid CIFAR binary image identity.')
    row = batch(str(d.safe_image(Path(root).resolve(), filename)))[int(index)]
    if int(row[0]) != record['label']:
        raise ValueError('CIFAR record label changed.')
    return row[1:].reshape(3, 32, 32).transpose(1, 2, 0).astype(np.float32)


def partitions(records, smoke=False):
    part = dict(train=[], val=[], test=[])
    for label in range(10):
        candidates = [r['id'] for r in records if r['label'] == label and not r['id'].startswith('test_batch.bin/')]
        # Hash-ranked identities give the same split on every platform, independent of model seed.
        candidates.sort(key=lambda identity: m.digest((SPLIT_SALT+identity).encode()))
        count = 1 if smoke else 500
        if len(candidates) <= count: raise ValueError('Insufficient CIFAR training images per class.')
        part['val'].extend(candidates[:count]); part['train'].extend(candidates[count:])
    part['test'] = [r['id'] for r in records if r['id'].startswith('test_batch.bin/')]
    for key in part: part[key].sort()
    part['primary_test'] = list(part['test'])
    return {SPLIT: part}


def validate_manifest(manifest, smoke=False):
    d.validate_partitions(manifest)
    if (manifest.get('dataset') != 'cifar10' or manifest['color_mode'] != 'rgb'
            or manifest['classes'] != CLASSES or manifest['partitions'] != partitions(manifest['records'], smoke)):
        raise ValueError('CIFAR source labels or frozen partition differs.')
    if smoke: return
    expected = registry()
    if (manifest['source_files_sha256'] != expected['files_sha256']
            or m.digest(m.canonical(manifest['records'])) != expected['records_sha256']
            or manifest['source_images_sha256'] != expected['records_sha256']
            or m.digest(m.canonical(manifest['partitions'])) != expected['partitions_sha256']):
        raise ValueError('CIFAR source or split differs from verified originals.')


def verify_data(root, manifest):
    root = Path(root).resolve()
    batch.cache_clear()
    for name, sha in manifest['source_files_sha256'].items():
        if name not in (*BATCHES, 'batches.meta.txt', 'readme.html'):
            raise ValueError('Unexpected CIFAR source file.')
        if m.digest(d.safe_image(root, name).read_bytes()) != sha:
            raise ValueError(f'CIFAR source bytes differ: {name}')


def inspect_data(root, config, smoke=False):
    root = Path(root).resolve(); expected = registry()
    names = set(BATCHES) | {'batches.meta.txt', 'readme.html'}
    if {p.name for p in root.iterdir() if not p.name.startswith('.')} != names:
        raise ValueError('Use cifar-10-batches-bin containing six original .bin batches and both metadata files.')
    hashes = {name:m.digest(d.safe_image(root, name).read_bytes()) for name in sorted(names)}
    if not smoke and hashes != expected['files_sha256']:
        raise ValueError('CIFAR source bytes differ from verified originals.')
    if (root/'batches.meta.txt').read_text().strip().splitlines() != CLASSES:
        raise ValueError('CIFAR class metadata differs.')
    batch.cache_clear(); records = []
    for name in BATCHES:
        values = batch(str(d.safe_image(root, name)))
        if not smoke and len(values) != 10000: raise ValueError('Expected 10000 records per official batch.')
        for index, row in enumerate(values):
            label = int(row[0])
            if not 0 <= label < 10: raise ValueError('Invalid CIFAR class index.')
            records.append(dict(id=f'{name}/{index:05d}', label=label, class_name=CLASSES[label],
                                acquisition_angle=0, sha256=m.digest(row.tobytes()),
                                pixel_sha256=m.digest(row[1:].tobytes())))
    duplicate_count = len(records)-len({r['pixel_sha256'] for r in records})
    if duplicate_count: raise ValueError('Unexpected exact duplicate CIFAR images; review before preparing.')
    parts = partitions(records, smoke); lookup = {r['id']:r for r in records}
    counts = {s:dict(Counter(lookup[i]['class_name'] for i in parts[SPLIT][s])) for s in ('train','val','test')}
    if not smoke and any(set(counts[s]) != set(CLASSES) or set(counts[s].values()) != {count}
                         for s, count in [('train',4500),('val',500),('test',1000)]):
        raise ValueError('CIFAR class/split counts differ.')
    verification = dict(source_archive=expected['archive_url'], archive_md5=expected['archive_md5'],
        archive_sha256=expected['archive_sha256'], image_count=len(records), dimensions=[32,32], mode='RGB',
        source_files_sha256=hashes, split_rule='hash-ranked training IDs per class, first 500 validation; official test unchanged',
        split_salt=SPLIT_SALT, partitions_sha256=m.digest(m.canonical(parts)),
        split_counts={s:len(parts[SPLIT][s]) for s in ('train','val','test')}, split_class_counts=counts,
        exact_duplicate_images=duplicate_count, near_duplicate_screening=False, synthetic_smoke=smoke)
    manifest = dict(dataset='cifar10', classes=CLASSES, records=records, partitions=parts,
                    source_files_sha256=hashes, source_images_sha256=m.digest(m.canonical(records)),
                    label_hashes={}, legacy_manifest=None, color_mode='rgb', verification=verification)
    validate_manifest(manifest, smoke)
    print(f"Verified CIFAR-10: {len(records)} native RGB 32x32 images; train/val/test={verification['split_counts']}")
    return manifest
