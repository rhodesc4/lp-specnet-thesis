"""EuroSAT source checks and shared EuroSAT/CIFAR single-split 72-fit orchestration."""
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from lpspecnet import matched as m, native_data as d
from lpspecnet.representation_comparison import REPRESENTATIONS
from lpspecnet.uiuc_components import BACKBONES, REPS

STUDY = 'eurosat_representations_rgb_64_v1'
SPLIT = 'published'


def validate_config(config, smoke=False):
    dataset = config['dataset']; size = 32 if dataset == 'cifar10' else 64
    expected = m.read_json(m.REPO/f'configs/native_{dataset}_{size}.json')
    if smoke:
        if (type(config['epochs']) is not int or not 1 <= config['epochs'] <= 3
                or config['batch_size'] != 2 or config['rotation_degrees'] != [0, 90]):
            raise ValueError('Native single-split smoke requires 1–3 epochs, batch 2 and angles [0,90].')
        expected.update(epochs=config['epochs'], batch_size=2, rotation_degrees=[0, 90])
    if config != expected:
        raise ValueError(f'Use the fixed {dataset} RGB {size}x{size} 72-fit recipe.')


def study_jobs(config):
    split = 'official' if config['dataset'] == 'cifar10' else SPLIT
    jobs = []
    # Baselines 0–53, package fits 54–71; all can run independently.
    for on in (False, True):
        for seed in config['seeds']:
            for backbone in config['backbones']:
                for rep in REPS if on else config['representations']:
                    job = dict(index=len(jobs), backbone=backbone, representation=rep,
                               partition=split, seed=seed, circular=on, blurpool=on, channels=3,
                               run_id=f'{backbone}__{rep}__rgb__split-{split}__seed-{seed:010d}__circ-{int(on)}__bp-{int(on)}')
                    if on: job['component_package'] = config['dataset']+'_rgb_both_on'
                    jobs.append(job)
    return jobs


def published_partitions(registry):
    contents = m.read_json(m.REPO/'configs/eurosat_published_splits.json')
    part = {}
    if set(contents) != {'train', 'val', 'test'}:
        raise ValueError('Incomplete published split files.')
    for split, text in contents.items():
        if m.digest(text.encode()) != registry['split_sha256'][split]:
            raise ValueError(f'Published EuroSAT split checksum differs: {split}')
        names = text.splitlines()
        if any(Path(name).name != name or not name.endswith('.jpg') or '_' not in name for name in names):
            raise ValueError('Unsafe published image identity.')
        part[split] = [name.rsplit('_', 1)[0]+'/'+name for name in names]
    part['primary_test'] = list(part['test'])
    return {SPLIT: part}


def validate_manifest(manifest, smoke=False):
    d.validate_partitions(manifest)
    if set(manifest['partitions']) != {SPLIT} or manifest['color_mode'] != 'rgb':
        raise ValueError('EuroSAT needs one fixed RGB partition.')
    if smoke: return
    registry = m.read_json(m.REPO/'configs/native_dataset_sources.json')['eurosat']
    identity = m.digest(m.canonical({r['id']: r['sha256'] for r in manifest['records']}))
    if (identity != registry['image_bytes_sha256'] or identity != manifest['source_images_sha256']
            or len(manifest['records']) != registry['image_count']
            or manifest['classes'] != sorted(registry['class_counts'])
            or manifest['partitions'] != published_partitions(registry)):
        raise ValueError('EuroSAT source or published split differs from verified originals.')
    for record in manifest['records']:
        if record['class_name'] != record['id'].split('/')[0] or manifest['classes'][record['label']] != record['class_name']:
            raise ValueError('EuroSAT label does not match original class folder.')
    if len({r['pixel_sha256'] for r in manifest['records']}) != registry['image_count']:
        raise ValueError('Unexpected exact duplicate EuroSAT images.')


def inspect_data(root, config, smoke=False):
    root = Path(root).resolve()
    registry = m.read_json(m.REPO/'configs/native_dataset_sources.json')['eurosat']
    names = sorted(registry['class_counts'])
    folders = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith('.'))
    if folders != names:
        raise ValueError('Use the extracted EuroSAT_RGB directory containing the ten class folders (AnnualCrop, Forest, ...).')
    records = []
    for label, name in enumerate(names):
        files = sorted((root/name).iterdir())
        if any(not p.is_file() or p.suffix != '.jpg' for p in files):
            raise ValueError(f'Unexpected EuroSAT image files in {name}.')
        for path in files:
            identity = path.relative_to(root).as_posix()
            path = d.safe_image(root, identity)
            with Image.open(path) as image:
                image.load()
                if (image.mode != 'RGB' or image.size != (64, 64) or image.getexif().get(274, 1) != 1
                        or getattr(image, 'n_frames', 1) != 1):
                    raise ValueError('Expected single-frame native RGB 64x64 JPEG, without orientation changes.')
                pixels = np.asarray(image)
                pixel_hash = m.digest(str(pixels.shape).encode()+pixels.tobytes())
            records.append(dict(id=identity, label=label, class_name=name, acquisition_angle=0,
                                sha256=m.digest(path.read_bytes()), pixel_sha256=pixel_hash))
    if not records: raise ValueError('No EuroSAT images found.')
    if smoke:
        part = dict(train=[], val=[], test=[])
        for name in names:
            paths = [r['id'] for r in records if r['class_name'] == name]
            if len(paths) != 3: raise ValueError('Synthetic EuroSAT fixture needs three images per class.')
            for split, path in zip(part, paths): part[split].append(path)
        part['primary_test'] = list(part['test'])
        partitions = {SPLIT: part}
    else:
        partitions = published_partitions(registry)
    source_hash = m.digest(m.canonical({r['id']: r['sha256'] for r in records}))
    part = partitions[SPLIT]; lookup = {r['id']: r for r in records}
    verification = dict(source_archive=registry['archive_url'], archive_md5=registry['archive_md5'],
                        image_bytes_sha256=source_hash, image_count=len(records), dimensions=[64, 64], mode='RGB',
                        class_counts=dict(Counter(r['class_name'] for r in records)),
                        split_source=registry['split_url'], split_sha256=registry['split_sha256'],
                        split_counts={k:len(part[k]) for k in ('train','val','test')},
                        exact_duplicate_images=len(records)-len({r['pixel_sha256'] for r in records}),
                        geographic_holdout=False, near_duplicate_screening=False, synthetic_smoke=smoke)
    manifest = dict(classes=names, records=records, partitions=partitions, label_hashes={},
                    source_images_sha256=source_hash, legacy_manifest=None, color_mode='rgb', verification=verification)
    validate_manifest(manifest, smoke)
    verification['split_class_counts'] = {s:dict(Counter(lookup[p]['class_name'] for p in part[s])) for s in ('train','val','test')}
    if not smoke and (verification['class_counts'] != registry['class_counts']
                      or verification['split_class_counts'] != registry['split_class_counts']):
        raise ValueError('EuroSAT class/split counts differ from the audited source.')
    print(f"Verified EuroSAT: {len(records)} native RGB 64x64 images; "
          f"train/val/test={verification['split_counts']}; exact duplicates={verification['exact_duplicate_images']}")
    return manifest


def preflight(data_root, manifest, config):
    """Exercise actual geometry and models without fitting any research images."""
    from lpspecnet.native_representations import build_model, parameter_digest
    image = d.load_image(data_root, manifest['records'][0], config)
    size = config['image_size']
    shapes = {}
    for rep in REPRESENTATIONS:
        tensor = d.represent(image, rep)
        if tensor.shape != (3, size, size) or not np.isfinite(tensor).all():
            raise ValueError('Native representation shape/value mismatch.')
        shapes[rep] = list(tensor.shape)
    initial = {}; geometry = {}
    threads = torch.get_num_threads(); torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            for seed in config['seeds']:
                for backbone in BACKBONES:
                    pair = []
                    for on in (False, True):
                        job = next(j for j in study_jobs(config) if j['backbone'] == backbone and j['seed'] == seed and j['circular'] == on)
                        torch.manual_seed(seed); model = build_model(job, len(manifest['classes']))
                        pair.append(dict(parameters=sum(p.numel() for p in model.parameters()), initial_parameters_sha256=parameter_digest(model)))
                        trace = {}; hooks = []
                        for name, module in model.named_modules():
                            if isinstance(module, (torch.nn.Conv2d, torch.nn.MaxPool2d)) or module.__class__.__name__ == 'BlurPool2d':
                                hooks.append(module.register_forward_hook(
                                    lambda mod, args, out, name=name: trace.update({name: list(out.shape[-2:])})))
                        try:
                            output = model(torch.randn(2, 3, size, size))
                        finally:
                            for hook in hooks: hook.remove()
                        geometry[f'{backbone}/components-{int(on)}'] = trace
                        if output.shape != (2, len(manifest['classes'])) or not torch.isfinite(output).all():
                            raise ValueError('Native model output mismatch.')
                        output.square().mean().backward()
                        if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                            raise ValueError('Nonfinite native model gradients.')
                    if pair[0] != pair[1]: raise ValueError('ON/OFF learned initialization or capacity differs.')
                    initial[f'{backbone}/seed-{seed}'] = pair[0]
    finally:
        torch.set_num_threads(threads)
    return dict(representation_shapes=shapes, feature_map_shapes=geometry, paired_initializations=initial, model_forward_backward='passed; synthetic random inputs only')


def analyze(results, analysis_id, protocol, manifest, runs):
    from lpspecnet.native_analysis import analyze as baseline_analysis
    from lpspecnet.uiuc_components import render_comparison
    destination = Path(results)/'analysis'/m.safe_name(analysis_id)
    if destination.exists(): raise FileExistsError('Analysis exists; choose a new ID.')
    if {r['job']['run_id'] for r in runs} != {j['run_id'] for j in study_jobs(protocol['config'])} or len(runs) != 72:
        raise ValueError('Single-split analysis requires all 72 unique completed fits.')
    baseline = [r for r in runs if not r['job']['circular']]
    components = [r for r in runs if r['job']['representation'] in REPS]
    baseline_analysis(results, analysis_id, protocol, manifest, baseline, output_dir=destination/'baseline')
    render_comparison(destination/'components', protocol, components, [str(s) for s in protocol['config']['seeds']])
    (destination/'SUMMARY.md').write_text(
        f'# {protocol["study"]}\n\n'
        '72 unique fits: 54 baseline OFF and 18 SP/FLP both-ON. '
        'baseline/ holds the six-input comparison; components/ compares 18 ON with 18 of those OFF fits. '
        'Do not count the reused baseline rows twice. Both directories include convergence diagnostics.\n\n'
        f"RGB {protocol['config']['image_size']}x{protocol['config']['image_size']}; no initial resize/crop, "
        'no augmentation, fixed final epoch. Three paired seeds share one image split; dispersion is descriptive. '
        + protocol['limitations'] + '. '
        'OFF/ON changes the joint package; it does not isolate BlurPool from circular padding.\n')
    m.write_json(destination/'analysis_manifest.json', dict(created_at=m.now(), protocol_sha256=m.digest(m.canonical(protocol)),
        inputs={r['job']['run_id']:r['completion_sha256'] for r in runs}, unique_fits=72,
        sections={'baseline':54, 'components':36}, source_manifest=m.source_manifest()))
    return destination
