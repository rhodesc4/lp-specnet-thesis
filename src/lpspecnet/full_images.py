"""Six RGB inputs and the four applicable component settings on frozen image splits."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from lpspecnet import matched as m, native_data as d
from lpspecnet.malware_matrix import COMPONENTS

SIZES = {'ucmerced': 224, '1200tex': 128, 'aid': 224}
STATE_NAMES = {(False, False): 'both_off', (True, False): 'circular_only',
               (False, True): 'blurpool_only', (True, True): 'both_on'}


def validate_config(config, smoke=False):
    ds = config['dataset']
    expected = m.read_json(m.REPO / f'configs/native_{ds}_{SIZES[ds]}.json')
    if smoke:
        if config['epochs'] not in (1, 2, 3):
            raise ValueError('Smoke supports one to three epochs.')
        expected.update(epochs=config['epochs'], image_size=32, batch_size=2, rotation_degrees=[0, 90])
    if config != expected:
        raise ValueError(f'Use the registered {ds} full-matrix recipe.')


def study_jobs(config):
    jobs = []
    for circ, blur in COMPONENTS:
        for seed in config['seeds']:
            for backbone in config['backbones']:
                for rep in config['representations']:
                    if circ and rep.endswith('cartesian'):
                        continue
                    jobs.append(dict(index=len(jobs), backbone=backbone, representation=rep,
                                     partition='fixed', seed=seed, circular=circ, blurpool=blur, channels=3,
                                     component_package='image_full_factorial',
                                     run_id=f'{backbone}__{rep}__rgb__seed-{seed:010d}__circ-{int(circ)}__bp-{int(blur)}'))
    return jobs


def frozen_rows(ds):
    registry = m.read_json(m.REPO/'configs/full_image_sources.json')[ds]
    path = m.REPO/'configs/partitions'/registry['split_file']
    if m.digest(path.read_bytes()) != registry['split_sha256']:
        raise ValueError(f'{ds} split file checksum differs.')
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    return registry, rows


def inspect_data(root, config, smoke=False):
    ds = config['dataset']
    root = Path(root)
    registry, rows = frozen_rows(ds)
    expected = {r['path'] for r in rows}
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*')
              if p.suffix.lower() in ('.png', '.tif', '.tiff', '.jpg', '.jpeg')
              and not p.name.startswith('._') and '__MACOSX' not in p.parts}
    if actual != expected or len(expected) != len(rows):
        raise ValueError(f'{ds} inventory differs: missing {sorted(expected-actual)[:3]}, extra {sorted(actual-expected)[:3]}')
    classes = sorted({r['label'] for r in rows})
    records = []
    part = {s: [] for s in ('train', 'val', 'test')}
    for r in rows:
        path = d.safe_image(root, r['path'])
        with Image.open(path) as img:
            if img.mode != 'RGB':
                raise ValueError(f'Expected RGB: {path}')
            # Include the shape in the pixel identity for the non-square UC Merced images.
            pixels = np.asarray(img)
            pixel_hash = m.digest(m.canonical(list(pixels.shape)) + pixels.tobytes())
        record = dict(id=r['path'], label=classes.index(r['label']), class_name=r['label'],
                      sha256=m.digest(path.read_bytes()), pixel_sha256=pixel_hash, acquisition_angle=0)
        if ds == '1200tex':
            record['leaf_id'] = r['leaf_id']
        records.append(record)
        part[r['split']].append(r['path'])
    part['primary_test'] = d.screen_test(records, part)
    manifest = dict(dataset=ds, color_mode='rgb', classes=classes, records=records,
                    partitions={'fixed': part}, label_hashes={},
                    verification=dict(split_sha256=registry['split_sha256'],
                                      split_counts={k:len(v) for k,v in part.items()},
                                      exact_duplicate_copies=len(records)-len({r['pixel_sha256'] for r in records})))
    validate_manifest(manifest)
    print(f"{ds}: {len(classes)} classes; {manifest['verification']}", flush=True)
    return manifest


def validate_manifest(manifest):
    ds = manifest['dataset']
    registry, rows = frozen_rows(ds)
    d.validate_partitions(manifest)
    if set(manifest['partitions']) != {'fixed'} or manifest['classes'] != sorted({r['label'] for r in rows}):
        raise ValueError('Unexpected partition or class mapping.')
    part = manifest['partitions']['fixed']
    records = {r['id']: r for r in manifest['records']}
    if m.digest(m.canonical({i:r['sha256'] for i,r in records.items()})) != registry['image_bytes_sha256']:
        raise ValueError('Source images differ from the verified release.')
    for split in ('train', 'val', 'test'):
        selected = [r for r in rows if r['split'] == split]
        if part[split] != [r['path'] for r in selected]:
            raise ValueError('Partition differs from the frozen assignments.')
        if {r['label'] for r in selected} != set(manifest['classes']):
            raise ValueError(f'Missing class in {split}.')
        for r in selected:
            record = records[r['path']]
            if manifest['classes'][record['label']] != r['label'] or record['class_name'] != r['label']:
                raise ValueError('Class differs from frozen label.')
    primary = sorted(r['path'] for r in rows if r['split']=='test' and r.get('primary_test', '1')=='1')
    if part['primary_test'] != primary or primary != d.screen_test(manifest['records'], part):
        raise ValueError('Primary scoring mask differs from the frozen duplicate screen.')
    if ds == '1200tex':
        leaves = defaultdict(list)
        for r in rows:
            leaf = Path(r['path']).stem.rsplit('_w', 1)[0]
            if r['leaf_id'] != leaf or records[r['path']]['leaf_id'] != leaf:
                raise ValueError('Unexpected leaf identity.')
            leaves[leaf].append(r['split'])
        if len(leaves) != 400 or any(len(v)!=3 or len(set(v))!=1 for v in leaves.values()):
            raise ValueError('Each source leaf must contribute three patches to one partition.')


def preflight(root, manifest, config):
    from lpspecnet.malware_matrix import preflight as check_models
    from torch import random
    image = d.load_image(root, manifest['records'][0], config)
    shapes = {}
    for rep in config['representations']:
        x = d.represent(image, rep)
        if x.shape != (3, config['image_size'], config['image_size']) or not np.isfinite(x).all():
            raise ValueError(f'Invalid representation: {rep}')
        shapes[rep] = list(x.shape)
    with random.fork_rng(devices=[]):
        checks = check_models(config, len(manifest['classes']))
    return dict(representation_shapes=shapes, model_checks=checks)


def analyze(results, analysis_id, protocol, manifest, runs):
    from lpspecnet.native_analysis import analyze as render
    from lpspecnet.matched_analysis import csv_file
    cfg = protocol['config']
    jobs = study_jobs(cfg)
    if len(runs) != len(jobs) or {r['job']['run_id'] for r in runs} != {j['run_id'] for j in jobs}:
        raise ValueError('Expected all 180 matched fits.')
    dest = Path(results)/'analysis'/m.safe_name(analysis_id)
    dest.mkdir(parents=True, exist_ok=False)
    cells = defaultdict(dict)
    for state, name in STATE_NAMES.items():
        selected = [r for r in runs if (r['job']['circular'],r['job']['blurpool'])==state]
        render(results, analysis_id, protocol, manifest, selected, output_dir=dest/name,
               component_label=name.replace('_',' '))
        for r in selected:
            j=r['job']
            scores=r['suites']['physical']['balanced']
            cells[j['backbone'],j['representation'],j['seed']][state]=np.array([scores[0],scores.min(),scores.mean()])
    rows=[]
    for (backbone,rep,seed), states in cells.items():
        off=states[False,False]
        effects={'blurpool_with_circular_off':states[False,True]-off}
        if (True,True) in states:
            both=states[True,True]
            effects.update(circular_with_blurpool_off=states[True,False]-off,
                           circular_with_blurpool_on=both-states[False,True],
                           blurpool_with_circular_on=both-states[True,False], both_minus_off=both-off,
                           interaction=both-states[True,False]-states[False,True]+off)
        for contrast, values in effects.items():
            rows.append(dict(backbone=backbone,representation=rep,seed=seed,contrast=contrast,
                             native_pp=100*values[0],worst_rotation_pp=100*values[1],mean_rotation_pp=100*values[2]))
    csv_file(dest/'paired_component_differences.csv',rows)
    import matplotlib.pyplot as plt
    from lpspecnet.representation_comparison import SHORT
    reps = cfg['representations']
    fig, axes = plt.subplots(len(cfg['backbones']), 2, figsize=(12, 10), sharey=True)
    for panels, backbone in zip(axes, cfg['backbones']):
        for metric_index, ax in enumerate(panels):
            for k, (state, name) in enumerate(STATE_NAMES.items()):
                present = [i for i, rep in enumerate(reps) if state in cells[backbone,rep,cfg['seeds'][0]]]
                scores = np.array([[100*cells[backbone,reps[i],seed][state][metric_index]
                                    for seed in cfg['seeds']] for i in present])
                ax.bar(np.array(present)+(k-1.5)*.2, scores.mean(axis=1), .19, yerr=scores.std(axis=1,ddof=1),
                       capsize=2, color=('#a0a0a0','#694d91','#287d85','#29496a')[k], label=name.replace('_',' '))
            ax.set(xticks=range(len(reps)), xticklabels=[SHORT[r] for r in reps], ylim=(0,105),
                   ylabel='Balanced accuracy (%)', title=backbone+' · '+('native','worst rotation')[metric_index])
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='upper center', ncol=4)
    fig.tight_layout(rect=(0,0,1,.95))
    for ext in ('pdf','png'):
        fig.savefig(dest/f'component_comparison.{ext}', dpi=160)
    plt.close(fig)
    (dest/'SUMMARY.md').write_text(f"# {protocol['study']}\n\n180 fits on one frozen split. "
        "Each component folder contains its representation and backbone comparisons, rotation plots, "
        "three-seed convergence curves and flags. Paired component effects are in paired_component_differences.csv.\n")
    m.write_json(dest/'analysis_manifest.json',dict(inputs={r['job']['run_id']:r['completion_sha256'] for r in runs},
                 protocol_sha256=m.digest(m.canonical(protocol)),source_manifest=m.source_manifest()))
    return dest
