"""Complete the six existing natural-image matrices using their frozen controls."""
import argparse
from pathlib import Path

from lpspecnet import matched as m, native_data as d

EXPERIMENT = 'remaining_components_v1'
PARENTS = {
    'outex': ('outex_resnet18_gray_224_v1', 'outex_lpspecnet_representations_224_v1', 'outex_representations_224_v1'),
    'kth': ('kth_representations_rgb_224_v1', 'kth_polar_components_rgb_224_v1'),
    'uiuc': ('uiuc_representations_gray_224_v1', 'uiuc_polar_components_gray_224_v1'),
    'dtd': ('dtd_representations_rgb_224_v1', 'dtd_polar_components_rgb_224_v1'),
    'eurosat': ('eurosat_representations_rgb_64_v1',),
    'cifar10': ('cifar10_representations_rgb_32_v1',),
}
COUNTS = dict(outex=126, kth=144, uiuc=360, dtd=360, eurosat=108, cifar10=108)


BOTH_ON = dict(outex=36, kth=24, uiuc=60, dtd=60, eurosat=18, cifar10=18)


def config(dataset, scope='full'):
    if scope not in ('full', 'both-on', 'singles'):
        raise ValueError(f'Unknown backfill scope: {scope}')
    size = {'eurosat': 64, 'cifar10': 32}.get(dataset, 224)
    original = m.read_json(m.REPO / f'configs/native_{dataset}_{size}.json')
    if scope != 'full':
        original['backfill_scope'] = scope
    return dict(original, experiment=EXPERIMENT, backbones=['lpspecnet', 'squeezenet1_1', 'resnet18'])


def study_name(cfg):
    color = 'gray' if cfg['color_mode'] == 'grayscale' else 'rgb'
    scope = cfg.get('backfill_scope', 'full')
    label = {'full': 'remaining_components', 'both-on': 'polar_both_on', 'singles': 'remaining_singles'}[scope]
    return f"{cfg['dataset']}_{label}_{color}_{cfg['image_size']}_v1"


def key(job):
    return (job['backbone'], job.get('partition', 'official'), job['seed'], job['representation'],
            job['circular'], job['blurpool'])


def matrix(cfg):
    base = dict(cfg)
    del base['experiment']
    scope = base.pop('backfill_scope', 'full')
    for job in d.study_jobs(base):
        if job['circular'] or job['blurpool']:
            continue
        rep = job['representation']
        for circ, blur in ((False, False), (False, True), (True, False), (True, True)):
            if circ and rep.endswith('cartesian'):
                continue
            previous = (not circ and not blur) or (
                cfg['dataset'] != 'outex' and circ and blur and rep in ('spatial_ordinarypolar', 'fourier_logpolar'))
            if scope == 'both-on' and circ != blur:
                continue
            if scope == 'singles' and circ and blur:
                previous = True
            run_id = job['run_id'].split('__circ-')[0] + f'__circ-{int(circ)}__bp-{int(blur)}'
            yield previous, dict(job, circular=circ, blurpool=blur, component_package='image_full_factorial', run_id=run_id)


def study_jobs(cfg):
    jobs = [job for previous, job in matrix(cfg) if not previous]
    ds = cfg['dataset']
    count = {'both-on': BOTH_ON[ds], 'full': COUNTS[ds], 'singles': COUNTS[ds] - BOTH_ON[ds]}
    if len(jobs) != count[cfg.get('backfill_scope', 'full')] or len({key(j) for j in jobs}) != len(jobs):
        raise ValueError('Incomplete or duplicated component matrix.')
    return [dict(job, index=i) for i, job in enumerate(jobs)]


def verify_controls(results, cfg, manifest, software):
    expected = {key(job) for previous, job in matrix(cfg) if previous}
    found, initial, parents = set(), {}, {}
    names = PARENTS[cfg['dataset']]
    if cfg.get('backfill_scope') == 'singles':
        names += (study_name(config(cfg['dataset'], 'both-on')),)
    for name in names:
        folder = results / name
        protocol = m.read_json(folder / 'provenance/protocol.json')
        protocol_hash = m.digest(m.canonical(protocol))
        source_manifest = manifest if protocol.get('kind') == 'native_representations_v1' else manifest['legacy_manifest']
        if (protocol['manifest_sha256'] != m.digest(m.canonical(source_manifest))
                or protocol['synthetic_smoke'] or protocol['augmentation'] != 'none'):
            raise ValueError(f'Different inputs, splits or augmentation in {name}.')
        for field in ('image_size', 'epochs', 'batch_size', 'learning_rate', 'weight_decay', 'seeds', 'rotation_degrees'):
            if cfg[field] != protocol['config'][field]:
                raise ValueError(f'{name}: unmatched {field}.')
        parents[name] = protocol_hash
        for job in m.read_json(folder / 'provenance/jobs.json'):
            directory = folder / job['run_id']
            completed = m.read_json(directory / 'complete.json')
            metadata = m.read_json(directory / 'metadata.json')
            identity = key(job)
            if (identity in found or completed['state'] != 'complete' or metadata['job'] != job
                    or completed['artifacts'].get('metadata.json') != m.digest((directory/'metadata.json').read_bytes())
                    or metadata['protocol_sha256'] != protocol_hash
                    or any(metadata['runtime'][k] != v for k, v in software.items())):
                raise ValueError(f'Invalid frozen control: {directory}')
            found.add(identity)
            pair = f"{job['backbone']}/{job['seed']}"
            value = metadata['initial_parameters_sha256']
            if initial.setdefault(pair, value) != value:
                raise ValueError(f'{name}: initial weights changed for {pair}.')
    if found != expected:
        raise ValueError(f'Unmatched control cells: {found ^ expected}')
    return dict(parents=parents, initial=initial, completed_controls=len(found))


def preflight(cfg, manifest, controls):
    import torch
    from lpspecnet.native_representations import build_model, parameter_digest
    checked = set()
    classes = len(manifest['classes'])
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for job in study_jobs(cfg):
            cell = (job['backbone'], job['seed'], job['circular'], job['blurpool'])
            if cell in checked:
                continue
            checked.add(cell)
            torch.manual_seed(job['seed'])
            model = build_model(job, classes).eval()
            pair = f"{job['backbone']}/{job['seed']}"
            if parameter_digest(model) != controls['initial'][pair]:
                raise ValueError(f'Initial weights differ from the frozen {pair} control on this host.')
            size = cfg['image_size']
            output = model(torch.zeros(1, job['channels'], size, size))
            if output.shape != (1, classes) or not torch.isfinite(output).all():
                raise ValueError(f'Invalid model geometry for {cell}.')
    return len(checked)


def analyze(results, analysis_id, protocol, manifest, runs):
    from lpspecnet.native_analysis import analyze as plot
    from lpspecnet.matched_analysis import load_study
    results = Path(results)
    all_runs = list(runs)
    for name, checksum in protocol['backfill']['parents'].items():
        parent, _, previous = load_study(results.parent / name)
        if m.digest(m.canonical(parent)) != checksum:
            raise ValueError(f'Changed control study: {name}')
        all_runs.extend(previous)
    expected = {key(j) for _, j in matrix(protocol['config'])}
    if len(all_runs) != len(expected) or {key(r['job']) for r in all_runs} != expected:
        raise ValueError('Incomplete combined matrix.')
    for circ, blur in ((False, False), (False, True), (True, False), (True, True)):
        tag = f'circ-{int(circ)}_blur-{int(blur)}'
        selected = [r for r in all_runs if key(r['job'])[-2:] == (circ, blur)]
        if not selected:
            continue
        plot(results, analysis_id, protocol, manifest, selected,
             output_dir=results/'analysis'/analysis_id/tag, component_label=tag)


def main():
    from lpspecnet import native_representations as n
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('root', type=Path)
    parser.add_argument('dataset', choices=PARENTS)
    parser.add_argument('index', type=int, nargs='?')
    parser.add_argument('--scope', choices=['full', 'both-on', 'singles'], default='full')
    a = parser.parse_args()
    cfg = config(a.dataset, a.scope)
    base = a.root/'results'/PARENTS[a.dataset][0]
    first = m.read_json(base/'provenance/jobs.json')[0]
    data = Path(m.read_json(base/first['run_id']/'metadata.json')['data_root_on_execution_host'])
    study = study_name(cfg)
    if a.action == 'prepare':
        n.prepare(a.root, study, data, cfg)
    else:
        if a.index is None:
            parser.error('run requires an array index')
        n.run(a.root, study, a.index, data)


if __name__ == '__main__':
    main()
