"""42 LP-SpecNet backbone fits paired with frozen six-representation SqueezeNet controls."""
from __future__ import annotations
import ast
from pathlib import Path
import zipfile
import numpy as np
from lpspecnet import matched as m, representation_comparison as r
from lpspecnet.kth_blurpool import reference_identity, RUNTIME_KEYS
from lpspecnet.squeezenet_ablation import convergence_metrics

EXPERIMENTS = {f'{d}_lpspecnet_representations_224_v1': f'{d}_representations_224_v1'
               for d in ('outex', 'kth')}
BACKBONES = {'lpspecnet': 'LP-SpecNet backbone (new)', 'squeezenet1_1': 'SqueezeNet 1.1 (reused)'}


def reference_config(config):
    if config.get('experiment') not in EXPERIMENTS:
        raise ValueError('Unknown LP-SpecNet representation experiment.')
    return dict(config, experiment=EXPERIMENTS[config['experiment']])


def validate_config(config):
    r.validate_config(reference_config(config))


def validate_protocol(config, smoke=False):
    m.validate_config(config)
    r.validate_protocol(reference_config(config), smoke)


def study_jobs(config):
    return [dict(job, backbone='lpspecnet', run_id=job['run_id'].replace('squeezenet1_1__', 'lpspecnet__', 1))
            for job in r.study_jobs(reference_config(config))]


def protocol_details(config):
    details = r.protocol_details(reference_config(config))
    details.update(
        model='LP-SpecNet CNN backbone only: native BatchNorm, residual blocks and dropout retained; no DSP/fusion, circular padding or BlurPool',
        primary_endpoint='paired LP-SpecNet minus SqueezeNet native balanced accuracy for each representation, within each dataset',
        initialization='scratch; identical LP-SpecNet learned parameters within each seed across representations; initialization is not shared across different architectures; independent matched loader RNG',
        circular_padding='off in every arm; native zero padding and strided convolutions retained in LP-SpecNet',
        reference_study=EXPERIMENTS[config['experiment']],
        limitations=details['limitations']+'; reuse completed SqueezeNet controls; equal recipe, not separately tuned optima; architecture-specific BatchNorm/dropout retained; GPU models may differ')
    return details


def compatible_source(reference, allow_polar_alias=False):
    """Permit registration/reporting edits, but require unchanged numerical training code."""
    provenance = Path(reference)/'provenance'
    source = m.read_json(provenance/'source_manifest.json')
    guard = ast.parse(
        'if config.get("experiment") in {"outex_lpspecnet_representations_224_v1", "kth_lpspecnet_representations_224_v1"}:\n'
        '    from lpspecnet.representation_backbones import validate_metadata\n'
        '    validate_metadata(protocol, metadata)\n').body[0]

    component_guard = ast.parse(
        'if config.get("experiment") == "kth_flp_components_224_v1":\n'
        '    from lpspecnet.kth_flp_components import validate_metadata\n'
        '    validate_metadata(protocol, metadata)\n').body[0]

    sq_component_guard = ast.parse(
        'if config.get("experiment") == "kth_squeezenet_flp_components_224_v1":\n'
        '    from lpspecnet.kth_squeezenet_flp import validate_metadata\n'
        '    validate_metadata(protocol, metadata)\n').body[0]

    ablation_guard = ast.parse(
        'if config.get("experiment") == "kth_flp_ablation_224_v1":\n'
        '    from lpspecnet.kth_flp_ablation import validate_metadata\n'
        '    validate_metadata(protocol, metadata)\n').body[0]

    class RemoveGuard(ast.NodeTransformer):
        def visit_If(self, node):
            return None if ast.dump(node) in {ast.dump(guard), ast.dump(component_guard), ast.dump(sq_component_guard), ast.dump(ablation_guard)} else self.generic_visit(node)

    with zipfile.ZipFile(provenance/'source_snapshot.zip') as archive:
        for path, sha in source.items():
            old = archive.read(path)
            if m.digest(old) != sha:
                raise ValueError(f'Reference source snapshot is corrupt: {path}')
            if not path.startswith('src/') or path in {
                'src/lpspecnet/matched_analysis.py', 'src/lpspecnet/representation_backbones.py'}:
                continue
            new = (m.REPO/path).read_bytes()
            allowed = {'src/lpspecnet/matched.py': {'experiment_module', 'validate_config', 'prepare'},
                       'src/lpspecnet/representation_comparison.py': {'analyze'}}
            if path in allowed:
                trees = [ast.parse(x) for x in (old, new)]
                if path == 'src/lpspecnet/matched.py' and allow_polar_alias:
                    # The older BlurPool source predates the ordinary-polar alias and unused Fourier-ordinary arm.
                    added = ast.parse("""if representation == "fourier_ordinarypolar":
    from lpspecnet.features.logpolar import compute_fft_magnitude
    from lpspecnet.polar_control import linear_radius
    n = image.shape[0]
    polar = cv2.warpPolar(compute_fft_magnitude(image, window=False), (n, n), (n//2, n//2),
                          linear_radius(n), cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR)
    result = _normalize(polar)
""").body[0]
                    alias = ast.parse('representation in {"spatial_linearpolar", "spatial_ordinarypolar"}', mode='eval').body
                    old_names = ('spatial_logpolar','fourier_logpolar','spatial_cartesian','fourier_cartesian','spatial_linearpolar')
                    class NormalizeAlias(ast.NodeTransformer):
                        def visit_If(self, node):
                            node = self.generic_visit(node)
                            if ast.dump(node.test)==ast.dump(added.test) and ast.dump(ast.Module(body=node.body,type_ignores=[]))==ast.dump(ast.Module(body=added.body,type_ignores=[])):
                                return node.orelse
                            if ast.dump(node.test)==ast.dump(alias):
                                node.test=ast.parse('representation == "spatial_linearpolar"',mode='eval').body
                            return node
                        def visit_Assign(self, node):
                            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='REPRESENTATIONS':
                                if ast.literal_eval(node.value)==old_names+('spatial_ordinarypolar','fourier_ordinarypolar'):
                                    node.value=ast.parse(repr(old_names),mode='eval').body
                            return node
                    for tree in trees:
                        NormalizeAlias().visit(tree)
                for tree in trees:
                    RemoveGuard().visit(tree)
                    tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name in allowed[path])]
                if ast.dump(trees[0]) != ast.dump(trees[1]):
                    raise ValueError(f'Shared numerical source changed: {path}')
            elif m.digest(new) != sha:
                raise ValueError(f'Shared numerical source changed: {path}')
    return dict(reference_source_sha256=m.digest(m.canonical(source)),
                checked='archive hashes and shared src; registration/preparation, metadata guards, reporting; exact ordinary-polar alias migration only when requested',
                ordinary_polar_alias_migration=allow_polar_alias)


def check_reference(config, protocol, manifest, original_manifest, smoke):
    if (reference_config(config) != protocol['config'] or smoke != protocol['synthetic_smoke']
            or protocol['augmentation'] != 'none'):
        raise ValueError('LP-SpecNet/reference training or evaluation settings differ.')
    if manifest != original_manifest:
        raise ValueError('LP-SpecNet/reference datasets differ (bytes, sources, labels or splits).')


def prepare_reference(root, manifest, config, smoke):
    from lpspecnet.matched_analysis import load_study
    import torchvision
    reference = Path(root)/'results'/EXPERIMENTS[config['experiment']]
    protocol, original_manifest, controls = load_study(reference)
    check_reference(config, protocol, manifest, original_manifest, smoke)
    source_check = compatible_source(reference)
    runtime = {k: controls[0]['metadata']['runtime'][k] for k in RUNTIME_KEYS}
    local = dict(m.runtime(m.torch.device('cpu')), torchvision=torchvision.__version__)
    if any(local[k] != runtime[k] for k in RUNTIME_KEYS if k not in {'device', 'deterministic_algorithms'}):
        raise ValueError('Preparation software differs from SqueezeNet; restore the original environment.')
    print(f'Frozen {len(controls)} completed SqueezeNet controls; {len(controls)} NEW LP-SpecNet fits only.')
    return dict(reference=reference_identity(protocol, controls), runtime=runtime, source_compatibility=source_check)


def validate_metadata(protocol, metadata):
    contract = protocol.get('backbone_reference')
    if not contract:
        raise ValueError('Missing frozen SqueezeNet reference contract.')
    job = metadata['job']
    if job['backbone'] != 'lpspecnet' or job['circular'] or job['blurpool']:
        raise ValueError('Expected the LP-SpecNet backbone with both components off.')
    if any(metadata['runtime'][k] != contract['runtime'][k] for k in RUNTIME_KEYS):
        raise ValueError('LP-SpecNet/reference training software/device settings differ.')


def comparison_runs(protocol, manifest, runs, reference_results):
    from lpspecnet.matched_analysis import load_study
    if reference_results is None:
        raise ValueError('Supply --reference-results for the completed six-representation SqueezeNet study.')
    original, original_manifest, controls = load_study(reference_results)
    check_reference(protocol['config'], original, manifest, original_manifest, protocol['synthetic_smoke'])
    contract = protocol.get('backbone_reference')
    if not contract or reference_identity(original, controls) != contract['reference']:
        raise ValueError('SqueezeNet reference no longer matches the frozen contract.')
    for run in runs:
        validate_metadata(protocol, run['metadata'])
    return runs + controls


def analyze(results, analysis_id, protocol, manifest, runs, reference_results):
    from lpspecnet.matched_analysis import csv_file
    import matplotlib.pyplot as plt
    combined = comparison_runs(protocol, manifest, runs, reference_results)
    destination = r.analyze(results, analysis_id, protocol, manifest, runs)
    comparison = destination/'backbone_comparison'; figures = comparison/'figures'
    figures.mkdir(parents=True)
    groups = protocol['config'].get('folds', [str(s) for s in protocol['config']['seeds']])
    unit = 'specimen fold' if 'folds' in protocol['config'] else 'training seed'
    keys = ('native', 'worst_rotation', 'mean_rotation')
    indexed = {(x['job']['backbone'], x['job']['representation'], r.group(x['job'])): x for x in combined}
    metrics, convergence, curves, aggregate, paired = [], [], [], [], []
    for run in combined:
        job = run['job']; data = run['suites']['physical']
        identity = dict(job, study=run['metadata']['protocol']['study'], reused_control=job['backbone']=='squeezenet1_1',
                        backbone_label=BACKBONES[job['backbone']], representation_label=r.LABELS[job['representation']],
                        paired_group=r.group(job))
        metrics.append(dict(identity, native=float(data['balanced'][0]), worst_rotation=float(data['balanced'].min()),
                            mean_rotation=float(data['balanced'].mean()), parameters=run['metadata']['parameters'],
                            gpu=run['metadata']['runtime']['gpu']))
        convergence.append(dict(identity, **convergence_metrics(run['history'])))
        for i, condition in enumerate(data['conditions']):
            curves.append(dict(identity, **condition, balanced_accuracy=float(data['balanced'][i]),
                               prediction_consistency=float(data['consistency'][i])))
    for rep in r.REPRESENTATIONS:
        for backbone in BACKBONES:
            for key in keys:
                values = [x[key] for x in metrics if x['backbone']==backbone and x['representation']==rep]
                aggregate.append(dict(backbone=backbone, representation=rep, metric=key, mean=float(np.mean(values)),
                                      descriptive_sd=float(np.std(values, ddof=1)), n_groups=len(groups), aggregation_unit=unit))
        for g in groups:
            pair = {x['backbone']: x for x in metrics if x['representation']==rep and x['paired_group']==g}
            paired.append(dict(representation=rep, paired_group=g, **{
                key+'_LP_minus_SqueezeNet_pp': 100*(pair['lpspecnet'][key]-pair['squeezenet1_1'][key]) for key in keys}))
    for name, rows in (('per_run_metrics', metrics), ('aggregate_metrics', aggregate), ('paired_differences', paired),
                       ('convergence', convergence), ('transformation_metrics', curves)):
        csv_file(comparison/f'{name}.csv', rows)

    def save(fig, name):
        prefix = 'SYNTHETIC SMOKE — ' if protocol['synthetic_smoke'] else ''
        fig.suptitle(prefix+'LP-SpecNet backbone vs SqueezeNet 1.1 — no circular padding or BlurPool')
        fig.tight_layout(rect=(0, 0, 1, .96), h_pad=2.5)
        for suffix in ('png', 'pdf'):
            fig.savefig(figures/f'{name}.{suffix}', dpi=160)
        plt.close(fig)

    lookup = {(x['backbone'], x['representation'], x['metric']): x for x in aggregate}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, key in zip(axes, keys[:2]):
        for i, (backbone, label) in enumerate(BACKBONES.items()):
            rows = [lookup[backbone, rep, key] for rep in r.REPRESENTATIONS]
            ax.bar(np.arange(6)+(i-.5)*.36, [100*x['mean'] for x in rows], width=.36,
                   yerr=[100*x['descriptive_sd'] for x in rows], capsize=3, label=label)
        ax.set_xticks(range(6), [r.SHORT[rep] for rep in r.REPRESENTATIONS])
        ax.set(title=key.replace('_',' '), ylabel='Balanced accuracy (%)', ylim=(0,101))
        ax.legend(fontsize=8); ax.grid(axis='y', alpha=.2)
    save(fig, 'accuracy_comparison')
    for key in ('balanced', 'consistency'):
        fig, axes = plt.subplots(3, 2, figsize=(13, 12))
        for ax, rep in zip(axes.flat, r.REPRESENTATIONS):
            for backbone, label in BACKBONES.items():
                values = np.array([indexed[backbone,rep,g]['suites']['physical'][key] for g in groups])*100
                xs = protocol['config']['rotation_degrees']
                ax.plot(xs, values.mean(0), label=label)
                ax.fill_between(xs, values.min(0), values.max(0), alpha=.12)
            ax.set(title=r.LABELS[rep], xlabel='Additional synthetic image rotation (degrees)', ylim=(0,101),
                   ylabel='Balanced accuracy (%)' if key=='balanced' else 'Prediction consistency (%)')
            ax.legend(fontsize=8); ax.grid(alpha=.2)
        save(fig, f'rotation_{key}')
    for mode in ('train', 'eval_train'):
        for metric in ('loss', 'accuracy'):
            fig, axes = plt.subplots(3, 2, figsize=(13, 12))
            for ax, rep in zip(axes.flat, r.REPRESENTATIONS):
                for i, g in enumerate(groups):
                    for backbone, style in [('lpspecnet','-'), ('squeezenet1_1','--')]:
                        history = indexed[backbone,rep,g]['history']
                        ax.plot([int(h['epoch']) for h in history], [float(h[f'{mode}_{metric}']) for h in history],
                                color=f'C{i}', linestyle=style, label=f'{BACKBONES[backbone]} · {g.upper()}')
                ax.set(title=r.LABELS[rep], xlabel='Epoch', ylabel=f'{mode.replace("_"," ")} {metric}')
                ax.legend(fontsize=6, ncol=2); ax.grid(alpha=.2)
            save(fig, f'{mode}_{metric}')
    lines = [f'# {protocol["study"]}: matched backbone comparison', '',
             'New LP-SpecNet backbone fits plus frozen completed SqueezeNet 1.1 controls. Six representations; both components off.',
             'Same input tensors, splits, paired loader seeds, optimizer/schedule and final-epoch evaluation. Native BN/dropout differ by architecture.', '',
             '| Representation | LP native (%) | SqueezeNet native (%) | LP − SQ (pp) | LP worst rotation (%) | SQ worst rotation (%) |',
             '|---|---:|---:|---:|---:|---:|']
    for rep in r.REPRESENTATIONS:
        a,b = [100*lookup[backbone,rep,'native']['mean'] for backbone in BACKBONES]
        aw,bw = [100*lookup[backbone,rep,'worst_rotation']['mean'] for backbone in BACKBONES]
        lines.append(f'| {r.LABELS[rep]} | {a:.2f} | {b:.2f} | {a-b:+.2f} | {aw:.2f} | {bw:.2f} |')
    flags = [x['run_id'] for x in convergence if x['review_needed']]
    lines += ['', f'Convergence flags: {len(flags)}/{len(combined)} including reused controls. See convergence.csv and four paired learning-curve figures; no automatic training extensions.',
              f'Bars show descriptive {unit} SD; rotation bands show group ranges, not confidence intervals. Outex repeats the fixed test set across seeds; KTH training folds overlap and use one seed.',
              'All per-group model differences are LP-SpecNet minus SqueezeNet in paired_differences.csv. No population significance or independently optimized-backbone claim.',
              'This follow-up was chosen after inspecting SqueezeNet results. GPU model is recorded per run, software settings are matched; no inference-speed claim.',
              'The parent analysis contains LP-SpecNet representation contrasts, confusion matrices and convergence. Original SqueezeNet results are unchanged.']
    (comparison/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    m.write_json(comparison/'analysis_manifest.json', dict(created_at=m.now(), protocol_sha256=m.digest(m.canonical(protocol)),
                 reference=protocol['backbone_reference']['reference'], source_manifest=m.source_manifest(),
                 inputs={x['job']['run_id']: x['completion_sha256'] for x in combined}, convergence_review_runs=flags))
    print('Saved matched backbone comparison:', comparison)
    return destination
