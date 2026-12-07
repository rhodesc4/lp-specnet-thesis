"""Four KTH Fourier log-polar LP fits complete a two-input/component-package comparison."""
from pathlib import Path
import numpy as np
from lpspecnet import matched as m, representation_backbones as b, representation_comparison as r
from lpspecnet.kth_blurpool import reference_identity, RUNTIME_KEYS
from lpspecnet.squeezenet_ablation import convergence_metrics

EXPERIMENT = 'kth_flp_components_224_v1'
BARE = 'kth_lpspecnet_representations_224_v1'
ENHANCED = 'kth_blurpool_224_v1'
REPS = ('spatial_ordinarypolar', 'fourier_logpolar')
CELLS = {(rep, enabled): f'{r.SHORT[rep]} · circ/BP {"ON" if enabled else "OFF"}'
         for rep in REPS for enabled in (False, True)}


def reference_config(config, study):
    return dict(config, experiment=study, representations=list(r.REPRESENTATIONS) if study == BARE else ['spatial_linearpolar'])


def validate_config(config):
    if config.get('experiment') != EXPERIMENT or config.get('representations') != ['fourier_logpolar']:
        raise ValueError('Use the registered four-fit KTH Fourier log-polar experiment.')
    r.validate_config(dict(reference_config(config, BARE), experiment='kth_representations_224_v1'))


def validate_protocol(config, smoke=False):
    m.validate_config(config)
    b.validate_protocol(reference_config(config, BARE), smoke)


def study_jobs(config):
    validate_config(config)
    return [dict(index=i, backbone='lpspecnet', representation='fourier_logpolar', fold=fold, seed=42,
                 circular=True, blurpool=True,
                 run_id=f'lpspecnet__fourier_logpolar__circ-1__bp-1__fold-{fold}__seed-0000000042')
            for i, fold in enumerate(config['folds'])]


def protocol_details(config):
    details = b.protocol_details(reference_config(config, BARE))
    details.pop('reference_study')
    details.update(model='CNN-only LP-SpecNet; native BN/residuals/dropout; circular padding and BlurPool enabled',
        budget='exactly four NEW fits; reuse 12 LP fits across two frozen reference studies; no new SqueezeNet fits',
        primary_endpoint='paired native balanced accuracy: enhanced Fourier log-polar minus enhanced spatial ordinary polar',
        secondary_endpoint='worst additional rotation, mean rotation, consistency; package interaction (FLP_on-FLP_off)-(SP_on-SP_off)',
        initialization='same learned initialization and independent loader RNG as the three completed LP reference cells',
        circular_padding='angular axis only; radius never wraps',
        blurpool='existing Tri-3 treatment, stem and three stages; dense operator followed by blur and stride two',
        reference_studies=[BARE, ENHANCED],
        limitations='exploratory, informed by inspected KTH tests; four overlapping specimen folds, seed 42; descriptive SD only; components tested jointly; SP versus FLP changes both domain and radial spacing; no augmentation, latency claim, automatic extension or test-selected checkpoint')
    return details


def cell(run):
    job = run['job']
    rep = 'spatial_ordinarypolar' if job['representation'] == 'spatial_linearpolar' else job['representation']
    return rep, job['blurpool']


def references(results_parent, manifest, config, smoke):
    from lpspecnet.matched_analysis import load_study
    controls, identities = [], {}
    for study in (BARE, ENHANCED):
        protocol, original_manifest, runs = load_study(Path(results_parent)/study)
        if (protocol['config'] != reference_config(config, study) or protocol['synthetic_smoke'] != smoke
                or protocol['augmentation'] != 'none' or original_manifest != manifest):
            raise ValueError(f'Reference settings/datasets differ: {study}')
        identities[study] = reference_identity(protocol, runs)
        controls.extend(x for x in runs if x['job']['backbone']=='lpspecnet' and cell(x)[0] in REPS)
    expected = {(rep, enabled, fold) for rep,enabled in CELLS if (rep,enabled)!=('fourier_logpolar',True)
                for fold in config['folds']}
    actual = {(cell(x)[0],cell(x)[1],x['job']['fold']) for x in controls}
    if len(controls)!=12 or actual!=expected:
        raise ValueError('Expected exactly three complete four-fold LP reference cells.')
    first = controls[0]['metadata']
    runtime = {key:first['runtime'][key] for key in RUNTIME_KEYS}
    initialization = {key:first[key] for key in ('initial_parameters_sha256','parameters')}
    for run in controls:
        meta = run['metadata']
        if run['job']['circular'] != run['job']['blurpool']:
            raise ValueError('Reference must have both components ON or both OFF.')
        if any(meta[key]!=value for key,value in initialization.items()):
            raise ValueError('Reference learned initialization or parameter count differs.')
        if any(meta['runtime'][key]!=value for key,value in runtime.items()):
            raise ValueError('Reference training software/device settings differ.')
    return controls, dict(references=identities, runtime=runtime, initialization=initialization)


def prepare_reference(root, manifest, config, smoke):
    import torchvision
    _, contract = references(Path(root)/'results', manifest, config, smoke)
    checks = {study:b.compatible_source(Path(root)/'results'/study, allow_polar_alias=study==ENHANCED) for study in (BARE, ENHANCED)}
    local = dict(m.runtime(m.torch.device('cpu')), torchvision=torchvision.__version__)
    if any(local[key]!=contract['runtime'][key] for key in RUNTIME_KEYS if key not in {'device','deterministic_algorithms'}):
        raise ValueError('Preparation software differs from reference training; restore the original environment.')
    print('Frozen 12 completed LP controls; exactly FOUR new Fourier log-polar fits.')
    return dict(contract, source_compatibility=checks)


def validate_metadata(protocol, metadata):
    contract = protocol.get('component_references')
    if not contract:
        raise ValueError('Missing frozen component-reference contract.')
    job = metadata['job']
    if job['backbone']!='lpspecnet' or job['representation']!='fourier_logpolar' or not (job['circular'] and job['blurpool']):
        raise ValueError('Expected LP Fourier log-polar with circular padding AND BlurPool.')
    if any(metadata[key]!=value for key,value in contract['initialization'].items()):
        raise ValueError('New/reference learned initialization or parameter count differs.')
    if any(metadata['runtime'][key]!=value for key,value in contract['runtime'].items()):
        raise ValueError('New/reference training software/device settings differ.')


def comparison_runs(results, protocol, manifest, runs):
    controls, current = references(Path(results).parent, manifest, protocol['config'], protocol['synthetic_smoke'])
    frozen = protocol.get('component_references', {})
    if any(frozen.get(key)!=value for key,value in current.items()):
        raise ValueError('References no longer match the frozen component contract.')
    for run in runs:
        validate_metadata(protocol, run['metadata'])
    return controls + runs


def paired_differences(metrics, folds):
    indexed = {(x['representation'],x['components_on'],x['fold']):x for x in metrics}
    rows = []
    for fold in folds:
        sp0, sp1, flp0, flp1 = [indexed[rep,on,fold] for rep,on in CELLS]
        for name, left, right in [('enhanced_FLP_minus_SP',flp1,sp1),('bare_FLP_minus_SP',flp0,sp0),
                                  ('SP_package_gain',sp1,sp0),('FLP_package_gain',flp1,flp0)]:
            rows.append(dict(fold=fold, contrast=name, **{key+'_pp':100*(left[key]-right[key])
                            for key in ('native','worst_rotation','mean_rotation')}))
        rows.append(dict(fold=fold, contrast='package_interaction', **{
            key+'_pp':100*((flp1[key]-flp0[key])-(sp1[key]-sp0[key]))
            for key in ('native','worst_rotation','mean_rotation')}))
    return rows


def analyze(results, analysis_id, protocol, manifest, runs):
    from lpspecnet.matched_analysis import csv_file
    import matplotlib.pyplot as plt
    combined = comparison_runs(results, protocol, manifest, runs)
    destination = Path(results)/'analysis'/analysis_id
    if destination.exists():
        raise FileExistsError('Analysis exists; choose a new ID.')
    figures = destination/'figures'; figures.mkdir(parents=True)
    metrics, convergence, curves, aggregate = [], [], [], []
    indexed = {(cell(x)[0],cell(x)[1],x['job']['fold']):x for x in combined}
    folds = protocol['config']['folds']
    for run in combined:
        rep,on = cell(run); data = run['suites']['physical']; job = run['job']
        identity = dict(study=run['metadata']['protocol']['study'], run_id=job['run_id'], backbone='lpspecnet',
                        representation=rep, components_on=on, fold=job['fold'], seed=job['seed'],
                        reused_control=run['metadata']['protocol']['study']!=protocol['study'], label=CELLS[rep,on])
        metrics.append(dict(identity, native=float(data['balanced'][0]), worst_rotation=float(data['balanced'].min()),
                            mean_rotation=float(data['balanced'].mean()), parameters=run['metadata']['parameters'],
                            gpu=run['metadata']['runtime']['gpu']))
        convergence.append(dict(identity, **convergence_metrics(run['history'])))
        for i,condition in enumerate(data['conditions']):
            curves.append(dict(identity, **condition, balanced_accuracy=float(data['balanced'][i]),
                               prediction_consistency=float(data['consistency'][i])))
    for rep,on in CELLS:
        for key in ('native','worst_rotation','mean_rotation'):
            values = [x[key] for x in metrics if (x['representation'],x['components_on'])==(rep,on)]
            aggregate.append(dict(representation=rep, components_on=on, metric=key, mean=float(np.mean(values)),
                                  descriptive_sd=float(np.std(values,ddof=1)), n_folds=len(values)))
    paired = paired_differences(metrics, folds)
    for name, rows in [('per_run_metrics',metrics),('aggregate_metrics',aggregate),('paired_differences',paired),
                       ('convergence',convergence),('transformation_metrics',curves)]:
        csv_file(destination/f'{name}.csv', rows)

    def save(fig, name):
        title = 'SYNTHETIC SMOKE — NOT RESEARCH RESULTS' if protocol['synthetic_smoke'] else 'LP-SpecNet · KTH input × component package'
        fig.suptitle(title); fig.tight_layout(rect=(0,0,1,.95), h_pad=2.5)
        for suffix in ('png','pdf'):
            fig.savefig(figures/f'{name}.{suffix}', dpi=160)
        plt.close(fig)

    lookup = {(x['representation'],x['components_on'],x['metric']):x for x in aggregate}
    fig,axes = plt.subplots(1,2,figsize=(12,5))
    for ax,key in zip(axes,('native','worst_rotation')):
        for i,(rep,on) in enumerate(CELLS):
            row = lookup[rep,on,key]
            ax.bar(i,100*row['mean'],yerr=100*row['descriptive_sd'],capsize=3,color=f'C{i}')
        ax.set_xticks(range(4),list(CELLS.values()),rotation=15,ha='right')
        ax.set(title=key.replace('_',' '),ylabel='Balanced accuracy (%)',ylim=(0,105));ax.grid(axis='y',alpha=.2)
    save(fig,'accuracy_comparison')
    fig,axes = plt.subplots(1,2,figsize=(12,5))
    for ax,key in zip(axes,('native','worst_rotation')):
        for i,(rep,on) in enumerate(CELLS):
            values = [next(x[key] for x in metrics if (x['representation'],x['components_on'],x['fold'])==(rep,on,f)) for f in folds]
            ax.plot(range(4),np.array(values)*100,'o-',label=CELLS[rep,on])
        ax.set_xticks(range(4),[f.upper() for f in folds]);ax.set(title=key.replace('_',' '),ylabel='Balanced accuracy (%)',ylim=(0,101));ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,'fold_accuracy')
    fig,axes = plt.subplots(1,2,figsize=(12,5))
    for ax,key in zip(axes,('balanced','consistency')):
        for rep,on in CELLS:
            values = np.array([indexed[rep,on,f]['suites']['physical'][key] for f in folds])*100
            xs = protocol['config']['rotation_degrees']
            ax.plot(xs,values.mean(0),label=CELLS[rep,on]);ax.fill_between(xs,values.min(0),values.max(0),alpha=.1)
        ax.set(xlabel='Additional synthetic image rotation (degrees)',ylabel='Balanced accuracy (%)' if key=='balanced' else 'Prediction consistency (%)',ylim=(0,101));ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,'rotation_curves')
    for mode in ('train','eval_train'):
        for metric in ('loss','accuracy'):
            fig,axes = plt.subplots(2,2,figsize=(12,9))
            for ax,(rep,on) in zip(axes.flat,CELLS):
                for f in folds:
                    history = indexed[rep,on,f]['history']
                    values = [float(h[f'{mode}_{metric}'])*(100 if metric=='accuracy' else 1) for h in history]
                    ax.plot([int(h['epoch']) for h in history],values,label=f'Fold {f.upper()}')
                ax.set(title=CELLS[rep,on],xlabel='Epoch',ylabel=('Clean train (eval mode)' if mode=='eval_train' else 'Train (training mode)')+' '+('accuracy (%)' if metric=='accuracy' else 'loss'))
                ax.legend(fontsize=8);ax.grid(alpha=.2)
            save(fig,f'{mode}_{metric}')
    flags = [x['run_id'] for x in convergence if x['review_needed']]
    lines = [f'# {protocol["study"]}', '', 'Four new LP-SpecNet Fourier log-polar fits; 12 frozen LP controls reused. No new SqueezeNet fits or augmentation.',
             'SP = spatial ordinary polar; FLP = Fourier log-polar; ON/OFF applies to circular padding AND BlurPool (including stem).', '',
             '| Input/component cell | Native mean (%) | Worst-rotation mean (%) |', '|---|---:|---:|']
    for rep,on in CELLS:
        lines.append(f'| {CELLS[rep,on]} | {100*lookup[rep,on,"native"]["mean"]:.2f} | {100*lookup[rep,on,"worst_rotation"]["mean"]:.2f} |')
    lines += ['', 'Primary: enhanced FLP minus enhanced SP native accuracy; all fold differences and package interactions are in paired_differences.csv.',
              'Worst rotation is the minimum across angles per run, then averaged; not the minimum of the mean curve.',
              f'Convergence review flags: {len(flags)}/16, including reused controls. No automatic training extensions or test-selected checkpoints.',
              'Bars show descriptive fold SD; rotation bands show fold ranges, not confidence intervals. One seed; overlapping training folds; exploratory follow-up.',
              'The package contrast does not isolate circular padding from BlurPool. SP versus FLP changes domain and radial spacing together.',
              'SqueezeNet context remains in the earlier six-representation study; this is not a new matched full-model comparison against SqueezeNet. No latency claim.']
    if protocol['synthetic_smoke']:lines.insert(1,'SYNTHETIC SMOKE — NOT RESEARCH RESULTS')
    (destination/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    m.write_json(destination/'analysis_manifest.json',dict(created_at=m.now(),protocol_sha256=m.digest(m.canonical(protocol)),
                 references=protocol['component_references']['references'],source_manifest=m.source_manifest(),
                 inputs={x['metadata']['protocol']['study']+'/'+x['job']['run_id']:x['completion_sha256'] for x in combined},
                 convergence_review_runs=flags))
    print('Saved:',destination)
    return destination
