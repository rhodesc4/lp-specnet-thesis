"""Eight LP-SpecNet fits isolate circular padding and BlurPool on KTH Fourier log-polar."""
from pathlib import Path
import numpy as np
from lpspecnet import matched as m, kth_flp_components as f, representation_backbones as b, representation_comparison as r
from lpspecnet.kth_blurpool import reference_identity, RUNTIME_KEYS
from lpspecnet.squeezenet_ablation import convergence_metrics

EXPERIMENT = 'kth_flp_ablation_224_v1'
REFERENCES = (f.BARE, f.EXPERIMENT)
CELLS = {(False,False):'Neither', (True,False):'Circular only', (False,True):'BlurPool only', (True,True):'Both'}
METRICS = ('native','worst_rotation','mean_rotation')
CONTRASTS = {'circular_without_blurpool':'Circular gain, BP OFF',
             'circular_with_blurpool':'Circular gain, BP ON',
             'blurpool_without_circular':'BlurPool gain, circ OFF',
             'blurpool_with_circular':'BlurPool gain, circ ON',
             'both_minus_neither':'Both minus neither', 'interaction':'Interaction'}


def validate_config(config):
    if config.get('experiment') != EXPERIMENT:
        raise ValueError('Use the registered eight-fit KTH Fourier log-polar ablation.')
    f.validate_config(dict(config,experiment=f.EXPERIMENT))


def validate_protocol(config, smoke=False):
    m.validate_config(config)
    f.validate_protocol(dict(config,experiment=f.EXPERIMENT),smoke)


def study_jobs(config):
    validate_config(config)
    return [dict(index=i,backbone='lpspecnet',representation='fourier_logpolar',fold=fold,seed=42,
                 circular=circ,blurpool=bp,
                 run_id=f'lpspecnet__fourier_logpolar__circ-{int(circ)}__bp-{int(bp)}__fold-{fold}__seed-0000000042')
            for i,(circ,bp,fold) in enumerate((circ,bp,fold) for circ,bp in ((True,False),(False,True)) for fold in config['folds'])]


def protocol_details(config):
    details=f.protocol_details(dict(config,experiment=f.EXPERIMENT))
    details.update(model='CNN-only LP-SpecNet; native BN/residuals/dropout; circular-only and BlurPool-only arms',
        budget='exactly eight NEW fits; reuse four neither and four both-component LP fits; no SqueezeNet fits',
        primary_endpoint='native balanced accuracy: conditional circular/BlurPool effects and interaction (both-circular_only-blur_only+neither), paired within fold',
        secondary_endpoint='same contrasts for worst and mean additional synthetic rotation; prediction consistency and convergence',
        initialization='same learned initialization and independent loader RNG as the eight frozen LP reference fits',
        circular_padding='angular axis only at padded convolutions and any BlurPool filters; radius never wraps',
        boundary_without_circular='convolutions zero-pad; BlurPool reflects both axes; circular treatment replaces angular boundary only',
        reference_studies=list(REFERENCES),
        limitations='exploratory follow-up informed by inspected KTH tests; fixed recipe, one seed, four overlapping specimen folds; descriptive fold SD, not population CI; BlurPool includes stem and changes downsampling; no augmentation, latency claim, automatic extension or test-selected checkpoint')
    return details


def cell(run):
    return run['job']['circular'],run['job']['blurpool']


def references(results_parent, manifest, config, smoke):
    from lpspecnet.matched_analysis import load_study
    controls,identities=[],{}
    for study in REFERENCES:
        protocol,original_manifest,runs=load_study(Path(results_parent)/study)
        reps=list(r.REPRESENTATIONS) if study==f.BARE else ['fourier_logpolar']
        if (protocol['config']!=dict(config,experiment=study,representations=reps)
                or protocol['synthetic_smoke']!=smoke or protocol['augmentation']!='none' or original_manifest!=manifest):
            raise ValueError(f'Reference settings/datasets differ: {study}')
        identities[study]=reference_identity(protocol,runs)
        controls.extend(x for x in runs if x['job']['backbone']=='lpspecnet' and x['job']['representation']=='fourier_logpolar')
    expected={(on,on,fold) for on in (False,True) for fold in config['folds']}
    if len(controls)!=8 or {(*cell(x),x['job']['fold']) for x in controls}!=expected:
        raise ValueError('Expected exactly eight complete both-OFF/both-ON LP controls.')
    first=controls[0]['metadata']
    runtime={key:first['runtime'][key] for key in RUNTIME_KEYS}
    initialization={key:first[key] for key in ('initial_parameters_sha256','parameters')}
    for run in controls:
        meta=run['metadata']
        if any(meta[key]!=value for key,value in initialization.items()):
            raise ValueError('Reference learned initialization or parameter count differs.')
        if any(meta['runtime'][key]!=value for key,value in runtime.items()):
            raise ValueError('Reference training software/device settings differ.')
    return controls,dict(references=identities,runtime=runtime,initialization=initialization)


def prepare_reference(root, manifest, config, smoke):
    import torchvision
    _,contract=references(Path(root)/'results',manifest,config,smoke)
    checks={study:b.compatible_source(Path(root)/'results'/study) for study in REFERENCES}
    local=dict(m.runtime(m.torch.device('cpu')),torchvision=torchvision.__version__)
    if any(local[key]!=contract['runtime'][key] for key in RUNTIME_KEYS if key not in {'device','deterministic_algorithms'}):
        raise ValueError('Preparation software differs from references; restore the original environment.')
    print('Frozen 8 completed LP controls; exactly EIGHT new fits: four circular-only and four BlurPool-only.')
    return dict(contract,source_compatibility=checks)


def validate_metadata(protocol, metadata):
    contract=protocol.get('component_references')
    if not contract:raise ValueError('Missing frozen component-reference contract.')
    job=metadata['job']
    if (job['backbone']!='lpspecnet' or job['representation']!='fourier_logpolar'
            or any(type(job[key]) is not bool for key in ('circular','blurpool')) or job['circular']==job['blurpool']):
        raise ValueError('Expected LP Fourier log-polar with exactly ONE component enabled.')
    if any(metadata[key]!=value for key,value in contract['initialization'].items()):
        raise ValueError('New/reference learned initialization or parameter count differs.')
    if any(metadata['runtime'][key]!=value for key,value in contract['runtime'].items()):
        raise ValueError('New/reference training software/device settings differ.')


def comparison_runs(results, protocol, manifest, runs):
    controls,current=references(Path(results).parent,manifest,protocol['config'],protocol['synthetic_smoke'])
    frozen=protocol.get('component_references',{})
    if any(frozen.get(key)!=value for key,value in current.items()):
        raise ValueError('References no longer match the frozen component contract.')
    for run in runs:validate_metadata(protocol,run['metadata'])
    combined=controls+runs
    expected={(circ,bp,fold) for circ,bp in CELLS for fold in protocol['config']['folds']}
    if len(combined)!=16 or {(*cell(x),x['job']['fold']) for x in combined}!=expected:
        raise ValueError('Expected all 16 runs in the four-setting, four-fold ablation.')
    return combined


def paired_differences(metrics, folds):
    indexed={(x['circular'],x['blurpool'],x['fold']):x for x in metrics}
    rows=[]
    for fold in folds:
        neither,circ,blur,both=[indexed[c,b,fold] for c,b in CELLS]
        for name,left,right in [('circular_without_blurpool',circ,neither),('circular_with_blurpool',both,blur),
                                ('blurpool_without_circular',blur,neither),('blurpool_with_circular',both,circ),
                                ('both_minus_neither',both,neither)]:
            rows.append(dict(fold=fold,contrast=name,**{key+'_pp':100*(left[key]-right[key]) for key in METRICS}))
        rows.append(dict(fold=fold,contrast='interaction',**{
            key+'_pp':100*(both[key]-circ[key]-blur[key]+neither[key]) for key in METRICS}))
    return rows


def analyze(results, analysis_id, protocol, manifest, runs):
    from lpspecnet.matched_analysis import csv_file
    import matplotlib.pyplot as plt
    combined=comparison_runs(results,protocol,manifest,runs)
    destination=Path(results)/'analysis'/analysis_id
    if destination.exists():raise FileExistsError('Analysis exists; choose a new ID.')
    figures=destination/'figures';figures.mkdir(parents=True)
    folds=protocol['config']['folds']
    indexed={(*cell(x),x['job']['fold']):x for x in combined}
    metrics,convergence,curves,aggregate=[],[],[],[]
    for run in combined:
        circ,bp=cell(run);job=run['job'];data=run['suites']['physical']
        identity=dict(study=run['metadata']['protocol']['study'],run_id=job['run_id'],backbone='lpspecnet',
                      representation='fourier_logpolar',circular=circ,blurpool=bp,fold=job['fold'],seed=job['seed'],
                      reused_control=run['metadata']['protocol']['study']!=protocol['study'],label=CELLS[circ,bp])
        metrics.append(dict(identity,native=float(data['balanced'][0]),worst_rotation=float(data['balanced'].min()),
                            mean_rotation=float(data['balanced'].mean()),parameters=run['metadata']['parameters'],gpu=run['metadata']['runtime']['gpu']))
        convergence.append(dict(identity,**convergence_metrics(run['history'])))
        for i,condition in enumerate(data['conditions']):
            curves.append(dict(identity,**condition,balanced_accuracy=float(data['balanced'][i]),prediction_consistency=float(data['consistency'][i])))
    for circ,bp in CELLS:
        for key in METRICS:
            values=[x[key] for x in metrics if (x['circular'],x['blurpool'])==(circ,bp)]
            aggregate.append(dict(circular=circ,blurpool=bp,label=CELLS[circ,bp],metric=key,mean=float(np.mean(values)),
                                  descriptive_sd=float(np.std(values,ddof=1)),n_folds=len(values)))
    paired=paired_differences(metrics,folds)
    for name,rows in [('per_run_metrics',metrics),('aggregate_metrics',aggregate),('paired_differences',paired),
                      ('convergence',convergence),('transformation_metrics',curves)]:
        csv_file(destination/f'{name}.csv',rows)
    lookup={(x['circular'],x['blurpool'],x['metric']):x for x in aggregate}

    def save(fig,name):
        title='SYNTHETIC SMOKE — NOT RESEARCH RESULTS' if protocol['synthetic_smoke'] else 'LP-SpecNet · KTH Fourier log-polar · no augmentation'
        fig.suptitle(title)
        fig.text(.5,.012,'Circular: angular boundary only · BlurPool: Tri-3 including stem · four specimen folds, seed 42',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.035,1,.95),h_pad=2.5)
        for suffix in ('png','pdf'):fig.savefig(figures/f'{name}.{suffix}',dpi=160)
        plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,key in zip(axes,METRICS[:2]):
        for i,(circ,bp) in enumerate(CELLS):
            row=lookup[circ,bp,key]
            ax.bar(i,100*row['mean'],yerr=100*row['descriptive_sd'],capsize=3,color=f'C{i}')
        ax.set_xticks(range(4),list(CELLS.values()))
        ax.set(title=key.replace('_',' '),ylabel='Balanced accuracy (%)',ylim=(0,105));ax.grid(axis='y',alpha=.2)
    save(fig,'accuracy_comparison')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,key in zip(axes,METRICS[:2]):
        for circ,bp in CELLS:
            values=[next(x[key] for x in metrics if (x['circular'],x['blurpool'],x['fold'])==(circ,bp,fold)) for fold in folds]
            ax.plot(range(4),np.array(values)*100,'o-',label=CELLS[circ,bp])
        ax.set_xticks(range(4),[fold.upper() for fold in folds])
        ax.set(title=key.replace('_',' '),xlabel='Held-out specimen fold',ylabel='Balanced accuracy (%)',ylim=(0,101));ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,'fold_accuracy')
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    for ax,key in zip(axes,METRICS[:2]):
        for j,fold in enumerate(folds):
            values=[next(x[key+'_pp'] for x in paired if x['fold']==fold and x['contrast']==name) for name in CONTRASTS]
            ax.scatter(values,np.arange(len(CONTRASTS))+(j-1.5)*.12,label=f'Fold {fold.upper()}')
        ax.set_yticks(range(len(CONTRASTS)),list(CONTRASTS.values()));ax.invert_yaxis();ax.axvline(0,color='black',lw=.8)
        ax.set(title=key.replace('_',' '),xlabel='Paired difference (percentage points)');ax.legend(fontsize=8);ax.grid(axis='x',alpha=.2)
    save(fig,'component_effects')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,key in zip(axes,('balanced','consistency')):
        for circ,bp in CELLS:
            values=np.array([indexed[circ,bp,fold]['suites']['physical'][key] for fold in folds])*100
            xs=protocol['config']['rotation_degrees']
            ax.plot(xs,values.mean(0),label=CELLS[circ,bp]);ax.fill_between(xs,values.min(0),values.max(0),alpha=.1)
        ax.set(xlabel='Additional synthetic image rotation (degrees)',ylabel='Balanced accuracy (%)' if key=='balanced' else 'Prediction consistency (%)',ylim=(0,101));ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,'rotation_curves')
    for mode in ('train','eval_train'):
        for metric in ('loss','accuracy'):
            fig,axes=plt.subplots(2,2,figsize=(12,9))
            for ax,(circ,bp) in zip(axes.flat,CELLS):
                for fold in folds:
                    history=indexed[circ,bp,fold]['history']
                    ax.plot([int(h['epoch']) for h in history],[float(h[f'{mode}_{metric}'])*(100 if metric=='accuracy' else 1) for h in history],label=f'Fold {fold.upper()}')
                ax.set(title=CELLS[circ,bp],xlabel='Epoch',ylabel=('Clean train (eval mode)' if mode=='eval_train' else 'Train (training mode)')+' '+('accuracy (%)' if metric=='accuracy' else 'loss'));ax.legend(fontsize=8);ax.grid(alpha=.2)
            save(fig,f'{mode}_{metric}')
    flags=[x['study']+'/'+x['run_id'] for x in convergence if x['review_needed']]
    lines=[f'# {protocol["study"]}', '', 'Eight new LP-SpecNet fits + eight frozen controls. Fourier log-polar only, 224 pixels, 300 epochs, no augmentation.',
           'Four settings separate circular padding from BlurPool, including stem. No new SqueezeNet fits.', '',
           '| Components | Native (%) | Worst rotation (%) | Mean rotation (%) |','|---|---:|---:|---:|']
    for circ,bp in CELLS:
        lines.append('| '+CELLS[circ,bp]+' | '+' | '.join(f'{100*lookup[circ,bp,key]["mean"]:.2f}' for key in METRICS)+' |')
    lines+=['', '| Contrast | Native mean change (pp) | Worst-rotation mean change (pp) |','|---|---:|---:|']
    for name,label in CONTRASTS.items():
        lines.append('| '+label+' | '+' | '.join(f'{np.mean([x[key+"_pp"] for x in paired if x["contrast"]==name]):.2f}' for key in METRICS[:2])+' |')
    lines+=['', 'Primary: native conditional component effects and interaction; paired_differences.csv gives all four fold differences for each contrast.',
            'Interaction = both - circular only - BlurPool only + neither. Positive means the joint accuracy gain exceeds the sum of isolated gains on this percentage-point scale; it is not proof of a mechanism.',
            'Worst rotation is the minimum across conditions per run, then averaged. Bars show descriptive fold SD; rotation bands show fold ranges, not confidence intervals.',
            f'Convergence flags: {len(flags)}/16 including reused controls. Review convergence.csv and the four training-curve figures; no automatic extensions.',
            'Clean train (eval mode) curves are training data, not validation/test curves. Fixed final checkpoints; no per-epoch held-out curves.',
            'Exploratory follow-up; one seed, four overlapping training folds, fixed shared recipe, GPU models may differ. No latency, universal superiority or new-dataset claim.',
            'Circular changes angular boundaries of padded convolutions and any BlurPool filters; non-circular convolutions zero-pad, non-circular BlurPool reflects. Radius never wraps.']
    if protocol['synthetic_smoke']:lines.insert(1,'SYNTHETIC SMOKE — NOT RESEARCH RESULTS; reduced smoke budget')
    (destination/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    m.write_json(destination/'analysis_manifest.json',dict(created_at=m.now(),protocol_sha256=m.digest(m.canonical(protocol)),
        references=protocol['component_references']['references'],source_manifest=m.source_manifest(),
        inputs={x['metadata']['protocol']['study']+'/'+x['job']['run_id']:x['completion_sha256'] for x in combined},convergence_review_runs=flags))
    print('Saved:',destination)
    return destination
