"""Four SqueezeNet fits complete the KTH backbone/input/component comparison."""
from pathlib import Path
import numpy as np
from lpspecnet import matched as m, kth_flp_components as f, representation_backbones as b, representation_comparison as r
from lpspecnet.kth_blurpool import reference_identity, RUNTIME_KEYS
from lpspecnet.squeezenet_ablation import convergence_metrics

EXPERIMENT = 'kth_squeezenet_flp_components_224_v1'
SQ_BARE = 'kth_representations_224_v1'
REFERENCES = (SQ_BARE, f.BARE, f.ENHANCED, f.EXPERIMENT)
BACKBONES = {'lpspecnet':'LP-SpecNet', 'squeezenet1_1':'SqueezeNet 1.1'}
METRICS = ('native','worst_rotation','mean_rotation')


def lp_config(config):
    return dict(config, experiment=f.EXPERIMENT)


def validate_config(config):
    if config.get('experiment') != EXPERIMENT:
        raise ValueError('Use the registered four-fit SqueezeNet Fourier log-polar experiment.')
    f.validate_config(lp_config(config))


def validate_protocol(config, smoke=False):
    m.validate_config(config)
    f.validate_protocol(lp_config(config), smoke)


def study_jobs(config):
    validate_config(config)
    return [dict(job,backbone='squeezenet1_1',run_id=job['run_id'].replace('lpspecnet__','squeezenet1_1__',1))
            for job in f.study_jobs(lp_config(config))]


def protocol_details(config):
    details = f.protocol_details(lp_config(config))
    details.update(model='scratch SqueezeNet 1.1; native Fire blocks, dropout and head; one-channel stem; circular padding and BlurPool',
        budget='exactly four NEW SqueezeNet fits; 28 frozen controls complete two backbones x two inputs x two component settings x four folds',
        primary_endpoint='paired native balanced accuracy: LP-SpecNet minus SqueezeNet on Fourier log-polar with both components ON',
        secondary_endpoint='worst additional rotation and consistency; per-backbone package/representation contrasts; no test-selected checkpoint',
        initialization='matched learned parameters within each backbone and seed; same independent loader seed; unlike backbones do not share initial tensors',
        circular_padding='existing padded operators wrap only the angular axis; unpadded SqueezeNet stem/max-pools remain unpadded',
        reference_studies=list(REFERENCES),
        limitations=details['limitations']+'; fixed shared recipe, not separately tuned optima; native BN/dropout/topology differ across backbones; equal inputs/budget, not exact parameter count')
    return details


def references(results_parent, manifest, config, smoke):
    from lpspecnet.matched_analysis import load_study
    controls, identities = [], {}
    for study in REFERENCES:
        protocol, original_manifest, runs = load_study(Path(results_parent)/study)
        reps = list(r.REPRESENTATIONS) if study in (SQ_BARE,f.BARE) else (['spatial_linearpolar'] if study==f.ENHANCED else ['fourier_logpolar'])
        if (protocol['config']!=dict(config,experiment=study,representations=reps)
                or protocol['synthetic_smoke']!=smoke or protocol['augmentation']!='none' or original_manifest!=manifest):
            raise ValueError(f'Reference settings/datasets differ: {study}')
        identities[study] = reference_identity(protocol,runs)
        controls.extend(x for x in runs if f.cell(x)[0] in f.REPS)
    expected = {(backbone,rep,on,fold) for backbone in BACKBONES for rep,on in f.CELLS for fold in config['folds']
                if (backbone,rep,on)!=('squeezenet1_1','fourier_logpolar',True)}
    actual = {(x['job']['backbone'],*f.cell(x),x['job']['fold']) for x in controls}
    if len(controls)!=28 or actual!=expected:
        raise ValueError('Expected exactly seven complete four-fold reference cells.')
    runtime = {key:controls[0]['metadata']['runtime'][key] for key in RUNTIME_KEYS}
    initializations = {}
    for run in controls:
        job=run['job'];meta=run['metadata']
        if job['circular']!=job['blurpool']:
            raise ValueError('Reference must have both components ON or both OFF.')
        init={key:meta[key] for key in ('initial_parameters_sha256','parameters')}
        if initializations.setdefault(job['backbone'],init)!=init:
            raise ValueError('Reference learned initialization/parameter count differs within a backbone.')
        if any(meta['runtime'][key]!=value for key,value in runtime.items()):
            raise ValueError('Reference training software/device settings differ.')
    return controls,dict(references=identities,runtime=runtime,initializations=initializations)


def prepare_reference(root, manifest, config, smoke):
    import torchvision
    _,contract=references(Path(root)/'results',manifest,config,smoke)
    checks={study:b.compatible_source(Path(root)/'results'/study,allow_polar_alias=study==f.ENHANCED) for study in REFERENCES}
    local=dict(m.runtime(m.torch.device('cpu')),torchvision=torchvision.__version__)
    if any(local[key]!=contract['runtime'][key] for key in RUNTIME_KEYS if key not in {'device','deterministic_algorithms'}):
        raise ValueError('Preparation software differs from references; restore the original environment.')
    print('Frozen 28 completed controls; exactly FOUR new SqueezeNet Fourier log-polar fits.')
    return dict(contract,source_compatibility=checks)


def validate_metadata(protocol, metadata):
    contract=protocol.get('squeezenet_component_references')
    if not contract:raise ValueError('Missing frozen SqueezeNet component-reference contract.')
    job=metadata['job']
    if job['backbone']!='squeezenet1_1' or job['representation']!='fourier_logpolar' or not (job['circular'] and job['blurpool']):
        raise ValueError('Expected SqueezeNet Fourier log-polar with circular padding AND BlurPool.')
    if any(metadata[key]!=value for key,value in contract['initializations']['squeezenet1_1'].items()):
        raise ValueError('New/reference learned initialization or parameter count differs.')
    if any(metadata['runtime'][key]!=value for key,value in contract['runtime'].items()):
        raise ValueError('New/reference training software/device settings differ.')


def comparison_runs(results, protocol, manifest, runs):
    controls,current=references(Path(results).parent,manifest,protocol['config'],protocol['synthetic_smoke'])
    frozen=protocol.get('squeezenet_component_references',{})
    if any(frozen.get(key)!=value for key,value in current.items()):
        raise ValueError('References no longer match the frozen SqueezeNet contract.')
    for run in runs:validate_metadata(protocol,run['metadata'])
    return controls+runs


def backbone_differences(metrics, folds):
    indexed={(x['backbone'],x['representation'],x['components_on'],x['fold']):x for x in metrics}
    rows=[]
    for rep,on in f.CELLS:
        for fold in folds:
            lp,sq=[indexed[backbone,rep,on,fold] for backbone in BACKBONES]
            rows.append(dict(representation=rep,components_on=on,fold=fold,
                             primary=(rep,on)==('fourier_logpolar',True),
                             **{key+'_LP_minus_SQ_pp':100*(lp[key]-sq[key]) for key in METRICS}))
    return rows


def analyze(results, analysis_id, protocol, manifest, runs):
    from lpspecnet.matched_analysis import csv_file
    import matplotlib.pyplot as plt
    combined=comparison_runs(results,protocol,manifest,runs)
    destination=Path(results)/'analysis'/analysis_id
    if destination.exists():raise FileExistsError('Analysis exists; choose a new ID.')
    figures=destination/'figures';figures.mkdir(parents=True)
    folds=protocol['config']['folds']
    indexed={(x['job']['backbone'],*f.cell(x),x['job']['fold']):x for x in combined}
    metrics,convergence,curves,aggregate=[],[],[],[]
    for run in combined:
        rep,on=f.cell(run);job=run['job'];data=run['suites']['physical']
        identity=dict(study=run['metadata']['protocol']['study'],run_id=job['run_id'],backbone=job['backbone'],
                      representation=rep,components_on=on,fold=job['fold'],seed=job['seed'],
                      reused_control=run['metadata']['protocol']['study']!=protocol['study'])
        metrics.append(dict(identity,native=float(data['balanced'][0]),worst_rotation=float(data['balanced'].min()),
                            mean_rotation=float(data['balanced'].mean()),parameters=run['metadata']['parameters'],gpu=run['metadata']['runtime']['gpu']))
        convergence.append(dict(identity,**convergence_metrics(run['history'])))
        for i,condition in enumerate(data['conditions']):
            curves.append(dict(identity,**condition,balanced_accuracy=float(data['balanced'][i]),prediction_consistency=float(data['consistency'][i])))
    paired=[]
    for backbone in BACKBONES:
        selected=[x for x in metrics if x['backbone']==backbone]
        paired.extend(dict(backbone=backbone,**row) for row in f.paired_differences(selected,folds))
        for rep,on in f.CELLS:
            for key in METRICS:
                values=[x[key] for x in selected if (x['representation'],x['components_on'])==(rep,on)]
                aggregate.append(dict(backbone=backbone,representation=rep,components_on=on,metric=key,
                                      mean=float(np.mean(values)),descriptive_sd=float(np.std(values,ddof=1)),n_folds=len(values)))
    differences=backbone_differences(metrics,folds)
    for name,rows in [('per_run_metrics',metrics),('aggregate_metrics',aggregate),('convergence',convergence),
                      ('transformation_metrics',curves),('component_differences',paired),('backbone_differences',differences)]:
        csv_file(destination/f'{name}.csv',rows)
    lookup={(x['backbone'],x['representation'],x['components_on'],x['metric']):x for x in aggregate}

    def save(fig,name):
        title='SYNTHETIC SMOKE — NOT RESEARCH RESULTS' if protocol['synthetic_smoke'] else 'KTH · LP-SpecNet vs SqueezeNet · no augmentation'
        fig.suptitle(title)
        fig.text(.5,.012,'SP: spatial ordinary polar · FLP: Fourier log-polar · ON/OFF: circular padding AND BlurPool',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.035,1,.95),h_pad=2.5)
        for suffix in ('png','pdf'):fig.savefig(figures/f'{name}.{suffix}',dpi=160)
        plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,key in zip(axes,METRICS[:2]):
        for i,(backbone,label) in enumerate(BACKBONES.items()):
            rows=[lookup[backbone,rep,on,key] for rep,on in f.CELLS]
            ax.bar(np.arange(4)+(i-.5)*.36,[100*x['mean'] for x in rows],width=.36,
                   yerr=[100*x['descriptive_sd'] for x in rows],capsize=3,label=label)
        ax.set_xticks(range(4),list(f.CELLS.values()),rotation=15,ha='right')
        ax.set(title=key.replace('_',' '),ylabel='Balanced accuracy (%)',ylim=(0,105));ax.grid(axis='y',alpha=.2);ax.legend()
    save(fig,'accuracy_comparison')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,key in zip(axes,METRICS[:2]):
        for backbone,label in BACKBONES.items():
            values=[next(x[key] for x in metrics if (x['backbone'],x['representation'],x['components_on'],x['fold'])==(backbone,'fourier_logpolar',True,fold)) for fold in folds]
            ax.plot(range(4),np.array(values)*100,'o-',label=label)
        ax.set_xticks(range(4),[fold.upper() for fold in folds]);ax.set(title='FLP both ON · '+key.replace('_',' '),ylabel='Balanced accuracy (%)',xlabel='Held-out specimen fold',ylim=(0,101));ax.legend();ax.grid(alpha=.2)
    save(fig,'primary_fold_accuracy')
    for key in ('balanced','consistency'):
        fig,axes=plt.subplots(2,2,figsize=(12,9))
        for ax,(rep,on) in zip(axes.flat,f.CELLS):
            for backbone,label in BACKBONES.items():
                values=np.array([indexed[backbone,rep,on,fold]['suites']['physical'][key] for fold in folds])*100
                xs=protocol['config']['rotation_degrees']
                ax.plot(xs,values.mean(0),label=label);ax.fill_between(xs,values.min(0),values.max(0),alpha=.1)
            ax.set(title=f.CELLS[rep,on],xlabel='Additional synthetic image rotation (degrees)',ylabel='Balanced accuracy (%)' if key=='balanced' else 'Prediction consistency (%)',ylim=(0,101));ax.legend(fontsize=8);ax.grid(alpha=.2)
        save(fig,'rotation_'+key)
    for mode in ('train','eval_train'):
        for metric in ('loss','accuracy'):
            fig,axes=plt.subplots(2,4,figsize=(19,9))
            for row,(backbone,label) in enumerate(BACKBONES.items()):
                for ax,(rep,on) in zip(axes[row],f.CELLS):
                    for fold in folds:
                        history=indexed[backbone,rep,on,fold]['history']
                        ax.plot([int(h['epoch']) for h in history],[float(h[f'{mode}_{metric}'])*(100 if metric=='accuracy' else 1) for h in history],label=f'Fold {fold.upper()}')
                    ax.set(title=label+'\n'+f.CELLS[rep,on],xlabel='Epoch',ylabel=('Clean train (eval mode)' if mode=='eval_train' else 'Train (training mode)')+' '+('accuracy (%)' if metric=='accuracy' else 'loss'));ax.legend(fontsize=7);ax.grid(alpha=.2)
            save(fig,f'{mode}_{metric}')
    lines=[f'# {protocol["study"]}', '', 'Four new SqueezeNet fits + 28 frozen controls; all 32 runs use the same 224-pixel, 300-epoch, no-augmentation recipe.',
           'Primary: LP-SpecNet minus SqueezeNet native balanced accuracy on Fourier log-polar with both components ON.', '',
           '| Input/component cell | LP native (%) | SQ native (%) | LP worst rotation (%) | SQ worst rotation (%) |', '|---|---:|---:|---:|---:|']
    for rep,on in f.CELLS:
        values=[100*lookup[bb,rep,on,key]['mean'] for key in METRICS[:2] for bb in BACKBONES]
        lines.append('| '+f.CELLS[rep,on]+' | '+' | '.join(f'{value:.2f}' for value in values)+' |')
    flags=[x['study']+'/'+x['run_id'] for x in convergence if x['review_needed']]
    lines+=['',f'Convergence flags: {len(flags)}/32 including reused controls. Review convergence.csv and four learning-curve figures; no automatic extensions.',
            'Worst rotation is the minimum across conditions per run, then averaged. Bars show descriptive fold SD; rotation bands show fold ranges, not confidence intervals.',
            'backbone_differences.csv contains all foldwise LP-minus-SQ differences; component_differences.csv contains within-backbone input contrasts and component-package interactions.',
            'SP = spatial ordinary polar; FLP = Fourier log-polar. ON/OFF switches circular padding and BlurPool together, including stem BlurPool.',
            'Same input/training opportunity, not identical architecture, parameter count or independently tuned optima. Four overlapping folds, one seed, exploratory follow-up; no latency or universal superiority claim.',
            'No training augmentation. Fixed final checkpoints; no per-epoch test curves. Stop at four new fits regardless of outcome.']
    if protocol['synthetic_smoke']:lines.insert(1,'SYNTHETIC SMOKE — NOT RESEARCH RESULTS')
    (destination/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    m.write_json(destination/'analysis_manifest.json',dict(created_at=m.now(),protocol_sha256=m.digest(m.canonical(protocol)),
        references=protocol['squeezenet_component_references']['references'],source_manifest=m.source_manifest(),
        inputs={x['metadata']['protocol']['study']+'/'+x['job']['run_id']:x['completion_sha256'] for x in combined},convergence_review_runs=flags))
    print('Saved:',destination)
    return destination
