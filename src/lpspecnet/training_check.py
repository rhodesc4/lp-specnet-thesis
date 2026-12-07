"""Twelve-fit training check: six validation-only pilots, six selected final fits."""
from __future__ import annotations
import argparse
import fcntl
from pathlib import Path
import numpy as np
import torch
from lpspecnet import matched as m
from lpspecnet.squeezenet_ablation import BACKBONES, convergence_metrics

EXPERIMENT = "outex_training_check_v1"


def validate_config(config):
    expected={"experiment":EXPERIMENT,"dataset":"outex_tc10_r","representations":["spatial_linearpolar"],
              "image_size":224,"seeds":[42,43,44],"learning_rates":[.0001,.0003,.001],"validation_seed":2026}
    for key,value in expected.items():
        if config.get(key)!=value:raise ValueError(f"Training check requires {key}={value}.")


def validate_protocol(config, smoke=False):
    m.validate_config(config)
    if not smoke and config!=m.read_json(m.REPO/'configs/matched_outex_training_check.json'):
        raise ValueError("Use the registered 300-epoch, 12-fit training-check config without edits.")


def study_jobs(config):
    validate_config(config);jobs=[]
    for phase in ('pilot','final'):
        for backbone in BACKBONES:
            for value in (config['learning_rates'] if phase=='pilot' else config['seeds']):
                seed=42 if phase=='pilot' else value
                lr=value if phase=='pilot' else None
                run_id=f'{phase}__{backbone}__circ-1__bp-0__' + (f'lr-{lr:.0e}' if phase=='pilot' else f'seed-{seed:010d}')
                jobs.append(dict(index=len(jobs),run_id=run_id,phase=phase,backbone=backbone,seed=seed,
                                 representation='spatial_linearpolar',blurpool=False,circular=True,
                                 learning_rate=lr,validation_seed=config['validation_seed']))
    return jobs


def pilot_manifest(manifest, seed):
    """Use only official training patches, 16/4 per class for production TC10."""
    rng=np.random.default_rng(seed);validation=set()
    for label in range(len(manifest['classes'])):
        records=sorted((r for r in manifest['records'] if r['split']=='train' and r['label']==label),key=lambda r:r['id'])
        if len(records)<2:raise ValueError('Need training and validation patches in every class.')
        indices=rng.permutation(len(records))[:max(1,len(records)//5)]
        validation.update(records[i]['id'] for i in indices)
    records=[dict(r,split='test' if r['id'] in validation else 'train') for r in manifest['records'] if r['split']=='train']
    hashes={split:{r['sha256'] for r in records if r['split']==split} for split in ('train','test')}
    if hashes['train'] & hashes['test']:raise ValueError('Identical bytes cross pilot train/validation split.')
    return {**manifest,'records':records}


def protocol_details(config):
    from lpspecnet.squeezenet_ablation import protocol_details as base_details
    return {**base_details(config), 'model':'CNN-only LP-SpecNet vs SqueezeNet 1.1; circular only; no BlurPool; 12 fits',
        'blurpool':'disabled in both backbones, including stem',
        'selection':'six pilots: final-epoch validation balanced accuracy descending, then validation CE ascending, then LR ascending; selected LR per backbone; six fresh full-training final fits',
        'validation':'fixed stratified 80/20 split within official training patches (384/96); seed 2026; native validation inputs; no official test predictions in pilots',
        'validation_limit':'patch-level split; no supplied physical-source grouping; not an unseen-specimen validation claim',
        'primary_endpoint':'native held-out balanced accuracy of six final fits, LP-SpecNet minus SqueezeNet paired by seed',
        'limits':'exploratory Outex follow-up; circular-only choice informed by prior results; one tuning seed and three LRs per backbone; no guarantee of optimal training',
        'budget':'six 300-epoch pilots, then six 300-epoch fresh final fits; no extensions or extra seeds'}


def evaluate_validation(model, data_root, manifest, config, device, destination):
    model.eval();destination.mkdir(parents=True,exist_ok=True)
    records=[r for r in manifest['records'] if r['split']=='test']
    arrays=np.stack([m.represent(im,'spatial_linearpolar') for im in m.load_images(data_root,records,config['image_size'])])
    logits=m.predict(model,arrays,device,config['batch_size']);labels=np.array([r['label'] for r in records])
    loss=float(torch.nn.functional.cross_entropy(torch.from_numpy(logits),torch.from_numpy(labels)))
    balanced=float(np.mean([(logits.argmax(1)[labels==c]==c).mean() for c in range(len(manifest['classes']))]))
    np.savez_compressed(destination/'validation.npz',logits=logits[None],labels=labels,
                        source_ids=np.array([r['id'] for r in records]),native_angles=np.array([r['acquisition_angle'] for r in records]))
    m.write_json(destination/'validation_conditions.json',[{'identity':True}])
    m.write_json(destination/'metrics.json',{'validation_balanced_accuracy':balanced,'validation_loss':loss,'official_test_evaluated':False})


def selection_from_runs(protocol, pilots):
    if len(pilots)!=6 or any(r['job']['phase']!='pilot' for r in pilots):raise ValueError('Selection requires exactly six completed pilots.')
    candidates=[]
    for r in pilots:
        data=r['suites']['validation'];last=r['history'][-1]
        candidates.append(dict(backbone=r['job']['backbone'],learning_rate=r['job']['learning_rate'],run_id=r['job']['run_id'],
                               validation_balanced_accuracy=float(data['balanced'][0]),validation_loss=float(last['val_loss'])))
    selected={b:min((r for r in candidates if r['backbone']==b),key=lambda r:(-r['validation_balanced_accuracy'],r['validation_loss'],r['learning_rate']))['learning_rate'] for b in BACKBONES}
    return {'protocol_sha256':m.digest(m.canonical(protocol)),'rule':'final_validation_balanced_accuracy_then_loss_then_lower_lr',
            'selected_learning_rates':selected,'candidates':candidates,
            'pilot_inputs':{r['job']['run_id']:r['completion_sha256'] for r in pilots}}


def validate_runs(results, protocol, manifest, runs, phase):
    split=pilot_manifest(manifest,protocol['config']['validation_seed'])
    if protocol['pilot_split_sha256']!=m.digest(m.canonical(split)):raise ValueError('Pilot split differs from registration.')
    for r in runs:
        job=r['job'];meta=r['metadata'];history=r['history']
        if job['phase']=='pilot':
            if meta['effective_learning_rate']!=job['learning_rate'] or meta['selection_sha256'] is not None:
                raise ValueError('Pilot learning rate/selection mismatch.')
            if any(not np.isfinite(float(h[k])) for h in history for k in ('val_loss','val_accuracy')):
                raise ValueError('Invalid validation history.')
            path=results/job['run_id']/'validation.npz'
            with np.load(path) as a:
                logits=torch.from_numpy(a['logits'][0]);labels=torch.from_numpy(a['labels'])
            loss=float(torch.nn.functional.cross_entropy(logits,labels))
            accuracy=float((logits.argmax(1)==labels).float().mean())
            if not np.isclose(loss,float(history[-1]['val_loss']),rtol=1e-5,atol=1e-7) or not np.isclose(accuracy,float(history[-1]['val_accuracy']),atol=1e-6):
                raise ValueError('Final validation history disagrees with saved predictions.')
        expected_lr=meta['effective_learning_rate']
        expected=[expected_lr*(1+np.cos(np.pi*i/protocol['config']['epochs']))/2 for i in range(len(history))]
        if not np.allclose([float(h['learning_rate']) for h in history],expected,rtol=1e-6,atol=1e-12):
            raise ValueError('Training history does not match the registered cosine schedule.')
    if phase is None:
        selected=m.read_json(results/'provenance/selection.json')
        expected=selection_from_runs(protocol,[r for r in runs if r['job']['phase']=='pilot'])
        if selected!=expected:raise ValueError('Selection differs from validation-only pilot results.')
        sha=m.digest(m.canonical(selected))
        for r in runs:
            if r['job']['phase']=='final' and (r['metadata']['selection_sha256']!=sha or r['metadata']['effective_learning_rate']!=selected['selected_learning_rates'][r['job']['backbone']]):
                raise ValueError('Final fit did not use the frozen selected learning rate.')


def select(root, study):
    from lpspecnet.matched_analysis import load_study
    root=Path(root);m.safe_name(study)
    with (root/'runs'/study/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol,_,pilots=load_study(root/'results'/study,phase='pilot')
        if m.digest(m.canonical(m.source_manifest()))!=protocol['source_sha256']:raise ValueError('Source changed after preparation.')
        selection=selection_from_runs(protocol,pilots)
        paths=[root/'runs'/study/'selection.json',root/'results'/study/'provenance/selection.json']
        for path in paths:
            if path.exists() and m.read_json(path)!=selection:raise ValueError('Existing immutable selection differs.')
        for path in paths:
            if not path.exists():m.write_json(path,selection)
    print('Selected validation-only learning rates:',selection['selected_learning_rates'])
    return selection


def resolve_config(root, study, job, protocol):
    if job['phase']=='pilot':return {**protocol['config'],'learning_rate':job['learning_rate']},None
    from lpspecnet.matched_analysis import load_study
    results=Path(root)/'results'/study
    selection=m.read_json(results/'provenance/selection.json')
    if selection!=m.read_json(Path(root)/'runs'/study/'selection.json'):raise ValueError('Selection provenance differs.')
    _,_,pilots=load_study(results,phase='pilot')
    if selection!=selection_from_runs(protocol,pilots):raise ValueError('Selection has changed or does not match pilots.')
    return {**protocol['config'],'learning_rate':selection['selected_learning_rates'][job['backbone']]},m.digest(m.canonical(selection))


def analyze(results, analysis_id, protocol, manifest, runs):
    from lpspecnet.matched_analysis import csv_file
    import matplotlib.pyplot as plt
    destination=results/'analysis'/analysis_id
    if destination.exists():raise FileExistsError('Analysis exists; choose a new ID.')
    destination.mkdir(parents=True);figures=destination/'figures';figures.mkdir()
    pilots=[r for r in runs if r['job']['phase']=='pilot'];finals=[r for r in runs if r['job']['phase']=='final']
    selection=selection_from_runs(protocol,pilots)
    csv_file(destination/'pilot_selection.csv',selection['candidates'])
    csv_file(destination/'convergence.csv',[{**r['job'],**convergence_metrics(r['history'])} for r in runs])
    metrics=[];curves=[]
    for r in finals:
        data=r['suites']['physical']
        metrics.append({**r['job'],'learning_rate':r['metadata']['effective_learning_rate'],'parameters':r['metadata']['parameters'],
                        'gpu':r['metadata']['runtime']['gpu'],'native':float(data['balanced'][0]),'worst_grid':float(data['balanced'].min())})
        for suite,data in r['suites'].items():
            curves.extend({**r['job'],'suite':suite,'condition':str(c),'balanced_accuracy':float(data['balanced'][i]),'consistency':float(data['consistency'][i])} for i,c in enumerate(data['conditions']))
    csv_file(destination/'final_metrics.csv',metrics);csv_file(destination/'transformation_metrics.csv',curves)
    paired=[]
    for seed in protocol['config']['seeds']:
        values={r['backbone']:r for r in metrics if r['seed']==seed}
        paired.append({'seed':seed,**{key+'_LP_minus_Squeeze_pp':100*(values[BACKBONES[0]][key]-values[BACKBONES[1]][key]) for key in ('native','worst_grid')}})
    csv_file(destination/'paired_differences.csv',paired)
    def save(fig,name):
        if protocol['synthetic_smoke']:fig.suptitle('SYNTHETIC SMOKE — NOT RESEARCH RESULTS',color='darkred')
        fig.tight_layout();fig.savefig(figures/f'{name}.png',dpi=160);fig.savefig(figures/f'{name}.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for row,b in enumerate(BACKBONES):
        for r in pilots:
            if r['job']['backbone']!=b:continue
            for ax,key in zip(axes[row],('val_loss','val_accuracy')):
                ax.plot([int(h['epoch']) for h in r['history']],[float(h[key]) for h in r['history']],label=f"LR {r['job']['learning_rate']:g}")
                ax.set(title=b,xlabel='Epoch',ylabel=key.replace('_',' '));ax.grid(alpha=.2)
        axes[row,0].legend()
    save(fig,'pilot_validation')
    for phase,subset in (('pilot',pilots),('final',finals)):
        for mode in ('train','eval_train'):
            fig,axes=plt.subplots(2,2,figsize=(12,8))
            for row,b in enumerate(BACKBONES):
                for r in subset:
                    if r['job']['backbone']!=b:continue
                    label=f"LR {r['job']['learning_rate']:g}" if phase=='pilot' else f"seed {r['job']['seed']}"
                    for ax,key in zip(axes[row],(mode+'_loss',mode+'_accuracy')):
                        ax.plot([int(h['epoch']) for h in r['history']],[float(h[key]) for h in r['history']],label=label)
                        ax.set(title=b,xlabel='Epoch',ylabel=key.replace('_',' '));ax.grid(alpha=.2)
                axes[row,0].legend()
            save(fig,phase+'_'+mode+'_convergence')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,key in zip(axes,('native','worst_grid')):
        for i,b in enumerate(BACKBONES):
            v=np.array([r[key] for r in metrics if r['backbone']==b])*100
            ax.bar(i,v.mean(),yerr=v.std(ddof=1),capsize=3,alpha=.7);ax.scatter(np.full(len(v),i),v,color='black',s=15)
        ax.set_xticks([0,1],BACKBONES);ax.set(ylabel='Balanced accuracy (%)',title=key.replace('_',' '),ylim=(0,105))
    save(fig,'final_accuracy')
    for suite in ('physical','exact_roll'):
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for b in BACKBONES:
            subset=[r for r in finals if r['job']['backbone']==b];conditions=subset[0]['suites'][suite]['conditions']
            indices=[i for i,c in enumerate(conditions) if suite=='exact_roll' or c['dx']==c['dy']==0]
            xs=[conditions[i]['angle'] if suite=='physical' else conditions[i]['roll_bins']*360/224 for i in indices]
            for ax,key in zip(axes,('balanced','consistency')):
                v=np.array([r['suites'][suite][key][indices] for r in subset])*100
                ax.plot(xs,v.mean(0),label=b);ax.fill_between(xs,v.min(0),v.max(0),alpha=.2)
                ax.set(xlabel='Additional synthetic image rotation (degrees)' if suite=='physical' else 'Exact array shift (degrees)',ylabel='Balanced accuracy (%)' if key=='balanced' else 'Prediction consistency (%)',ylim=(0,101));ax.grid(alpha=.2)
        axes[0].legend();save(fig,suite)
    lines=[f"# {'SYNTHETIC SMOKE — ' if protocol['synthetic_smoke'] else ''}{protocol['study']}",'',
           'Six validation-only pilots and six fresh full-training final fits. Circular padding only; same 224×224 ordinary-polar input. No test-selected LR or epoch.',
           '',f"Selected learning rates: {selection['selected_learning_rates']}",'',
           '| Backbone | Native mean ± seed SD (%) | Worst-grid mean (%) |','|---|---:|---:|']
    for b in BACKBONES:
        native=np.array([r['native'] for r in metrics if r['backbone']==b])*100
        worst=np.array([r['worst_grid'] for r in metrics if r['backbone']==b])*100
        lines.append(f'| {b} | {native.mean():.2f} ± {native.std(ddof=1):.2f} | {worst.mean():.2f} |')
    lines += ['',f"Mean native LP-SpecNet minus SqueezeNet: {np.mean([r['native_LP_minus_Squeeze_pp'] for r in paired]):+.2f} percentage points.",
              '', 'Inspect convergence.csv and pilot/final learning curves. A relative decline in an already tiny loss is not a failed fit. No automatic budget extension.',
              '', 'The validation split consists of official training patches at native angle zero; source-specimen groups are unavailable. Selection is exploratory, uses one pilot seed, and is not a generalization guarantee. Three final seeds describe training variability, not independent datasets.',
              '', 'GPU allocation is recorded in final_metrics.csv. Training times are not inference measurements. The original 24-fit study remains unchanged.']
    (destination/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    m.write_json(destination/'analysis_manifest.json',{'created_at':m.now(),'protocol_sha256':m.digest(m.canonical(protocol)),
        'selection_sha256':m.digest(m.canonical(selection)),'inputs':{r['job']['run_id']:r['completion_sha256'] for r in runs},'source_manifest':m.source_manifest()})
    print('Saved training-check analysis:',destination)
    return destination


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['select'])
    p.add_argument('--root',type=Path,default=m.REPO);p.add_argument('--study',required=True,type=m.safe_name)
    a=p.parse_args();select(a.root,a.study)


if __name__=='__main__':main()
