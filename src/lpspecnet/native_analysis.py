"""Paired native-color representation comparisons, convergence and rotation figures."""
from pathlib import Path
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt
from lpspecnet import matched as m, native_representations as n
from lpspecnet.matched_analysis import csv_file
from lpspecnet.representation_comparison import LABELS, SHORT
from lpspecnet.squeezenet_ablation import convergence_metrics


def analyze(results, analysis_id, protocol, manifest, runs, *, output_dir=None, component_label="components OFF"):
    if protocol["config"].get("experiment") in ("uiuc_polar_components_gray_224_v1", "kth_polar_components_rgb_224_v1", "dtd_polar_components_rgb_224_v1"):
        from lpspecnet.uiuc_components import analyze as analyze_components
        return analyze_components(results, analysis_id, protocol, manifest, runs)
    results = Path(results); m.safe_name(analysis_id); cfg = protocol['config']
    runs = list(runs)
    if protocol['references']:
        controls, identities = n.outex_references(results.parent, manifest, cfg, protocol['synthetic_smoke'])
        if identities != protocol['references']:
            raise ValueError('Outex controls changed after preparation.')
        runs += controls
    destination = Path(output_dir) if output_dir is not None else results/'analysis'/analysis_id
    if destination.exists(): raise FileExistsError('Analysis exists; choose a new analysis ID.')
    figures = destination/'figures'; figures.mkdir(parents=True)
    metrics, convergence, curves, confusion = [], [], [], []
    indexed = {}
    for run in runs:
        job = run['job']; reused = run['metadata']['protocol']['study'] != protocol['study']
        group = str(job['seed']) if cfg['dataset'] in ('outex','eurosat','cifar10','ucmerced','1200tex','aid') else job['partition']
        identity = dict(study=run['metadata']['protocol']['study'], run_id=job['run_id'], dataset=cfg['dataset'],
                        color_mode=cfg['color_mode'], backbone=job['backbone'], representation=job['representation'],
                        group=group, seed=job['seed'], reused_control=reused)
        indexed[job['backbone'], job['representation'], group] = run
        data = run['suites']['physical']; official = run['suites'].get('official', data)
        metrics.append(dict(identity, native=float(data['balanced'][0]), worst_rotation=float(data['balanced'].min()),
                            mean_rotation=float(data['balanced'].mean()), official_native=float(official['balanced'][0]),
                            parameters=run['metadata']['parameters'], gpu=run['metadata']['runtime']['gpu']))
        convergence.append(dict(identity, **convergence_metrics(run['history'])))
        for i, condition in enumerate(data['conditions']):
            curves.append(dict(identity, **condition, balanced_accuracy=float(data['balanced'][i]),
                               prediction_consistency=float(data['consistency'][i]), official_balanced_accuracy=float(official['balanced'][i])))
        labels = data.get('labels')
        if labels is None:
            labels = np.array([r['label'] for r in manifest['legacy_manifest']['records'] if r['split'] == 'test'])
        counts = np.zeros((len(manifest['classes']),)*2, dtype=int)
        np.add.at(counts, (labels, data['predicted'][0]), 1)
        for c, name in enumerate(manifest['classes']):
            for p, count in enumerate(counts[c]):
                if count:
                    confusion.append(dict(study=identity['study'], run_id=job['run_id'], true_class=name,
                                          predicted_class=manifest['classes'][p], count=int(count)))
    backbones = list(dict.fromkeys(x['backbone'] for x in metrics))
    backbones.sort(key=['lpspecnet','squeezenet1_1','resnet18'].index)
    groups = sorted(set(x['group'] for x in metrics))
    all_reps = cfg['representations']
    reps = [rep for rep in all_reps if any(x['representation'] == rep for x in metrics)]
    aggregate = []
    for backbone in backbones:
        for rep in reps:
            selected = [x for x in metrics if (x['backbone'], x['representation']) == (backbone, rep)]
            for metric in ('native','worst_rotation','mean_rotation','official_native'):
                values = [x[metric] for x in selected]
                aggregate.append(dict(dataset=cfg['dataset'], color_mode=cfg['color_mode'], backbone=backbone,
                                      representation=rep, metric=metric, mean=float(np.mean(values)),
                                      descriptive_sd=float(np.std(values, ddof=1)) if len(values)>1 else 0., n_groups=len(values)))
    by = {(x['backbone'], x['representation'], x['group']):x for x in metrics}
    sc, sp, slp, fc, fp, flp = all_reps
    contrasts = [(rep, sc, 'versus_SC') for rep in reps if rep != sc] + [
        (all_reps[i+3], all_reps[i], 'Fourier_minus_spatial') for i in range(3)] + [
        (sp, sc, 'ordinary_minus_Cartesian'), (fp, fc, 'ordinary_minus_Cartesian'),
        (slp, sp, 'log_minus_ordinary'), (flp, fp, 'log_minus_ordinary')]
    contrasts = [(a,b,name) for a,b,name in contrasts if a in reps and b in reps]
    paired = []
    for backbone in backbones:
        for left, right, name in contrasts:
            for g in groups:
                a,b = by[backbone,left,g],by[backbone,right,g]
                paired.append(dict(backbone=backbone, group=g, contrast=name, left=left, right=right,
                                   **{k+'_pp':100*(a[k]-b[k]) for k in ('native','worst_rotation','mean_rotation')}))
    model_pairs = []
    for a,b in combinations(backbones,2):
        for rep in reps:
            for g in groups:
                model_pairs.append(dict(left=a, right=b, representation=rep, group=g,
                    **{k+'_pp':100*(by[a,rep,g][k]-by[b,rep,g][k]) for k in ('native','worst_rotation','mean_rotation')}))
    for name, rows in [('per_run_metrics',metrics),('aggregate_metrics',aggregate),('convergence',convergence),
                       ('transformation_metrics',curves),('paired_representation_differences',paired),
                       ('paired_backbone_differences',model_pairs),('native_confusion_counts',confusion)]:
        if rows: csv_file(destination/f'{name}.csv', rows)
    def save(fig, name, backbone=None):
        title = ('SYNTHETIC SMOKE — ' if protocol['synthetic_smoke'] else '')+f"{cfg['dataset'].upper()} · {cfg['color_mode']} · no augmentation · {component_label}"
        if backbone is not None: title += " · "+backbone
        fig.suptitle(title); fig.tight_layout(rect=(0,0,1,.95))
        path = figures/name; path.parent.mkdir(parents=True,exist_ok=True)
        for suffix in ('png','pdf'): fig.savefig(path.with_suffix('.'+suffix),dpi=150)
        plt.close(fig)
    lookup = {(x['backbone'],x['representation'],x['metric']):x for x in aggregate}
    fig,axes = plt.subplots(1,2,figsize=(14,5))
    for ax, key in zip(axes,('native','worst_rotation')):
        for i, backbone in enumerate(backbones):
            rows=[lookup[backbone,rep,key] for rep in reps]
            ax.bar(np.arange(len(reps))+(i-(len(backbones)-1)/2)*.25,[100*r['mean'] for r in rows],width=.25,
                   yerr=[100*r['descriptive_sd'] for r in rows],capsize=2,label=backbone)
        ax.set(xticks=range(len(reps)),xticklabels=[SHORT[r] for r in reps],ylim=(0,101),ylabel='Balanced accuracy (%)',title=key.replace('_',' '))
        ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
    save(fig,'accuracy_comparison')
    for key in ('balanced','consistency'):
        fig,axes=plt.subplots(len(reps)//2,2,figsize=(13,11))
        for ax,rep in zip(axes.flat,reps):
            for backbone in backbones:
                values=np.array([indexed[backbone,rep,g]['suites']['physical'][key] for g in groups])*100
                ax.plot(cfg['rotation_degrees'],values.mean(0),label=backbone)
                ax.fill_between(cfg['rotation_degrees'],values.min(0),values.max(0),alpha=.12)
            ax.set(title=LABELS[rep],xlabel='Additional synthetic image rotation (degrees)',ylim=(0,101),
                   ylabel='Balanced accuracy (%)' if key=='balanced' else 'Prediction consistency (%)')
            ax.legend(fontsize=8);ax.grid(alpha=.2)
        save(fig,'rotation_'+key)
    for backbone in backbones:
        modes=['train','eval_train']+(['val'] if cfg['dataset'] in ('uiuc','dtd','eurosat','cifar10','ucmerced','1200tex','aid') else [])
        for mode in modes:
            for metric in ('loss','accuracy'):
                fig,axes=plt.subplots(len(reps)//2,2,figsize=(13,11))
                key='val_balanced_accuracy' if mode=='val' and metric=='accuracy' else f'{mode}_{metric}'
                for ax,rep in zip(axes.flat,reps):
                    for g in groups:
                        history=indexed[backbone,rep,g]['history']
                        ax.plot([int(h['epoch']) for h in history],[float(h[key])*(100 if metric=='accuracy' else 1) for h in history],label=g,alpha=.75)
                    label={'train':'Training mode','eval_train':'Clean training (eval mode)','val':'Validation (diagnostic only)'}[mode]
                    ax.set(title=LABELS[rep],xlabel='Epoch',ylabel=label+'\n'+('balanced ' if mode=='val' and metric=='accuracy' else '')+metric+(' (%)' if metric=='accuracy' else ''))
                    ax.legend(fontsize=6,ncol=5);ax.grid(alpha=.2)
                save(fig,f'convergence/{backbone}__{mode}_{metric}',backbone)
    flags=[x['run_id'] for x in convergence if x['review_needed']]
    lines=[f"# {protocol['study']}",'',f"{len(runs)} fits including reused controls; {cfg['color_mode']}; fixed epoch {cfg['epochs']}; no augmentation; {component_label}.",
           '', '| Backbone | Representation | Native (%) | Worst rotation (%) | Mean rotation (%) | Official native (%) |', '|---|---|---:|---:|---:|---:|']
    for backbone in backbones:
        for rep in reps:
            values=[100*lookup[backbone,rep,k]['mean'] for k in ('native','worst_rotation','mean_rotation','official_native')]
            lines.append(f"| {backbone} | {SHORT[rep]} | "+' | '.join(f'{v:.2f}' for v in values)+' |')
    lines += ['',f'Convergence review flags: {len(flags)}/{len(runs)}. Flags do not trigger extensions or checkpoint selection.',
              'Primary uses the frozen scoring mask. The full-split score includes every test image.',
              'Worst rotation is the minimum of 13 conditions per run, then averaged across groups. Bars show descriptive group SD; rotation bands show group ranges, not confidence intervals.',
              'Seeds within a fixed partition reuse the same held-out examples. Validation curves are diagnostics only.',
              'All three backbones use a common fixed recipe, not independently tuned optima. No test-selected ranking changes, automatic extra fits or latency claims.']
    (destination/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    m.write_json(destination/'analysis_manifest.json',dict(created_at=m.now(),protocol_sha256=m.digest(m.canonical(protocol)),
                 references=protocol['references'],inputs={r['metadata']['protocol']['study']+'/'+r['job']['run_id']:r['completion_sha256'] for r in runs},
                 convergence_review_runs=flags,source_manifest=m.source_manifest()))
    print('Saved:',destination)
    return destination
