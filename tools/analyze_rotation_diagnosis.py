"""Validate compact rotation diagnostics and save descriptive plots; no fitting."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from diagnose_rotation import ANGLES, STAGES


def load(results, diagnosis_id):
    protocol=json.loads((results/'provenance/protocol.json').read_text())
    jobs=json.loads((results/'provenance/jobs.json').read_text())
    jobs=[j for j in jobs if j['representation'] in ('spatial_logpolar','fourier_logpolar')]
    data=[];identities=None;source_hashes=None
    nclasses=len(json.loads((results/'provenance/manifest.json').read_text())['classes'])
    protocol_sha=hashlib.sha256(json.dumps(protocol,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    for job in jobs:
        directory=results/'diagnostics'/diagnosis_id/job['run_id']
        complete=json.loads((directory/'complete.json').read_text())
        required={'heldout.npz','synthetic.npz','metadata.json','diagnose_rotation.py','evaluate_training_checkpoints.py'}
        if set(complete['artifacts'])!=required:raise ValueError('Incomplete diagnostic artifact list')
        for name,sha in complete['artifacts'].items():
            if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=sha:raise ValueError(f'Checksum mismatch: {directory/name}')
        scripts={name:complete['artifacts'][name] for name in required if name.endswith('.py')}
        if source_hashes is not None and source_hashes!=scripts:raise ValueError('Mixed diagnostic code')
        source_hashes=scripts
        meta=json.loads((directory/'metadata.json').read_text())
        original=json.loads((results/job['run_id']/'metadata.json').read_text())
        if (meta['job']!=job or meta['protocol_sha256']!=protocol_sha or
            meta['checkpoint_sha256']!=original['checkpoint_sha256'] or meta['manifest_sha256']!=protocol['manifest_sha256'] or
            meta['source_sha256']!=protocol['source_sha256'] or meta['angles']!=ANGLES or meta['stages']!=STAGES):
            raise ValueError('Diagnostic provenance mismatch')
        suites={}
        for suite in ('heldout','synthetic'):
            with np.load(directory/f'{suite}.npz',allow_pickle=False) as archive:arrays={k:archive[k] for k in archive.files}
            np.testing.assert_array_equal(arrays['angles'],ANGLES);np.testing.assert_array_equal(arrays['stages'],STAGES)
            n=len(arrays['baseline_prediction'])
            for key,value in arrays.items():
                if value.dtype.kind in 'fiu' and not np.isfinite(value).all():raise ValueError('Nonfinite diagnostics')
                if key.endswith(('_rms','_relative_l2')) and value.shape!=(len(ANGLES),n,len(STAGES)):
                    raise ValueError('Invalid stage dimensions')
                if key.endswith('_tv'):
                    if value.shape!=(len(ANGLES),n) or (value<0).any() or (value>1+1e-6).any():raise ValueError('Invalid TV')
                if key.endswith('_prediction'):
                    expected=(n,) if key=='baseline_prediction' else (len(ANGLES),n)
                    if value.shape!=expected or value.dtype.kind not in 'iu' or (value>=nclasses).any() or (value<0).any():raise ValueError('Invalid predictions')
            if suite=='heldout':
                manifest=json.loads((results/'provenance/manifest.json').read_text())
                records=[r for r in manifest['records'] if r['split']=='test']
                np.testing.assert_array_equal(arrays['source_ids'],[r['id'] for r in records])
                np.testing.assert_array_equal(arrays['labels'],[r['label'] for r in records])
                if identities is not None:np.testing.assert_array_equal(arrays['source_ids'],identities)
                identities=arrays['source_ids']
            elif n!=12:raise ValueError('Unexpected synthetic count')
            np.testing.assert_allclose(arrays['physical_vs_roll_rms'][0],0,atol=1e-6)
            suites[suite]=arrays
        data.append({'job':job,**suites,'complete_sha256':hashlib.sha256((directory/'complete.json').read_bytes()).hexdigest()})
    if not data:raise ValueError('No LP jobs')
    return data


def analyze(results, diagnosis_id, analysis_id):
    data=load(results,diagnosis_id)
    destination=results/'diagnostics'/diagnosis_id/'analysis'/analysis_id
    destination.mkdir(parents=True,exist_ok=False);(destination/'figures').mkdir()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    reps=['spatial_logpolar','fourier_logpolar'];colors=['#d16b2c','#176d88']
    labels=['Spatial LP','Fourier LP'];rows=[]
    for item in data:
        job=item['job']
        for suite in ('heldout','synthetic'):
            a=item[suite]
            for i,angle in enumerate(ANGLES):
                for key in ('physical_vs_roll_rms','physical_vs_roll_relative_l2')+(
                    ('rendered_vs_roll_rms','rendered_vs_roll_relative_l2','physical_vs_rendered_rms','physical_vs_rendered_relative_l2') if suite=='synthetic' else ()):
                    for j,stage in enumerate(STAGES):
                        v=a[key][i,:,j]
                        rows.append(dict(representation=job['representation'],seed=job['seed'],suite=suite,angle=angle,
                                         metric=key,stage=stage,mean=float(v.mean()),median=float(np.median(v))))
    with (destination/'stage_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    accuracy=[]
    for item in data:
        a=item['heldout']
        for i,angle in enumerate(ANGLES):
            for kind in ('physical','roll'):
                pred=a[f'{kind}_prediction'][i]
                for label in np.unique(a['labels']):
                    correct=(pred[a['labels']==label]==label).mean()
                    accuracy.append(dict(representation=item['job']['representation'],seed=item['job']['seed'],angle=angle,
                                         condition=kind,label=int(label),accuracy=float(correct)))
    with (destination/'class_accuracy.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(accuracy[0]));writer.writeheader();writer.writerows(accuracy)
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(destination/'figures'/f'{name}.{ext}',dpi=160)
        plt.close(fig)
    def curve(ax,values,label,color,style='-'):
        values=np.asarray(values);ax.plot(ANGLES,values.mean(0),style,label=label,color=color)
        ax.fill_between(ANGLES,values.min(0),values.max(0),alpha=.1,color=color)
        ax.set_xlabel('Additional rotation (degrees)');ax.set_xticks(ANGLES);ax.grid(alpha=.2)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for rep,color,label in zip(reps,colors,labels):
        subset=[r for r in data if r['job']['representation']==rep]
        for kind,ax in zip(('physical','roll'),axes):
            values=[]
            for r in subset:
                a=r['heldout'];values.append(np.mean([(a[f'{kind}_prediction'][:,a['labels']==c]==c).mean(1) for c in np.unique(a['labels'])],axis=0)*100)
            curve(ax,values,label,color);ax.set_title('Physical image rotation' if kind=='physical' else 'Exact LP array roll')
            ax.set_ylabel('Balanced accuracy (%)');ax.set_ylim(0,100)
    axes[0].legend();save(fig,'heldout_accuracy')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for rep,color,label in zip(reps,colors,labels):
        subset=[r for r in data if r['job']['representation']==rep]
        for key,ax in zip(('physical_vs_base_tv','roll_vs_base_tv'),axes):
            curve(ax,[r['heldout'][key].mean(1) for r in subset],label,color)
            ax.set_ylabel('Mean probability total variation');ax.set_ylim(0,1)
    axes[0].set_title('Physical rotation vs native');axes[1].set_title('Exact roll vs native')
    axes[0].legend();save(fig,'prediction_discrepancy')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,key in zip(axes,('physical_vs_roll_relative_l2','physical_vs_roll_rms')):
        for rep,color,label in zip(reps,colors,labels):
            subset=[r for r in data if r['job']['representation']==rep]
            for angle,style in ((45,'-'),(90,'--')):
                values=np.mean([r['heldout'][key][ANGLES.index(angle)].mean(0) for r in subset],axis=0)
                ax.plot(STAGES,values,style,label=f'{label}, {angle}°',color=color)
        ax.set_ylabel('Mean relative L2' if key.endswith('l2') else 'Mean RMS difference')
        ax.set_title('Physical vs exact-roll path, same orientation');ax.tick_params(axis='x',rotation=35);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);save(fig,'stage_discrepancy')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for rep,color,label,ax in zip(reps,colors,labels,axes):
        subset=[r for r in data if r['job']['representation']==rep]
        for key,style,title in [('physical_vs_roll_relative_l2','-','Warp vs LP roll'),('rendered_vs_roll_relative_l2','--','Fresh render vs LP roll'),('physical_vs_rendered_relative_l2',':','Warp vs fresh render')]:
            curve(ax,[r['synthetic'][key][:,:,0].mean(1) for r in subset],title,color,style)
        ax.set_title(label+' — synthetic inputs');ax.set_ylabel('Mean input relative L2');ax.legend(fontsize=8)
    save(fig,'synthetic_representation')
    a=data[0]['synthetic'];fig,axes=plt.subplots(1,2,figsize=(11,4))
    for frequency,start,color in [(4,0,'#176d88'),(12,4,'#d16b2c'),(32,8,'#73558c')]:
        for key,ax in zip(('image_interior_rmse','image_border_rmse'),axes):
            ax.plot(ANGLES,a[key][:,start:start+4].mean(1),label=f'{frequency} cycles / width',color=color)
            ax.set(xlabel='Rotation (degrees)',ylabel='Image RMSE (0–255 units)');ax.set_xticks(ANGLES);ax.grid(alpha=.2)
    axes[0].set_title('Warp vs fresh render: valid interior');axes[1].set_title('Warp vs fresh render: border-affected pixels')
    axes[0].legend(fontsize=8);save(fig,'synthetic_resampling')
    (destination/'SUMMARY.md').write_text(
        '# Bounded rotation diagnosis\n\n'
        f'Validated {len(data)} checkpoint diagnostics. No models were trained.\n\n'
        'Angles: 0, 45, 90, 135, 180 degrees; translations fixed at zero. All held-out source IDs are paired. '
        'Physical predictions were required to reproduce the registered study at these angles.\n\n'
        'Stage distances compare physical and exact-roll inputs propagated through the same model, at the same orientation. '
        'They are not a claim of exact layerwise equivariance. RMS values have different units/scales across layers; '
        'relative L2 uses the reference RMS with a 1e-12 floor. Neither curve alone measures causal amplification.\n\n'
        'Synthetic inputs are 12 fixed continuous two-frequency gratings, not Outex classes. '
        'Fresh rendering removes image-warp interpolation and reflected border filling, but retains finite crops, FFT sampling, '
        'LP interpolation and possible aliasing. Synthetic classifier predictions are not accuracy evidence. '
        'Border RMSE is zero by convention where no border-affected pixels exist.\n\n'
        'Bands show seed ranges, not confidence intervals. Image/angle/seed repetitions are not independent datasets. '
        'Class accuracy and per-source diagnostics are preserved for paired inspection; no new significance claim is generated.\n\n'
        'Decision: inspect whether the input discrepancy is already large, whether it changes through the network, '
        'and whether fresh rendering reduces it. Use this to narrow the mechanism claim; do not automatically launch training.\n')
    (destination/'analysis_manifest.json').write_text(json.dumps({'inputs':{r['job']['run_id']:r['complete_sha256'] for r in data},
             'analyzer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
    print(f'Saved diagnosis plots and tables: {destination}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True)
    p.add_argument('--diagnosis-id',default='rotation_v1');p.add_argument('--analysis-id',default='v1');p.add_argument('--check-only',action='store_true');a=p.parse_args()
    import re
    for value in (a.diagnosis_id,a.analysis_id):
        if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,79}',value):raise ValueError('Invalid name')
    if a.check_only:print(f'Validated {len(load(a.results,a.diagnosis_id))} complete diagnostics')
    else:analyze(a.results,a.diagnosis_id,a.analysis_id)
