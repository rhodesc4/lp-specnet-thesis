"""Inference-only rewrites and parity checks; never changes a saved checkpoint."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from lpspecnet import matched as m

VARIANTS={'lpspecnet':('baseline','bn_fold','radial_padding','combined'),
          'squeezenet1_1':('baseline','radial_padding')}


class AngularPadConv(nn.Module):
    """Keep angular wrapping; let Conv2d supply the radial zeros."""
    def __init__(self, original):
        super().__init__()
        if not original.wrap_theta or original.wrap_r or original.conv.padding!=(0,0):
            raise ValueError('Padding rewrite requires angular wrap, radial zeros, and an unpadded convolution.')
        self.p=original.p
        self.conv=original.conv
        self.conv.padding=(0,self.p)
        self.eval()

    def forward(self, x):
        return self.conv(F.pad(x,(0,0,self.p,self.p),mode='circular'))


def optimize(original, variant):
    """Copy an eval model, then rewrite only the known Conv-BN block pairs."""
    if variant not in {'baseline','bn_fold','radial_padding','combined'}:raise ValueError('Unknown optimization.')
    if any(mod.training for mod in original.modules()):raise ValueError('Inference rewrites require eval mode.')
    model=deepcopy(original);counts={'bn_folded':0,'padding_rewritten':0}
    if variant in ('bn_fold','combined'):
        for block in list(model.modules()):
            pairs={'DownBlock':(('conv','bn'),), 'ResBlock':(('conv1','bn1'),('conv2','bn2'))}.get(type(block).__name__,())
            for conv_name,bn_name in pairs:
                wrapper=getattr(block,conv_name);bn=getattr(block,bn_name)
                conv=wrapper.conv if type(wrapper).__name__=='CircularConv2d' else wrapper
                if not isinstance(conv,nn.Conv2d) or not isinstance(bn,nn.BatchNorm2d):raise ValueError('Unexpected Conv-BN pair.')
                fused=torch.nn.utils.fuse_conv_bn_eval(conv,bn)
                if wrapper is conv:setattr(block,conv_name,fused)
                else:wrapper.conv=fused
                setattr(block,bn_name,nn.Identity().eval());counts['bn_folded']+=1
        if counts['bn_folded']!=10 or any(isinstance(mod,nn.modules.batchnorm._BatchNorm) for mod in model.modules()):
            raise ValueError('Expected exactly ten LP-SpecNet Conv-BN pairs and no remaining normalization.')
    if variant in ('radial_padding','combined'):
        for parent in list(model.modules()):
            for name,child in list(parent.named_children()):
                if type(child).__name__=='CircularConv2d':
                    setattr(parent,name,AngularPadConv(child));counts['padding_rewritten']+=1
        if counts['padding_rewritten'] not in (8,10):raise ValueError('Expected eight SqueezeNet or ten LP-SpecNet circular convolutions.')
    return model,counts


def execution_id(item):
    return item.get('execution_id',item['job']['run_id'])


def load_checkpoint(root, protocol, reference, item):
    job=item['job'];meta=item['metadata']
    checkpoint=Path(root)/'runs'/protocol['source_study']/job['run_id']/'last.pt'
    if m.digest(checkpoint.read_bytes())!=meta['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch.')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['job']!=job or state['protocol_sha256']!=protocol['source_protocol_sha256'] or len(state['history'])!=reference['source_protocol']['config']['epochs']:
        raise ValueError('Checkpoint identity/epoch mismatch.')
    manifest=m.read_json(Path(root)/'results'/protocol['study']/'provenance/manifest.json')
    model=m.build_job_model(job,len(manifest['classes']))
    model.load_state_dict(state['model']);model.eval()
    if m.model_digest(model)!=meta['final_state_sha256']:raise ValueError('Loaded weight hash mismatch.')
    return model


def compare(actual, expected, labels, cfg):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():raise ValueError('Nonfinite inference logits.')
    pred=actual.argmax(1);ref=expected.argmax(1)
    balanced=lambda p:float(np.mean([(p[labels==c]==c).mean() for c in np.unique(labels)]))
    close=np.isclose(actual,expected,rtol=cfg['rtol'],atol=cfg['atol'])
    return {'images':len(labels),'max_abs_logit_difference':float(np.max(np.abs(actual-expected))),
            'logits_outside_tolerance':int((~close).sum()),'prediction_disagreements':int((pred!=ref).sum()),
            'balanced_accuracy':balanced(pred),'baseline_balanced_accuracy':balanced(ref),
            'eligible':bool(close.all() and np.array_equal(pred,ref))}


def validate_grid(root, protocol, reference, manifest, data_root, device):
    """All native/grid images at batch 32, plus one native image/class at batch 1."""
    cfg=protocol['config'];training=reference['source_protocol']['config']
    records=[r for r in manifest['records'] if r['split']=='test']
    labels=np.array([r['label'] for r in records]);ids=np.array([r['id'] for r in records])
    images=m.load_images(data_root,records,training['image_size'])
    base=np.stack([m.represent(im,'spatial_linearpolar') for im in images])
    probes=[min((i for i,r in enumerate(records) if r['label']==c),key=lambda i:records[i]['id']) for c in range(len(manifest['classes']))]
    models={};changes={};archived={};rows=[];archive_checks=[]
    for item in reference['selected']:
        identity=execution_id(item);original=load_checkpoint(root,protocol,reference,item)
        models[identity],changes[identity]=optimize(original,item['optimization']);del original
        models[identity].to(device)
        if item['optimization']=='baseline':
            with np.load(Path(root)/'results'/protocol['source_study']/item['job']['run_id']/'physical.npz') as a:
                if not np.array_equal(a['source_ids'],ids):raise ValueError('Archived test IDs differ.')
                archived[identity]=('logits',a['logits'][0]) if 'logits' in a else ('predictions',a['predictions'][0])
    conditions=[('native',{})]+[('physical',{'angle':a,'dx':dx,'dy':dy}) for dx,dy in training['translations'] for a in training['rotation_degrees']]+[('exact_roll',{'roll_bins':k}) for k in training['exact_roll_bins']]+[('native_batch1',{})]
    with torch.inference_mode():
        for index,(suite,condition) in enumerate(conditions):
            if suite=='physical':arrays=np.stack([m.represent(m.physical_transform(im,**condition),'spatial_linearpolar') for im in images])
            elif suite=='exact_roll':arrays=np.roll(base,condition['roll_bins'],axis=1)
            elif suite=='native_batch1':arrays=base[probes]
            else:arrays=base
            batch=1 if suite=='native_batch1' else cfg['validation_batch_size']
            current_labels=labels[probes] if suite=='native_batch1' else labels
            outputs={key:m.predict(model,arrays,device,batch) for key,model in models.items()}
            for item in reference['selected']:
                identity=execution_id(item);baseline=item['job']['backbone']+'__baseline'
                rows.append(dict(execution_id=identity,suite=suite,condition_index=index,condition=condition,batch_size=batch,
                                 **compare(outputs[identity],outputs[baseline],current_labels,cfg)))
                if suite=='native' and item['optimization']=='baseline':
                    kind,expected=archived[identity]
                    if kind=='logits':check=compare(outputs[identity],expected,current_labels,cfg)
                    else:
                        disagreements=int((outputs[identity].argmax(1)!=expected).sum())
                        check={'prediction_disagreements':disagreements,'eligible':disagreements==0}
                    archive_checks.append(dict(execution_id=identity,comparison=kind,**check))
            if index%10==0:print(f'Parity grid {index+1}/{len(conditions)} ({suite})',flush=True)
    del models,outputs,arrays,images,base
    if device.type=='cuda':torch.cuda.empty_cache()
    return {'rtol':cfg['rtol'],'atol':cfg['atol'],'source_ids':ids.tolist(),'batch_one_source_ids':ids[probes].tolist(),
            'scope':'full held-out native, physical and exact-roll grid at validation_batch_size; native class probes at batch one; not a proof for every possible input',
            'changes':changes,'archived_native_checks':archive_checks,'conditions':rows,
            'eligible':{execution_id(item):all(r['eligible'] for r in rows if r['execution_id']==execution_id(item)) and all(r['eligible'] for r in archive_checks if r['execution_id']==item['job']['backbone']+'__baseline') for item in reference['selected']}}


def analyze(results, destination, protocol, reference, rows):
    from lpspecnet.matched_analysis import csv_file
    parity=m.read_json(results/'benchmark/parity.json')
    csv_file(destination/'equivalence.csv',[dict(r,condition=m.canonical(r['condition']).decode()) for r in parity['conditions']])
    paired=[]
    for item in reference['selected']:
        identity=execution_id(item);baseline=item['job']['backbone']+'__baseline'
        for stage in ('network','decoded_image_to_logits'):
            ratios=[]
            for block in range(protocol['config']['rounds']):
                median=lambda key:float(np.median([float(r['milliseconds']) for r in rows if r['run_id']==key and r['stage']==stage and int(r['round'])==block]))
                ratios.append(median(baseline)/median(identity))
            paired.append(dict(execution_id=identity,stage=stage,eligible=parity['eligible'][identity],
                               median_paired_speedup=float(np.median(ratios)),min_paired_speedup=min(ratios),max_paired_speedup=max(ratios)))
    csv_file(destination/'paired_speedups.csv',paired)
    return ['','Optimization parity: '+', '.join(f'{key}: {"PASS" if passed else "FAIL — not eligible"}' for key,passed in parity['eligible'].items()),
            '', 'equivalence.csv records every condition, class disagreement, balanced accuracy and maximum logit difference. The tolerance and batch sizes were frozen before running. Failed parity is retained; its timings do not establish an equivalent optimization.',
            '', 'paired_speedups.csv divides each same-round baseline median by its optimized median (above 1 means faster). Compare only the matching backbone on this device; do not compare directly with the earlier timing study. No retraining, reduced precision, compilation or TensorRT.']


def validate_report(report, protocol, reference, manifest):
    """Reject incomplete grids/probes or a success flag inconsistent with counts."""
    cfg=protocol['config'];training=reference['source_protocol']['config']
    identities={r['job']['backbone']+'__'+v for r in reference['selected'] for v in VARIANTS[r['job']['backbone']]}
    if len(reference['selected'])!=6 or {execution_id(r) for r in reference['selected']}!=identities:
        raise ValueError('Optimization variants differ from the registered six.')
    if (cfg['rtol'],cfg['atol'],cfg['validation_batch_size'])!=(1e-3,1e-4,32):raise ValueError('Optimization tolerance/batch changed.')
    if (report['rtol'],report['atol'])!=(cfg['rtol'],cfg['atol']):raise ValueError('Parity tolerance mismatch.')
    records=[r for r in manifest['records'] if r['split']=='test']
    ids=[r['id'] for r in records]
    probes=[min(r['id'] for r in records if r['label']==c) for c in range(len(manifest['classes']))]
    if report['source_ids']!=ids or report['batch_one_source_ids']!=probes:raise ValueError('Parity test IDs differ.')
    conditions=[('native',{})]+[('physical',{'angle':a,'dx':dx,'dy':dy}) for dx,dy in training['translations'] for a in training['rotation_degrees']]+[('exact_roll',{'roll_bins':k}) for k in training['exact_roll_bins']]+[('native_batch1',{})]
    rows=report['conditions'];expected={(key,i) for key in identities for i in range(len(conditions))}
    actual=[(r['execution_id'],r['condition_index']) for r in rows]
    if len(actual)!=len(expected) or set(actual)!=expected:raise ValueError('Parity grid incomplete or duplicated.')
    for r in rows:
        suite,condition=conditions[r['condition_index']]
        if r['suite']!=suite or r['condition']!=condition or r['batch_size']!=(1 if suite=='native_batch1' else cfg['validation_batch_size']) or r['images']!=(len(probes) if suite=='native_batch1' else len(ids)):
            raise ValueError('Parity grid condition mismatch.')
    checks=report['timing_probe_checks']
    expected={(key,block) for key in identities for block in range(cfg['rounds'])}
    actual=[(r['execution_id'],r['round']) for r in checks]
    if len(actual)!=len(expected) or set(actual)!=expected:raise ValueError('Timing probe checks incomplete or duplicated.')
    archived=report['archived_native_checks'];baselines={key for key in identities if key.endswith('__baseline')}
    if len(archived)!=2 or {r['execution_id'] for r in archived}!=baselines:raise ValueError('Archived native checks incomplete.')
    for r in rows+checks+archived:
        eligible=r['prediction_disagreements']==0 and r.get('logits_outside_tolerance',0)==0
        if r['eligible']!=eligible:raise ValueError('Parity eligibility disagrees with errors.')
        if any(not np.isfinite(v) for v in r.values() if isinstance(v,(int,float))):raise ValueError('Nonfinite parity metric.')
    expected={key:all(r['eligible'] for r in rows+checks if r['execution_id']==key) and all(r['eligible'] for r in archived if r['execution_id']==key.split('__')[0]+'__baseline') for key in identities}
    if report['eligible']!=expected:raise ValueError('Overall parity eligibility mismatch.')
