"""Bounded inference-only rotation diagnosis using the study's archived model code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ANGLES = [0, 45, 90, 135, 180]
STAGES = ['input', 'stem', 'stage1', 'stage2', 'stage3', 'pool', 'logits']


def render_gratings(n, angle):
    import numpy as np
    y,x=np.mgrid[:n,:n].astype(np.float64);x-=(n-1)/2;y-=(n-1)/2
    a=np.deg2rad(angle);u=np.cos(a)*x-np.sin(a)*y;v=np.sin(a)*x+np.cos(a)*y
    images=[]
    for frequency in (4,12,32):
        for orientation in (0,17,43,71):
            t=np.deg2rad(orientation);q=t+np.deg2rad(61)
            first=2*np.pi*frequency*(np.cos(t)*u+np.sin(t)*v)/n+.3
            second=2*np.pi*(frequency*.65)*(np.cos(q)*u+np.sin(q)*v)/n+1.1
            images.append(128+70*np.cos(first)+30*np.cos(second))
    return np.asarray(images,dtype=np.float32)


def features(model, arrays, device):
    import numpy as np
    import torch
    x=torch.from_numpy(np.ascontiguousarray(arrays[:,None])).to(device)
    values={'input':x}
    for name in STAGES[1:-1]:
        x=getattr(model.cnn,name)(x);values[name]=x
    values['logits']=model.classifier(model.cnn.fc(x.flatten(1)))
    return values


def distances(actual, reference):
    import torch
    rms=[];relative=[]
    for name in STAGES:
        a=actual[name].flatten(1);b=reference[name].flatten(1)
        error=(a-b).square().mean(1).sqrt()
        rms.append(error);relative.append(error/b.square().mean(1).sqrt().clamp_min(1e-12))
    return torch.stack(rms,1).cpu().numpy(),torch.stack(relative,1).cpu().numpy()


def probability_tv(a,b):
    return ((a['logits'].softmax(1)-b['logits'].softmax(1)).abs().sum(1)/2).cpu().numpy()


def measure(model, images, representation, config, device, synthetic=False):
    from lpspecnet import matched as m
    import numpy as np
    import torch
    n=config['image_size'];batch_size=config['batch_size']
    if any((angle*n)%360 for angle in ANGLES):raise ValueError('Angles require integer LP shifts')
    fields=['physical_vs_roll_rms','physical_vs_roll_relative_l2',
            'physical_vs_base_tv','roll_vs_base_tv','physical_vs_roll_tv',
            'physical_prediction','roll_prediction']
    if synthetic:fields+=['rendered_vs_roll_rms','rendered_vs_roll_relative_l2',
                           'physical_vs_rendered_rms','physical_vs_rendered_relative_l2',
                           'physical_vs_rendered_tv','image_interior_rmse','image_border_rmse']
    output={key:[[] for _ in ANGLES] for key in fields};baseline=[]
    rendered=[render_gratings(n,a) for a in ANGLES] if synthetic else None
    masks=[]
    import cv2
    for angle in ANGLES:
        matrix=cv2.getRotationMatrix2D(((n-1)/2,(n-1)/2),angle,1.)
        support=cv2.warpAffine(np.ones((n,n),np.float32),matrix,(n,n),flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        masks.append(support>=1-1e-6)
    with torch.inference_mode():
        for start in range(0,len(images),batch_size):
            source=images[start:start+batch_size]
            base=np.stack([m.represent(im,representation) for im in source])
            native=features(model,base,device)
            if start==0:
                expected=model(torch.from_numpy(base[:,None]).to(device))
                torch.testing.assert_close(native['logits'],expected,atol=1e-6,rtol=1e-6)
            baseline.append(native['logits'].argmax(1).cpu().numpy().astype(np.uint8))
            for i,angle in enumerate(ANGLES):
                warped=np.stack([m.physical_transform(im,angle,0,0) for im in source])
                if angle==0:np.testing.assert_array_equal(warped,source)
                if angle==90:np.testing.assert_allclose(warped,np.rot90(source,axes=(1,2)),atol=1e-5,rtol=1e-6)
                physical=features(model,np.stack([m.represent(im,representation) for im in warped]),device)
                rolled=features(model,np.roll(base,-angle*n//360,axis=1),device)
                absolute,relative=distances(physical,rolled)
                values={'physical_vs_roll_rms':absolute,'physical_vs_roll_relative_l2':relative,
                        'physical_vs_base_tv':probability_tv(physical,native),
                        'roll_vs_base_tv':probability_tv(rolled,native),
                        'physical_vs_roll_tv':probability_tv(physical,rolled),
                        'physical_prediction':physical['logits'].argmax(1).cpu().numpy().astype(np.uint8),
                        'roll_prediction':rolled['logits'].argmax(1).cpu().numpy().astype(np.uint8)}
                if angle==0:
                    np.testing.assert_allclose(relative,0,atol=1e-6)
                if synthetic:
                    fresh=rendered[i][start:start+batch_size]
                    direct=features(model,np.stack([m.represent(im,representation) for im in fresh]),device)
                    absolute,relative=distances(direct,rolled)
                    values.update(rendered_vs_roll_rms=absolute,rendered_vs_roll_relative_l2=relative)
                    absolute,relative=distances(physical,direct)
                    values.update(physical_vs_rendered_rms=absolute,physical_vs_rendered_relative_l2=relative,
                                  physical_vs_rendered_tv=probability_tv(physical,direct))
                    delta=(warped-fresh)**2;inside=masks[i]
                    values['image_interior_rmse']=np.sqrt(delta[:,inside].mean(1))
                    values['image_border_rmse']=(np.sqrt(delta[:,~inside].mean(1)) if (~inside).any() else np.zeros(len(source)))
                for key,value in values.items():
                    if not np.isfinite(value).all():raise ValueError('Nonfinite diagnostic')
                    output[key][i].append(value)
            if start%256==0:print(f'{representation} {start}/{len(images)} synthetic={synthetic}',flush=True)
    result={key:np.stack([np.concatenate(parts) for parts in rows]) for key,rows in output.items()}
    result.update(baseline_prediction=np.concatenate(baseline),angles=np.array(ANGLES),stages=np.array(STAGES),
                  border_fraction=np.array([1-mask.mean() for mask in masks]))
    return result


def worker(a):
    from lpspecnet import matched as m
    import numpy as np
    import torch
    study=a.root/'runs'/a.study;provenance=a.root/'results'/a.study/'provenance'
    protocol=m.read_json(study/'protocol.json');manifest=m.read_json(study/'manifest.json')
    for name in ('protocol.json','manifest.json','jobs.json','source_manifest.json'):
        if m.read_json(study/name)!=m.read_json(provenance/name):raise ValueError('Run/result provenance mismatch')
    if m.digest(m.canonical(manifest))!=protocol['manifest_sha256']:raise ValueError('Manifest mismatch')
    if m.inspect_data(a.data_root,protocol['synthetic_smoke'])!=manifest:raise ValueError('Dataset mismatch')
    jobs=m.read_json(study/'jobs.json');job=jobs[a.job_index];config=protocol['config']
    expected=[(s,r) for s in config['seeds'] for r in config['representations']]
    if [(j['seed'],j['representation']) for j in jobs]!=expected:raise ValueError('Job manifest mismatch')
    if job['representation'] not in ('spatial_logpolar','fourier_logpolar'):raise ValueError('LP pair only')
    if job['run_id']!=f"{job['representation']}__seed-{job['seed']:010d}":raise ValueError('Invalid run ID')
    run=study/job['run_id'];result=a.root/'results'/a.study/job['run_id']
    if m.read_json(run/'status.json')['state']!='complete':raise ValueError('Incomplete source run')
    checkpoint=run/'last.pt';meta=m.read_json(result/'metadata.json');sha=m.digest(checkpoint.read_bytes())
    if sha!=meta['checkpoint_sha256']:raise ValueError('Checkpoint hash mismatch')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['job']!=job or state['protocol_sha256']!=m.digest(m.canonical(protocol)):raise ValueError('Checkpoint identity mismatch')
    if len(state['history'])!=config['epochs']:raise ValueError('Checkpoint epoch mismatch')
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
    device=torch.device(a.device)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;m.cv2.setNumThreads(1)
    model=m.build_model(job['representation'],len(manifest['classes']))
    model.load_state_dict(state['model'])
    if m.model_digest(model)!=meta['final_state_sha256']:raise ValueError('Model hash mismatch')
    model.to(device).eval()
    records=[r for r in manifest['records'] if r['split']=='test']
    images=m.load_images(a.data_root,records,config['image_size'])
    heldout=measure(model,images,job['representation'],config,device)
    heldout.update(source_ids=np.array([r['id'] for r in records]),labels=np.array([r['label'] for r in records]),
                   native_angles=np.array([r['acquisition_angle'] for r in records]))
    # Verify regenerated no-op and physical predictions against the registered result.
    complete=m.read_json(result/'complete.json');path=result/'physical.npz'
    if m.digest(path.read_bytes())!=complete['artifacts']['physical.npz']:raise ValueError('Original prediction hash mismatch')
    with np.load(path,allow_pickle=False) as original:
        np.testing.assert_array_equal(heldout['source_ids'],original['source_ids'])
        np.testing.assert_array_equal(heldout['labels'],original['labels'])
        condition_path=result/'physical_conditions.json'
        if m.digest(condition_path.read_bytes())!=complete['artifacts']['physical_conditions.json']:raise ValueError('Condition checksum mismatch')
        conditions=m.read_json(condition_path)
        old=original['logits'].argmax(-1) if 'logits' in original else original['predictions']
        for i,angle in enumerate(ANGLES):
            index=conditions.index({'angle':angle,'dx':0,'dy':0})
            np.testing.assert_array_equal(heldout['physical_prediction'][i],old[index])
    np.savez_compressed(a.output/'heldout.npz',**heldout)
    del images,heldout
    synthetic=measure(model,render_gratings(config['image_size'],0),job['representation'],config,device,True)
    np.savez_compressed(a.output/'synthetic.npz',**synthetic)
    if m.model_digest(model)!=meta['final_state_sha256']:raise ValueError('Inference mutated model state')
    m.write_json(a.output/'metadata.json',{'study':a.study,'job':job,'protocol_sha256':m.digest(m.canonical(protocol)),
                 'checkpoint_sha256':sha,'source_sha256':protocol['source_sha256'],'manifest_sha256':protocol['manifest_sha256'],
                 'angles':ANGLES,'stages':STAGES,'split':'test','synthetic_smoke':protocol['synthetic_smoke'],
                 'runtime':m.runtime(device),'completed_at':m.now(),
                 'synthetic_frequencies':[4,12,32],'synthetic_orientations':[0,17,43,71]})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--study',required=True)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--job-index',type=int,required=True)
    p.add_argument('--diagnosis-id',default='rotation_v1');p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);p.add_argument('--output',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    import re
    for name in (a.study,a.diagnosis_id):
        if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,79}',name):raise ValueError('Invalid name')
    jobs=json.loads((a.root/'runs'/a.study/'jobs.json').read_text())
    if not 0<=a.job_index<len(jobs):raise ValueError('Invalid job index')
    run_id=jobs[a.job_index]['run_id']
    if not re.fullmatch('[A-Za-z0-9_-]+',run_id):raise ValueError('Invalid run ID')
    if a.worker:worker(a);return
    a.output=a.root/'results'/a.study/'diagnostics'/a.diagnosis_id/run_id
    a.output.mkdir(parents=True,exist_ok=False)
    scripts={name:Path(__file__).with_name(name).read_bytes() for name in ('diagnose_rotation.py','evaluate_training_checkpoints.py')}
    from evaluate_training_checkpoints import frozen_source
    with frozen_source(a.root/'results'/a.study/'provenance') as temp:
        env=dict(os.environ,PYTHONPATH=str(temp/'src'),PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker','--root',str(a.root.resolve()),
                        '--study',a.study,'--job-index',str(a.job_index),'--diagnosis-id',a.diagnosis_id,
                        '--data-root',str(a.data_root.resolve()),'--output',str(a.output.resolve()),'--device',a.device],check=True,env=env)
    for name,content in scripts.items():
        if Path(__file__).with_name(name).read_bytes()!=content:raise ValueError('Diagnostic code changed during execution')
        (a.output/name).write_bytes(content)
    (a.output/'complete.json').write_text(json.dumps({'artifacts':{
        p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.iterdir() if p.is_file()}},indent=2)+'\n')
    print(f'Completed diagnosis: {a.output}',flush=True)


if __name__=='__main__':main()
