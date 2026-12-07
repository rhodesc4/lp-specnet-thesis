"""Evaluate completed LP checkpoints on training data using their frozen source."""
import argparse
import csv
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def evaluate(root, study, data_root, output, device):
    from lpspecnet import matched as m
    import numpy as np
    import torch
    protocol=m.read_json(root/'runs'/study/'protocol.json')
    manifest=m.read_json(root/'runs'/study/'manifest.json')
    if m.digest(m.canonical(manifest)) != protocol['manifest_sha256']:
        raise ValueError('Manifest hash mismatch')
    if m.inspect_data(data_root, protocol['synthetic_smoke']) != manifest:
        raise ValueError('Dataset differs from original study')
    if protocol != m.read_json(root/'results'/study/'provenance/protocol.json'):
        raise ValueError('Run/result protocol mismatch')
    config=protocol['config'];rows=[]
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    records=[r for r in manifest['records'] if r['split']=='train']
    labels=torch.tensor([r['label'] for r in records])
    images=m.load_images(data_root,records,config['image_size'])
    jobs=m.read_json(root/'runs'/study/'jobs.json')
    for job in jobs:
        if not job['representation'].endswith('logpolar'):continue
        run=root/'runs'/study/job['run_id'];result=root/'results'/study/job['run_id']
        if m.read_json(run/'status.json')['state']!='complete':raise ValueError('Run incomplete')
        meta=m.read_json(result/'metadata.json');checkpoint=run/'last.pt'
        sha=m.digest(checkpoint.read_bytes())
        if sha!=meta['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['job']!=job or state['protocol_sha256']!=m.digest(m.canonical(protocol)):
            raise ValueError('Checkpoint identity mismatch')
        if len(state['history'])!=config['epochs']:raise ValueError('Checkpoint epoch mismatch')
        model=m.build_model(job['representation'],len(manifest['classes']))
        model.load_state_dict(state['model'])
        if m.model_digest(model)!=meta['final_state_sha256']:raise ValueError('Model hash mismatch')
        model.to(device).eval()
        inputs=np.stack([m.represent(im,job['representation']) for im in images])
        logits=torch.from_numpy(m.predict(model,inputs,device,config['batch_size']))
        rows.append({'run_id':job['run_id'],'representation':job['representation'],'seed':job['seed'],
                     'epoch':len(state['history']),'n_train':len(labels),
                     'eval_train_loss':float(torch.nn.functional.cross_entropy(logits,labels)),
                     'eval_train_accuracy':float((logits.argmax(1)==labels).float().mean()),
                     'checkpoint_sha256':sha})
        print(rows[-1],flush=True)
    with (output/'training_checkpoint_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    m.write_json(output/'metadata.json',{'study':study,'protocol_sha256':m.digest(m.canonical(protocol)),
                 'source_sha256':protocol['source_sha256'],'runtime':m.runtime(torch.device(device)),
                 'split':'train','mode':'eval','completed_at':m.now()})


@contextmanager
def frozen_source(provenance):
    source=json.loads((provenance/'source_manifest.json').read_text())
    protocol=json.loads((provenance/'protocol.json').read_text())
    canonical=json.dumps(source,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if hashlib.sha256(canonical).hexdigest()!=protocol['source_sha256']:raise ValueError('Source manifest mismatch')
    with tempfile.TemporaryDirectory(prefix='lp-frozen-') as temp:
        with zipfile.ZipFile(provenance/'source_snapshot.zip') as archive:
            if sorted(archive.namelist())!=sorted(source):raise ValueError('Source snapshot mismatch')
            for name,sha in source.items():
                path=Path(name)
                if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe source path')
                data=archive.read(name)
                if hashlib.sha256(data).hexdigest()!=sha:raise ValueError('Source checksum mismatch')
                target=Path(temp)/path;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        yield Path(temp)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--study',required=True);p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.worker:
        evaluate(a.root,a.study,a.data_root,a.output,a.device);return
    if not a.study or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in a.study):
        raise ValueError('Invalid study name')
    a.output.mkdir(parents=True,exist_ok=False)
    provenance=a.root/'results'/a.study/'provenance'
    with frozen_source(provenance) as temp:
        env=dict(os.environ,PYTHONPATH=str(Path(temp)/'src'),PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker','--root',str(a.root.resolve()),
                        '--study',a.study,'--data-root',str(a.data_root.resolve()),'--output',str(a.output.resolve()),
                        '--device',a.device],env=env,check=True)
    (a.output/'evaluator.py').write_bytes(Path(__file__).read_bytes())
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.iterdir() if p.is_file()}
    (a.output/'complete.json').write_text(json.dumps({'artifacts':hashes},indent=2)+'\n')


if __name__=='__main__':main()
