"""Batch-one FP32 timing of frozen checkpoints and inference-only rewrites."""
from __future__ import annotations
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
import numpy as np
import torch
from lpspecnet import matched as m

KIND='inference_timing'
JOB={'index':0,'run_id':'benchmark'}
STAGES=('preprocess','host_to_device','network','decoded_image_to_logits')


def prepare(root, study, source_study, smoke=False, optimize=False):
    from lpspecnet.matched_analysis import load_study as load_training
    root=Path(root);m.safe_name(study);m.safe_name(source_study)
    paths=[root/'runs'/study,root/'results'/study]
    if any(p.exists() for p in paths):raise FileExistsError('Timing study already exists; choose a new study ID.')
    source_results=root/'results'/source_study
    original,manifest,runs=load_training(source_results)
    experiment='outex_training_check_v1' if optimize else 'outex_squeezenet_224_v1'
    if original['config'].get('experiment')!=experiment:raise ValueError(f'Timing requires {experiment}.')
    if bool(original['synthetic_smoke'])!=smoke:raise ValueError('Smoke labels must agree.')
    selected=[r for r in runs if r['job']['seed']==42 and (not optimize or r['job'].get('phase')=='final')]
    if len(selected)!=(2 if optimize else 8):raise ValueError('Unexpected number of seed-42 source checkpoints.')
    refs=[]
    for r in selected:
        checkpoint=root/'runs'/source_study/r['job']['run_id']/'last.pt'
        if m.digest(checkpoint.read_bytes())!=r['metadata']['checkpoint_sha256']:raise ValueError('Missing or changed source checkpoint.')
        if m.read_json(checkpoint.parent/'status.json')['state']!='complete':raise ValueError('Source run incomplete.')
        refs.append({'job':r['job'],'metadata':r['metadata'],'completion_sha256':r['completion_sha256']})
    if optimize:
        from lpspecnet.inference_optimizations import VARIANTS
        refs=[dict(r,optimization=v,execution_id=r['job']['backbone']+'__'+v) for r in refs for v in VARIANTS[r['job']['backbone']]]
    reference={'source_protocol':original,'selected':refs}
    source=m.source_manifest()
    cfg={'warmup':50,'samples':200,'rounds':3,'cpu_threads':1,'batch_size':1,'precision':'float32','profile':True}
    if optimize:cfg.update(optimization=True,validation_batch_size=32,rtol=1e-3,atol=1e-4)
    if smoke:cfg.update(warmup=1,samples=2,rounds=1,profile=False)
    protocol={'schema':1,'kind':KIND,'study':study,'created_at':m.now(),'config':cfg,'synthetic_smoke':smoke,
              'source_study':source_study,'source_protocol_sha256':m.digest(m.canonical(original)),
              'reference_sha256':m.digest(m.canonical(reference)),'manifest_sha256':m.digest(m.canonical(manifest)),
              'source_sha256':m.digest(m.canonical(source)),'git':m.git_info(),
              'scope':'eight seed-42 variants, sequential randomized rounds, one device, FP32 eager inference; decoded PIL image to CPU logits; excludes disk I/O, decoding, model load, compilation and warm-up',
              'memory':'CUDA allocator peak allocated/reserved, model plus one resident input; not host RSS or total device memory',
              'limits':'Athena GPU timing is not an edge-device result; synchronization and Python overhead included; no throughput/energy claim'}
    if optimize:protocol['scope']='six execution variants from two final seed-42 training-check checkpoints, sequential randomized rounds on one device; batch-one FP32; unchanged input preprocessing; full held-out parity grid plus batch-one class probes; decoded PIL image to CPU logits excludes disk I/O, decoding, model load, validation and warm-up'
    paths[0].mkdir(parents=True);provenance=paths[1]/'provenance';provenance.mkdir(parents=True)
    for name,obj in (('protocol.json',protocol),('manifest.json',manifest),('jobs.json',[JOB]),('source_manifest.json',source)):
        m.write_json(paths[0]/name,obj);m.write_json(provenance/name,obj)
    m.write_json(provenance/'reference.json',reference)
    # Keep the source model snapshot portable without copying any weights.
    original_dir=provenance/'original_source';original_dir.mkdir()
    for name in ('protocol.json','source_manifest.json','source_snapshot.zip'):
        shutil.copy2(source_results/'provenance'/name,original_dir/name)
    with zipfile.ZipFile(provenance/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name in source:archive.write(m.REPO/name,name)
    print(f'Prepared {study}: one sequential timing job, {len(refs)} execution variants, no training.')
    return protocol


def decoded_preprocess(image):
    import cv2
    from lpspecnet.data.uiuc import center_square_crop
    array=np.asarray(image.convert('L'),dtype=np.float32)
    array=cv2.resize(center_square_crop(array),(224,224),interpolation=cv2.INTER_LINEAR)
    return m.represent(array,'spatial_linearpolar')


def synchronize(device):
    if device.type=='cuda':torch.cuda.synchronize(device)


def measure(operation, device, warmup, samples):
    for i in range(warmup):operation(i)
    synchronize(device);values=[]
    for i in range(samples):
        synchronize(device);start=time.perf_counter_ns()
        operation(i);synchronize(device)
        values.append((time.perf_counter_ns()-start)/1e6)
    return values


def hardware_snapshot():
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw','--format=csv'],capture_output=True,text=True,timeout=20)
        return {'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
    except (OSError,subprocess.TimeoutExpired) as e:return {'unavailable':str(e)}


def profile_pipeline(model, operation, device):
    from torch.profiler import profile, ProfilerActivity, record_function
    handles=[];contexts={}
    def before(module, inputs):
        context=record_function('component::BlurPool2d');context.__enter__();contexts[id(module)]=context
    def after(module, inputs, output):contexts.pop(id(module)).__exit__(None,None,None)
    for module in model.modules():
        if module.__class__.__name__=='BlurPool2d':
            handles += [module.register_forward_pre_hook(before),module.register_forward_hook(after)]
    activities=[ProfilerActivity.CPU]+([ProfilerActivity.CUDA] if device.type=='cuda' else [])
    try:
        with profile(activities=activities,record_shapes=True,profile_memory=True) as prof:
            for i in range(10):operation(i)
            synchronize(device)
        return [{'operator':e.key,'calls':e.count,'cpu_total_us':e.cpu_time_total,'self_cpu_us':e.self_cpu_time_total,
                 'device_total_us':getattr(e,'device_time_total',0),'self_device_us':getattr(e,'self_device_time_total',0)} for e in prof.key_averages()]
    finally:
        for handle in handles:handle.remove()


def worker(root, study, data_root, device_name):
    """Executed with the ORIGINAL source on PYTHONPATH by run()."""
    from PIL import Image
    import cv2
    import torchvision
    root=Path(root);provenance=root/'results'/study/'provenance';destination=root/'results'/study/'benchmark'
    protocol=m.read_json(provenance/'protocol.json');cfg=protocol['config'];reference=m.read_json(provenance/'reference.json')
    manifest=m.read_json(provenance/'manifest.json');original=reference['source_protocol']
    if m.inspect_data(data_root,protocol['synthetic_smoke'])!=manifest:raise ValueError('Dataset changed from source study.')
    device=torch.device(device_name)
    if not protocol['synthetic_smoke'] and device.type!='cuda':raise ValueError('Registered timing requires CUDA; CPU is synthetic-test only.')
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable.')
    torch.set_num_threads(cfg['cpu_threads']);cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    records=[min((r for r in manifest['records'] if r['split']=='test' and r['label']==c),key=lambda r:r['id']) for c in range(len(manifest['classes']))]
    images=[]
    for record in records:
        with Image.open(Path(data_root)/record['id']) as image:images.append(image.copy())
    arrays=[decoded_preprocess(im) for im in images]
    for record,array in zip(records,arrays):
        np.testing.assert_array_equal(array,m.represent(m.load_gray_square(Path(data_root)/record['id'],224),'spatial_linearpolar'))
    tensors=[torch.from_numpy(x[None,None]) for x in arrays]
    destination.mkdir(parents=True,exist_ok=False)
    optimization=None
    if cfg.get('optimization'):
        import importlib.util
        spec=importlib.util.spec_from_file_location('_lp_inference_optimizations',Path(__file__).with_name('inference_optimizations.py'))
        optimization=importlib.util.module_from_spec(spec);spec.loader.exec_module(optimization)
        parity=optimization.validate_grid(root,protocol,reference,manifest,data_root,device)
        m.write_json(destination/'parity.json',parity)
        print('Parity eligibility:',parity['eligible'],flush=True)
    rows=[];memory=[];profiles={};orders=[];telemetry=[hardware_snapshot()]
    rng=np.random.default_rng(2026)
    with torch.inference_mode():
        for round_index in range(cfg['rounds']):
            order=rng.permutation(len(reference['selected'])).tolist();orders.append(order)
            for variant_index in order:
                item=reference['selected'][variant_index];job=item['job'];meta=item['metadata']
                identity=item.get('execution_id',job['run_id'])
                checkpoint=root/'runs'/protocol['source_study']/job['run_id']/'last.pt'
                if m.digest(checkpoint.read_bytes())!=meta['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch.')
                state=torch.load(checkpoint,map_location='cpu',weights_only=True)
                if state['job']!=job or state['protocol_sha256']!=protocol['source_protocol_sha256'] or len(state['history'])!=original['config']['epochs']:
                    raise ValueError('Checkpoint identity/epoch mismatch.')
                model=m.build_job_model(job,len(manifest['classes']));model.load_state_dict(state['model']);del state
                if m.model_digest(model)!=meta['final_state_sha256']:raise ValueError('Loaded weight hash mismatch.')
                if optimization:
                    model,_=optimization.optimize(model.eval(),item['optimization'])
                timed_state=m.model_digest(model)
                model.to(device).eval();resident=tensors[0].to(device)
                if optimization:
                    original_model=optimization.load_checkpoint(root,protocol,reference,item).to(device)
                    expected=m.predict(original_model,np.stack(arrays),device,1);del original_model
                    actual=m.predict(model,np.stack(arrays),device,1)
                    check=optimization.compare(actual,expected,np.arange(len(records)),cfg)
                    parity.setdefault("timing_probe_checks",[]).append(dict(execution_id=identity,round=round_index,**check))
                    parity["eligible"][identity]=parity["eligible"][identity] and check["eligible"]
                    if device.type=="cuda":torch.cuda.empty_cache()
                else:
                    # Validate inference on the same sample IDs before collecting timings.
                    predictions=m.predict(model,np.stack(arrays),device,1)
                    with np.load(root/'results'/protocol['source_study']/job['run_id']/'physical.npz') as archive:
                        indices={str(identity):i for i,identity in enumerate(archive['source_ids'])}
                        selected=[indices[r['id']] for r in records]
                        if 'logits' in archive:
                            expected=archive['logits'][0,selected]
                            np.testing.assert_allclose(predictions,expected,rtol=1e-3,atol=1e-4)
                            np.testing.assert_array_equal(predictions.argmax(1),expected.argmax(1))
                        else:
                            np.testing.assert_array_equal(predictions.argmax(1),archive['predictions'][0,selected])
                def end_to_end(i):
                    array=decoded_preprocess(images[i%len(images)])
                    return model(torch.from_numpy(array[None,None]).to(device)).cpu().numpy()
                operations={'preprocess':lambda i:decoded_preprocess(images[i%len(images)]),
                            'host_to_device':lambda i:tensors[i%len(tensors)].to(device),
                            'network':lambda i:model(resident),'decoded_image_to_logits':end_to_end}
                for stage in STAGES:
                    for sample,value in enumerate(measure(operations[stage],device,cfg['warmup'],cfg['samples'])):
                        rows.append(dict(run_id=identity,backbone=job['backbone'],blurpool=job['blurpool'],circular=job['circular'],round=round_index,stage=stage,sample=sample,milliseconds=value))
                if device.type=='cuda':
                    synchronize(device);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device)
                    baseline=torch.cuda.memory_allocated(device)
                    output=model(resident);synchronize(device)
                    memory.append(dict(run_id=identity,round=round_index,baseline_allocated_bytes=baseline,
                                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
                    del output
                if cfg['profile'] and round_index==cfg['rounds']-1:
                    from torch.profiler import record_function
                    def profiled(i):
                        with record_function('pipeline::preprocess'):array=decoded_preprocess(images[i%len(images)])
                        with record_function('pipeline::host_to_device'):tensor=torch.from_numpy(array[None,None]).to(device)
                        with record_function('pipeline::network'):output=model(tensor)
                        with record_function('pipeline::return_cpu_logits'):return output.cpu().numpy()
                    profiles[identity]=profile_pipeline(model,profiled,device)
                if m.model_digest(model)!=timed_state:raise ValueError('Timing changed model state.')
                print(f'Round {round_index+1}/{cfg["rounds"]}: {identity}',flush=True)
                del model,resident,operations
                if device.type=='cuda':torch.cuda.empty_cache()
            telemetry.append(hardware_snapshot())
    if optimization:m.write_json(destination/'parity.json',parity)
    with (destination/'timings.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    m.write_json(destination/'memory.json',memory);m.write_json(destination/'profiles.json',profiles)
    runtime=m.runtime(device);runtime.update(torchvision=torchvision.__version__,cpu_threads=torch.get_num_threads(),opencv_threads=cv2.getNumThreads(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),slurm_node=os.environ.get('SLURMD_NODENAME'))
    m.write_json(destination/'metadata.json',{'job':JOB,'protocol_sha256':m.digest(m.canonical(protocol)),
        'runtime':runtime,'source_ids':[r['id'] for r in records],'round_orders':orders,'telemetry':telemetry,
        'network_input':'one resident input; other stages cycle one official test image per class',
        'prediction_check':('see parity.json: full grid and per-round native batch-one probes; failed eligibility is retained' if optimization else 'batch-one outputs match archived native predictions; all source weights unchanged')})
    freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,check=True)
    (destination/'environment.txt').write_text(freeze.stdout)
    m.write_json(destination/'complete.json',{'state':'complete','artifacts':{p.name:m.digest(p.read_bytes()) for p in destination.iterdir() if p.is_file()},'completed_at':m.now()})


def run(root, study, data_root, device='cuda'):
    root=Path(root).resolve();m.safe_name(study)
    provenance=root/'results'/study/'provenance';protocol=m.read_json(provenance/'protocol.json')
    if protocol['kind']!=KIND:raise ValueError('Not a timing study.')
    for name in ('protocol.json','manifest.json','jobs.json','source_manifest.json'):
        if m.read_json(root/'runs'/study/name)!=m.read_json(provenance/name):raise ValueError('Run/result provenance mismatch.')
    if m.digest(m.canonical(m.source_manifest()))!=protocol['source_sha256']:raise ValueError('Source changed after timing preparation.')
    if m.digest(m.canonical(m.read_json(provenance/'reference.json')))!=protocol['reference_sha256']:raise ValueError('Reference changed.')
    if protocol['config'].get('optimization'):
        from lpspecnet.matched_analysis import load_study as load_training
        reference=m.read_json(provenance/'reference.json')
        original,_,source_runs=load_training(root/'results'/protocol['source_study'])
        if original!=reference['source_protocol']:raise ValueError('Source training protocol changed.')
        source_by_id={r['job']['run_id']:r for r in source_runs}
        for item in reference['selected']:
            if source_by_id[item['job']['run_id']]['completion_sha256']!=item['completion_sha256']:raise ValueError('Source evaluation changed.')
    run_dir=root/'runs'/study/'benchmark';run_dir.mkdir(exist_ok=True)
    with (run_dir/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'results'/study/'benchmark').exists():raise FileExistsError('Timing output exists; preserve it and use a new study ID for a retry.')
        m.write_json(run_dir/'status.json',{'state':'timing','updated_at':m.now()})
        sys.path.insert(0,str(m.REPO/'tools'))
        from evaluate_training_checkpoints import frozen_source
        try:
            with frozen_source(provenance/'original_source') as archived:
                env=dict(os.environ,PYTHONPATH=str(archived/'src'),PYTHONDONTWRITEBYTECODE='1')
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'_worker','--root',str(root),'--study',study,
                                '--data-root',str(Path(data_root).resolve()),'--device',device],env=env,check=True)
            load_study(root/'results'/study)
            m.write_json(run_dir/'status.json',{'state':'complete','updated_at':m.now()})
        except BaseException as e:
            m.write_json(run_dir/'status.json',{'state':'failed','error':str(e),'updated_at':m.now()});raise


def load_study(results):
    results=Path(results);provenance=results/'provenance'
    protocol=m.read_json(provenance/'protocol.json');manifest=m.read_json(provenance/'manifest.json')
    if protocol.get('kind')!=KIND or m.read_json(provenance/'jobs.json')!=[JOB]:raise ValueError('Invalid timing protocol/jobs.')
    for name,key in (('manifest.json','manifest_sha256'),('source_manifest.json','source_sha256'),('reference.json','reference_sha256')):
        if m.digest(m.canonical(m.read_json(provenance/name)))!=protocol[key]:raise ValueError('Timing provenance checksum mismatch.')
    reference=m.read_json(provenance/'reference.json');original=reference['source_protocol']
    if m.digest(m.canonical(original))!=protocol['source_protocol_sha256']:raise ValueError('Original protocol mismatch.')
    original_source=m.read_json(provenance/'original_source/source_manifest.json')
    if m.read_json(provenance/'original_source/protocol.json')!=original or m.digest(m.canonical(original_source))!=original['source_sha256']:
        raise ValueError('Original source identity mismatch.')
    with zipfile.ZipFile(provenance/'original_source/source_snapshot.zip') as archive:
        if sorted(archive.namelist())!=sorted(original_source):raise ValueError('Original snapshot list mismatch.')
        for name,sha in original_source.items():
            if Path(name).is_absolute() or '..' in Path(name).parts or m.digest(archive.read(name))!=sha:raise ValueError('Invalid original source snapshot.')
    directory=results/'benchmark';complete=m.read_json(directory/'complete.json')
    required={'timings.csv','memory.json','profiles.json','metadata.json','environment.txt'}
    if protocol['config'].get('optimization'):required.add('parity.json')
    if complete['state']!='complete' or not required<=set(complete['artifacts']):raise ValueError('Timing incomplete.')
    for name,sha in complete['artifacts'].items():
        if Path(name).name!=name or m.digest((directory/name).read_bytes())!=sha:raise ValueError('Timing artifact checksum mismatch.')
    if protocol['config'].get('optimization'):
        from lpspecnet.inference_optimizations import validate_report
        validate_report(m.read_json(directory/'parity.json'),protocol,reference,manifest)
    meta=m.read_json(directory/'metadata.json')
    if meta['job']!=JOB or meta['protocol_sha256']!=m.digest(m.canonical(protocol)):raise ValueError('Timing metadata mismatch.')
    with (directory/'timings.csv').open() as f:rows=list(csv.DictReader(f))
    cfg=protocol['config'];expected={(r.get('execution_id',r['job']['run_id']),str(block),stage,str(sample)) for r in reference['selected'] for block in range(cfg['rounds']) for stage in STAGES for sample in range(cfg['samples'])}
    actual=[(r['run_id'],r['round'],r['stage'],r['sample']) for r in rows]
    if len(actual)!=len(expected) or set(actual)!=expected or any(not np.isfinite(float(r['milliseconds'])) or float(r['milliseconds'])<=0 for r in rows):
        raise ValueError('Timing samples missing, duplicated or nonfinite.')
    if meta['runtime']['device'].startswith('cuda'):
        memory=m.read_json(directory/'memory.json')
        if len(memory)!=len(reference['selected'])*cfg['rounds'] or any(r['peak_allocated_bytes']<r['baseline_allocated_bytes'] for r in memory):raise ValueError('Invalid memory measurements.')
    return protocol,manifest,[{'job':JOB,'metadata':meta,'timings':rows,'completion_sha256':m.digest((directory/'complete.json').read_bytes())}]


def analyze(results, analysis_id='v1'):
    import matplotlib.pyplot as plt
    from lpspecnet.matched_analysis import csv_file
    results=Path(results);m.safe_name(analysis_id);protocol,_,runs=load_study(results)
    destination=results/'analysis'/analysis_id
    if destination.exists():raise FileExistsError('Analysis exists; choose a new ID.')
    destination.mkdir(parents=True);figures=destination/'figures';figures.mkdir()
    rows=runs[0]['timings'];reference=m.read_json(results/'provenance/reference.json');summaries=[]
    for item in reference['selected']:
        job=item['job'];identity=item.get('execution_id',job['run_id'])
        for stage in STAGES:
            v=np.array([float(r['milliseconds']) for r in rows if r['run_id']==identity and r['stage']==stage])
            medians=[np.median([float(r['milliseconds']) for r in rows if r['run_id']==identity and r['stage']==stage and int(r['round'])==b]) for b in range(protocol['config']['rounds'])]
            summaries.append({'run_id':identity,'stage':stage,'median_ms':float(np.median(v)),'p95_ms':float(np.percentile(v,95)),
                              'round_median_min_ms':float(min(medians)),'round_median_max_ms':float(max(medians)),'samples':len(v)})
    csv_file(destination/'latency_summary.csv',summaries)
    memory=m.read_json(results/'benchmark/memory.json')
    if memory:csv_file(destination/'memory.csv',memory)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    labels=[f"{r['job']['backbone']}\nBP {int(r['job']['blurpool'])}, C {int(r['job']['circular'])}" for r in reference['selected']]
    if protocol['config'].get('optimization'):
        parity=m.read_json(results/'benchmark/parity.json')
        labels=[f"{r['job']['backbone']}\n{r['optimization']}"+('\nPARITY FAIL' if not parity['eligible'][r['execution_id']] else '') for r in reference['selected']]
    for ax,stage in zip(axes,('network','decoded_image_to_logits')):
        selected=[r for r in summaries if r['stage']==stage]
        ax.bar(range(len(labels)),[r['median_ms'] for r in selected],alpha=.7)
        ax.scatter(range(len(labels)),[r['p95_ms'] for r in selected],color='black',s=16,label='p95')
        ax.set_xticks(range(len(labels)),labels,rotation=60,ha='right',fontsize=7);ax.set(title=stage.replace('_',' '),ylabel='Milliseconds, batch one');ax.legend()
    if protocol['synthetic_smoke']:fig.suptitle('SYNTHETIC SMOKE — NOT BENCHMARK RESULTS',color='darkred')
    fig.tight_layout();fig.savefig(figures/'latency.png',dpi=160);fig.savefig(figures/'latency.pdf');plt.close(fig)
    meta=runs[0]['metadata'];lines=[f"# {'SYNTHETIC SMOKE — ' if protocol['synthetic_smoke'] else ''}{protocol['study']}",'',
        f"Device: {meta['runtime']['gpu']}; {protocol['config']['precision']}; batch 1; CPU threads {meta['runtime']['cpu_threads']}.",'',protocol['scope'],'',
        'latency_summary.csv contains pooled median/p95 and the range of per-round medians. Round variation is descriptive, not an independent-device confidence interval.',
        '', 'Stage medians must not be added: the end-to-end path is measured separately. Model-only uses one resident input; end-to-end cycles decoded images, including grayscale/crop/resize/polar conversion, tensor creation, synchronous upload, network and returned CPU logits.',
        '', 'memory.csv reports CUDA allocator peaks with model and one resident input. It does not measure total GPU memory, host RAM or energy. profiles.json contains instrumented operator/component timings collected AFTER benchmark samples; nested totals overlap and are not additive.',
        '', 'All execution variants use seed-42 checkpoints and one execution device. Inspect telemetry and round variation for thermal or clock drift. '+protocol['limits']]
    if protocol['config'].get('optimization'):
        from lpspecnet.inference_optimizations import analyze as analyze_optimizations
        lines+=analyze_optimizations(results,destination,protocol,reference,rows)
    (destination/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    m.write_json(destination/'analysis_manifest.json',{'created_at':m.now(),'protocol_sha256':m.digest(m.canonical(protocol)),
                'inputs':{'benchmark':runs[0]['completion_sha256']},'source_manifest':m.source_manifest()})
    print('Saved timing analysis:',destination);return destination


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run','_worker'])
    p.add_argument('--root',type=Path,default=m.REPO);p.add_argument('--study',required=True,type=m.safe_name)
    p.add_argument('--optimize',action='store_true',help='Six inference rewrites of two final training-check checkpoints; no fits')
    p.add_argument('--source-study',default=None);p.add_argument('--data-root',type=Path)
    p.add_argument('--device',default='cuda',choices=['cuda','cpu']);p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.command!='prepare' and a.optimize:p.error('--optimize is a preparation option; run reads the frozen protocol')
    if a.command=='prepare':prepare(a.root,a.study,a.source_study or ('outex_training_check_v1' if a.optimize else 'outex_squeezenet_224_v1'),a.smoke,a.optimize)
    else:
        if a.data_root is None:p.error('--data-root is required')
        (worker if a.command=='_worker' else run)(a.root,a.study,a.data_root,a.device)


if __name__=='__main__':main()
