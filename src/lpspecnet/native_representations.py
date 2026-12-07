"""Native-color matrix: frozen preparation, deterministic fits and compact evaluation."""
import argparse
import csv
import fcntl
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from lpspecnet import matched as m, native_data as d
from lpspecnet.models.lpspecnet import TextureClassifier
from lpspecnet.squeezenet_ablation import parameter_digest, convergence_metrics
from lpspecnet.kth_blurpool import reference_identity, RUNTIME_KEYS

KIND = 'native_representations_v1'
REFERENCES = ('outex_lpspecnet_representations_224_v1', 'outex_representations_224_v1')


def runtime(device):
    import torchvision
    return dict(m.runtime(device), torchvision=torchvision.__version__)


def build_model(job, classes):
    if job.get('component_package') in ('malware_full_factorial', 'image_full_factorial'):
        from lpspecnet.malware_matrix import build_model
        return build_model(job, classes)
    if job.get("component_package") in ("uiuc_both_on", "kth_rgb_both_on", "dtd_rgb_both_on", "eurosat_rgb_both_on", "cifar10_rgb_both_on"):
        from lpspecnet.uiuc_components import build_model as build_components
        return build_components(job, classes)
    if job['channels'] == 1 and job['backbone'] in ('lpspecnet', 'squeezenet1_1'):
        return m.build_job_model(job, classes)
    if job['backbone'] == 'lpspecnet':
        return TextureClassifier(num_classes=classes, in_channels=job['channels'], use_dsp=False,
                                 circular=False, blurpool=False, blurpool_stem=False)
    from torchvision.models import squeezenet1_1, resnet18
    if job['backbone'] == 'squeezenet1_1':
        return squeezenet1_1(weights=None, num_classes=classes)
    if job['backbone'] != 'resnet18':
        raise ValueError('Unregistered backbone.')
    model = resnet18(weights=None, num_classes=classes)
    if job['channels'] == 1:
        model.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        nn.init.kaiming_normal_(model.conv1.weight, mode='fan_out', nonlinearity='relu')
    return model


def outex_references(parent, manifest, config, smoke, check_source=False):
    from lpspecnet.matched_analysis import load_study as load_legacy
    from lpspecnet.representation_backbones import compatible_source
    controls, identities = [], {}
    for name in REFERENCES:
        path = Path(parent)/name
        protocol, original, runs = load_legacy(path)
        if original != manifest['legacy_manifest'] or protocol['synthetic_smoke'] != smoke:
            raise ValueError('Outex reference source/split identity differs.')
        for key in ('representations', 'seeds', 'image_size', 'epochs', 'batch_size', 'learning_rate', 'weight_decay', 'rotation_degrees'):
            if config[key] != protocol['config'][key]:
                raise ValueError(f'Outex reference recipe differs: {key}')
        if protocol['augmentation'] != 'none' or any(r['job']['circular'] or r['job']['blurpool'] for r in runs):
            raise ValueError('Outex references must be the bare-backbone controls.')
        if check_source:
            compatible_source(path)
        identities[name] = reference_identity(protocol, runs)
        controls.extend(runs)
    if len(controls) != 36:
        raise ValueError('Expected 36 frozen Outex controls.')
    return controls, identities


def prepare(root, study, data_root, config_path, smoke=False):
    root = Path(root); m.safe_name(study)
    cfg = config_path if isinstance(config_path, dict) else m.read_json(config_path)
    d.validate_config(cfg, smoke)
    if cfg['dataset']=='malwarebazaar' and not smoke and cfg.get('split_protocol')!='source_groups_v2':
        raise ValueError('Malware V1 holdouts are superseded; prepare V2 with configs/native_malware_grouped_224.json.')
    run_root, result_root = root/'runs'/study, root/'results'/study
    if run_root.exists() or result_root.exists():
        raise FileExistsError('Study exists; never overwrite prepared or completed studies.')
    manifest = d.inspect_data(data_root, cfg, smoke)
    jobs = d.study_jobs(cfg)
    if any(len(d.partition_records(manifest, job, 'train')) < cfg['batch_size'] for job in jobs):
        raise ValueError('Training partition smaller than one complete batch.')
    source = m.source_manifest()
    environment = runtime(torch.device('cpu'))
    software = {k: environment[k] for k in RUNTIME_KEYS if k not in ('device', 'deterministic_algorithms')}
    references = {}
    if cfg['dataset'] == 'outex' and not smoke and cfg.get('experiment') != 'remaining_components_v1':
        controls, references = outex_references(root/'results', manifest, cfg, smoke, check_source=True)
        if any(any(r['metadata']['runtime'][k] != v for k, v in software.items()) for r in controls):
            raise ValueError('Outex preparation software differs from frozen controls.')
    component_references = None
    if cfg.get("experiment") in ("uiuc_polar_components_gray_224_v1", "kth_polar_components_rgb_224_v1", "dtd_polar_components_rgb_224_v1"):
        from lpspecnet.uiuc_components import prepare_reference
        component_references = prepare_reference(root, manifest, cfg, smoke, software)
    protocol = dict(schema=1, kind=KIND, study=study, config=cfg, created_at=m.now(), synthetic_smoke=smoke,
                    git=m.git_info(), manifest_sha256=m.digest(m.canonical(manifest)),
                    source_sha256=m.digest(m.canonical(source)), software=software, references=references,
                    selection='fixed_final_epoch; validation diagnostics only; no test selection', augmentation='none',
                    normalization='global per-image min/max across channels after representation; per-channel spatial FFT only',
                    geometry='native decode; center-square crop; bilinear resize; representation; synthetic rotations use REFLECT_101',
                    primary='native balanced accuracy; DTD excludes test identities in train/val and repeated test identities',
                    limitations='fixed recipe, not separately tuned optima; overlapping partitions; descriptive variability only')
    if cfg["dataset"] == "eurosat":
        from lpspecnet.eurosat import preflight
        protocol.update(geometry="native RGB 64x64 decode without resize/crop; representation; synthetic rotations use REFLECT_101",
                        primary="native balanced accuracy on all 5400 published test images",
                        limitations="three seeds share one published image split; no geographic holdout or tuned-optimum claim",
                        dataset_verification=manifest["verification"],
                        model_preflight=preflight(data_root, manifest, cfg))
    if cfg["dataset"] == "cifar10":
        from lpspecnet.eurosat import preflight
        protocol.update(geometry="native RGB 32x32 binary decode without resize/crop; representation; synthetic rotations use REFLECT_101",
                        primary="native balanced accuracy on all 10000 official test images",
                        limitations="three seeds share one 45000/5000/10000 split; known CIFAR near duplicates are not removed; stock backbone downsampling, not tuned CIFAR optima; singleton BlurPool axes use replication",
                        dataset_verification=manifest['verification'],
                        model_preflight=preflight(data_root, manifest, cfg))
    if cfg['dataset'] in ('ucmerced', '1200tex', 'aid'):
        from lpspecnet.full_images import preflight
        protocol.update(primary='native class-balanced accuracy on the frozen duplicate-screened test set',
                        limitations='three initialization seeds share one split; no geographic holdout for aerial data; leaf-grouped split for 1200Tex',
                        dataset_verification=manifest['verification'],
                        model_preflight=preflight(data_root, manifest, cfg))
    if cfg['dataset'] == 'malwarebazaar':
        from lpspecnet.malware_matrix import preflight
        protocol.update(geometry='job encoding: complete grayscale byte raster PIL bilinear resize to 224x224, no crop; OR full decoded adjacent-byte counts, log1p/max scaled to 255 then OpenCV linear resize 256 to224; then representation',
                        primary='native family balanced accuracy; ordinary accuracy and macro F1 also reported',
                        limitations='filtered cohort; source-near-duplicate group holdouts in V2, historical image splits in V1; aligned-byte grouping is not semantic or chronological independence; resize is lossy; stock single-image heads, not prior MIL/GroupNorm model',
                        split_protocol=cfg.get('split_protocol','historical_file_splits_v1'),
                        dataset_verification=dict(reference_sha256=manifest['reference_sha256'],files=len(manifest['records'])),
                        model_preflight=preflight(cfg, len(manifest['classes'])))
    if cfg.get('experiment') == 'remaining_components_v1':
        from lpspecnet.component_backfill import preflight, verify_controls
        protocol['backfill'] = verify_controls(root/'results', cfg, manifest, software)
        protocol['backfill']['model_checks'] = preflight(cfg, manifest, protocol['backfill'])
    if component_references is not None:
        protocol['component_references'] = component_references
    run_root.mkdir(parents=True); provenance = result_root/'provenance'; provenance.mkdir(parents=True)
    for name, obj in [('protocol.json', protocol), ('manifest.json', manifest), ('jobs.json', jobs), ('source_manifest.json', source)]:
        m.write_json(run_root/name, obj); m.write_json(provenance/name, obj)
    with zipfile.ZipFile(provenance/'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in source:
            archive.write(m.REPO/path, path)
    reused = len(jobs) if component_references is not None else len(references)*18
    reused = protocol.get("backfill", {}).get("completed_controls", reused)
    print(f"Prepared {study}: {len(jobs)} NEW fits, {cfg['color_mode']}, {reused} reused controls; smoke={smoke}")
    return protocol, manifest, jobs


@torch.no_grad()
def predict(model, inputs, device, batch_size):
    logits = np.concatenate([model(torch.from_numpy(np.ascontiguousarray(inputs[i:i+batch_size])).to(device)).cpu().numpy()
                             for i in range(0, len(inputs), batch_size)])
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite predictions.')
    return logits


def score(predicted, labels, classes):
    return np.stack([(predicted[:, labels == c] == c).mean(1) for c in range(classes)], axis=1).mean(1)


def clean_metrics(model, inputs, labels, device, batch_size):
    was_training = model.training; model.eval()
    try:
        logits = torch.from_numpy(predict(model, inputs, device, batch_size))
        y = torch.as_tensor(labels, dtype=torch.long).cpu()
        pred = logits.argmax(1).numpy()
        return dict(loss=float(nn.functional.cross_entropy(logits, y)), accuracy=float((pred == y.numpy()).mean()),
                    balanced_accuracy=float(score(pred[None], y.numpy(), logits.shape[1])[0]))
    finally:
        model.train(was_training)


def train_epoch(model, loader, optimizer, device):
    model.train(); loss_sum = 0.; correct = count = 0
    for x, y in loader:
        x = x.to(device); y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x); loss = nn.functional.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss.')
        loss.backward()
        if not torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all():
            raise FloatingPointError('Nonfinite gradient.')
        optimizer.step(); count += len(y); loss_sum += loss.item()*len(y)
        correct += int((logits.argmax(1) == y).sum())
    return loss_sum/count, correct/count


def evaluate(model, data_root, manifest, config, job, device, destination):
    model.eval(); records = d.partition_records(manifest, job, 'test')
    labels = np.array([r['label'] for r in records], dtype=np.int64)
    ids = np.array([r['id'] for r in records]); primary_ids = set(manifest['partitions'][job['partition']]['primary_test'])
    mask = np.array([p in primary_ids for p in ids])
    conditions = [dict(angle=a, dx=0, dy=0) for a in config['rotation_degrees']]
    predictions = []
    # Stream preprocessing by batch: RGB test sweeps never materialize all angles or all logits.
    for condition in conditions:
        pieces = []
        for i in range(0, len(records), config['batch_size']):
            arrays = np.stack([d.represent(m.physical_transform(d.load_image(data_root, r, config), **condition), job['representation'])
                               for r in records[i:i+config['batch_size']]])
            pieces.append(predict(model, arrays, device, config['batch_size']).argmax(1))
        predictions.append(np.concatenate(pieces))
    predicted = np.stack(predictions).astype(np.min_scalar_type(len(manifest['classes'])-1))
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination/'physical.npz', predictions=predicted, labels=labels, source_ids=ids,
                        native_angles=np.array([r['acquisition_angle'] for r in records]), primary_mask=mask)
    m.write_json(destination/'physical_conditions.json', conditions)
    metrics = {name:dict(balanced_accuracy=score(predicted[:, keep], labels[keep], len(manifest['classes'])).tolist(),
                        accuracy=(predicted[:, keep] == labels[keep]).mean(1).tolist(),
                        prediction_consistency=(predicted[:, keep] == predicted[0, keep]).mean(1).tolist(), images=int(keep.sum()))
               for name, keep in [('primary', mask), ('official', np.ones(len(ids), dtype=bool))]}
    m.write_json(destination/'metrics.json', metrics)


def write_history(path, history):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
    temporary.replace(path)


def run(root, study, job_index, data_root, device_name='cuda', resume=False, num_workers=0):
    root = Path(root); m.safe_name(study); base = root/'runs'/study; result = root/'results'/study
    protocol = m.read_json(base/'protocol.json'); cfg = protocol['config']; d.validate_config(cfg, protocol['synthetic_smoke'])
    manifest, jobs = m.read_json(base/'manifest.json'), m.read_json(base/'jobs.json')
    for name in ('protocol.json', 'manifest.json', 'jobs.json', 'source_manifest.json'):
        if m.read_json(base/name) != m.read_json(result/'provenance'/name):
            raise ValueError('Run/result provenance differs.')
    if (protocol['kind'] != KIND or m.digest(m.canonical(manifest)) != protocol['manifest_sha256']
            or m.digest(m.canonical(m.source_manifest())) != protocol['source_sha256'] or jobs != d.study_jobs(cfg)):
        raise ValueError('Frozen source, dataset manifest or jobs changed; use a new study, never bypass.')
    if not 0 <= job_index < len(jobs):
        raise ValueError('Invalid job index.')
    d.verify_data(data_root, manifest)
    job = jobs[job_index]; directory = base/job['run_id']; destination = result/job['run_id']
    input_cfg = dict(cfg, encoding=job['encoding']) if cfg['dataset']=='malwarebazaar' else cfg
    if directory.exists() and not resume:
        raise FileExistsError('Run exists; inspect and explicitly resume.')
    directory.mkdir(exist_ok=True)
    with (directory/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = directory/'status.json'
        if status.exists() and m.read_json(status)['state'] == 'complete':
            raise FileExistsError('Completed runs are immutable.')
        try:
            device = torch.device(device_name)
            if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
                raise ValueError('Use CPU for smoke or available CUDA for cluster training.')
            if not protocol['synthetic_smoke'] and device.type != 'cuda':
                raise ValueError('Real fits require CUDA; CPU is for explicit synthetic smoke checks.')
            torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
            cv2.setNumThreads(1); random.seed(job['seed']); np.random.seed(job['seed']); torch.manual_seed(job['seed'])
            if device.type == 'cuda': torch.cuda.manual_seed_all(job['seed'])
            model = build_model(job, len(manifest['classes']))
            meta = dict(schema=1, job=job, protocol=protocol, protocol_sha256=m.digest(m.canonical(protocol)),
                        initial_state_sha256=m.model_digest(model), initial_parameters_sha256=parameter_digest(model),
                        parameters=sum(p.numel() for p in model.parameters()), runtime=runtime(device),
                        data_root_on_execution_host=str(Path(data_root).resolve()),
                        train_images=len(manifest['partitions'][job['partition']]['train']),
                        updates_per_epoch=len(manifest['partitions'][job['partition']]['train'])//cfg['batch_size'])
            if cfg.get("experiment") in ("uiuc_polar_components_gray_224_v1", "kth_polar_components_rgb_224_v1", "dtd_polar_components_rgb_224_v1"):
                from lpspecnet.uiuc_components import validate_metadata
                validate_metadata(protocol, meta)
            if 'backfill' in protocol:
                pair = f"{job['backbone']}/{job['seed']}"
                if meta['initial_parameters_sha256'] != protocol['backfill']['initial'][pair]:
                    raise ValueError(f'Unmatched control initialization for {pair}.')
            if any(meta['runtime'][k] != v for k, v in protocol['software'].items()):
                raise ValueError('Training software differs from preparation.')
            if (directory/'metadata.json').exists():
                old = m.read_json(directory/'metadata.json')
                for key in ('protocol_sha256', 'initial_state_sha256', 'job'):
                    if old[key] != meta[key]: raise ValueError(f'Resume mismatch: {key}')
                for key in (*RUNTIME_KEYS, 'gpu'):
                    if old['runtime'][key] != meta['runtime'][key]: raise ValueError(f'Resume runtime mismatch: {key}')
            else:
                m.write_json(directory/'metadata.json', meta)
                (directory/'environment.txt').write_text(subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True).stdout)
            with (directory/'attempts.jsonl').open('ab') as f:
                f.write(m.canonical(dict(started_at=m.now(), resume=resume, runtime=runtime(device)))+b'\n')
            m.write_json(status, dict(state='training', updated_at=m.now())); model.to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'])
            generator = torch.Generator().manual_seed(job['seed']); history = []; checkpoint = directory/'last.pt'
            if resume and checkpoint.exists():
                state = torch.load(checkpoint, map_location='cpu', weights_only=True)
                if state['protocol_sha256'] != meta['protocol_sha256'] or state['job'] != job:
                    raise ValueError('Checkpoint identity mismatch.')
                model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
                history = state['history']; torch.set_rng_state(state['torch_rng']); generator.set_state(state['loader_rng'])
                if device.type == 'cuda': torch.cuda.set_rng_state_all(state['cuda_rng'])
            if len(history) < cfg['epochs']:
                records = d.partition_records(manifest, job, 'train')
                arrays = d.inputs(data_root, records, input_cfg, job['representation']); labels = torch.tensor([r['label'] for r in records])
                loader = DataLoader(TensorDataset(torch.from_numpy(arrays), labels), batch_size=cfg['batch_size'], shuffle=True,
                                    generator=generator, drop_last=True, num_workers=num_workers, pin_memory=device.type == 'cuda')
                val = d.partition_records(manifest, job, 'val')
                val_arrays = d.inputs(data_root, val, input_cfg, job['representation']) if val else None
                for epoch in range(len(history)+1, cfg['epochs']+1):
                    start = time.perf_counter(); lr = optimizer.param_groups[0]['lr']
                    loss, accuracy = train_epoch(model, loader, optimizer, device); scheduler.step()
                    clean = clean_metrics(model, arrays, labels, device, cfg['batch_size'])
                    row = dict(epoch=epoch, train_loss=loss, train_accuracy=accuracy, learning_rate=lr,
                               eval_train_loss=clean['loss'], eval_train_accuracy=clean['accuracy'])
                    if val:
                        metrics = clean_metrics(model, val_arrays, [r['label'] for r in val], device, cfg['batch_size'])
                        row.update(val_loss=metrics['loss'], val_accuracy=metrics['accuracy'], val_balanced_accuracy=metrics['balanced_accuracy'])
                    row['seconds'] = time.perf_counter()-start; history.append(row)
                    m.save_checkpoint(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        history=history, protocol_sha256=meta['protocol_sha256'], job=job, torch_rng=torch.get_rng_state(),
                        loader_rng=generator.get_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else []))
                    write_history(directory/'history.csv', history)
                    print(f"{job['run_id']} epoch {epoch}/{cfg['epochs']} loss={loss:.5f} train_acc={accuracy:.4f}", flush=True)
                del arrays, loader, val_arrays
            write_history(directory/'history.csv', history)
            m.write_json(status, dict(state='evaluating', updated_at=m.now()))
            evaluate(model, data_root, manifest, input_cfg, job, device, destination)
            meta.update(checkpoint_sha256=m.digest(checkpoint.read_bytes()), final_state_sha256=m.model_digest(model), completed_at=m.now())
            m.write_json(destination/'metadata.json', meta)
            for name in ('history.csv', 'environment.txt', 'attempts.jsonl'): shutil.copy2(directory/name, destination/name)
            artifacts = {p.name:m.digest(p.read_bytes()) for p in destination.iterdir() if p.is_file() and p.name != 'complete.json'}
            m.write_json(destination/'complete.json', dict(state='complete', artifacts=artifacts, completed_at=m.now()))
            m.write_json(status, dict(state='complete', updated_at=m.now()))
        except BaseException as error:
            m.write_json(status, dict(state='failed', error=str(error), updated_at=m.now()))
            (directory/'failure.txt').write_text(traceback.format_exc()); raise


def load_study(results):
    results = Path(results); provenance = results/'provenance'
    protocol = m.read_json(provenance/'protocol.json'); cfg = protocol['config']; d.validate_config(cfg, protocol['synthetic_smoke'])
    manifest = m.read_json(provenance/'manifest.json'); jobs = m.read_json(provenance/'jobs.json')
    if (protocol['kind'] != KIND or m.digest(m.canonical(manifest)) != protocol['manifest_sha256']
            or m.digest(m.canonical(m.read_json(provenance/'source_manifest.json'))) != protocol['source_sha256']
            or jobs != d.study_jobs(cfg)):
        raise ValueError('Invalid frozen native study provenance.')
    d.validate_partitions(manifest)
    if cfg["dataset"] == "eurosat":
        from lpspecnet.eurosat import validate_manifest
        validate_manifest(manifest, protocol["synthetic_smoke"])
    if cfg["dataset"] == "cifar10":
        from lpspecnet.cifar10 import validate_manifest
        validate_manifest(manifest, protocol["synthetic_smoke"])
    if cfg['dataset'] in ('ucmerced', '1200tex', 'aid'):
        from lpspecnet.full_images import validate_manifest
        validate_manifest(manifest)
    if cfg['dataset'] == 'malwarebazaar':
        from lpspecnet.malware_matrix import validate_manifest
        validate_manifest(manifest, protocol['synthetic_smoke'])
    loaded, initial, environment = [], {}, None
    for job in jobs:
        directory = results/job['run_id']; complete = m.read_json(directory/'complete.json')
        required = {'metadata.json','history.csv','environment.txt','attempts.jsonl','physical.npz','physical_conditions.json','metrics.json'}
        if complete['state'] != 'complete' or not required <= set(complete['artifacts']):
            raise ValueError('Incomplete native fit.')
        for name, sha in complete['artifacts'].items():
            if Path(name).name != name or m.digest((directory/name).read_bytes()) != sha:
                raise ValueError('Corrupt result artifact.')
        meta = m.read_json(directory/'metadata.json')
        if meta['job'] != job or meta['protocol_sha256'] != m.digest(m.canonical(protocol)):
            raise ValueError('Mixed job/protocol.')
        if cfg.get("experiment") in ("uiuc_polar_components_gray_224_v1", "kth_polar_components_rgb_224_v1", "dtd_polar_components_rgb_224_v1"):
            from lpspecnet.uiuc_components import validate_metadata
            validate_metadata(protocol, meta)
        if any(meta['runtime'][k] != v for k, v in protocol['software'].items()):
            raise ValueError('Training runtime differs from preparation.')
        current = {k:meta['runtime'][k] for k in RUNTIME_KEYS}
        if environment is not None and environment != current: raise ValueError('Mixed training runtimes.')
        environment = current
        key = (job['backbone'], job['seed'])
        if key in initial and initial[key] != meta['initial_parameters_sha256']: raise ValueError('Paired initializations differ.')
        initial[key] = meta['initial_parameters_sha256']
        with (directory/'history.csv').open() as f: history = list(csv.DictReader(f))
        if [int(h['epoch']) for h in history] != list(range(1, cfg['epochs']+1)): raise ValueError('Incomplete history.')
        convergence_metrics(history)
        if manifest['partitions'][job['partition']]['val']:
            for row in history:
                values = [float(row[k]) for k in ('val_loss','val_accuracy','val_balanced_accuracy')]
                if not np.isfinite(values).all() or values[0] < 0 or any(not 0 <= v <= 1 for v in values[1:]):
                    raise ValueError('Invalid validation diagnostics.')
        conditions = m.read_json(directory/'physical_conditions.json')
        if conditions != [dict(angle=a, dx=0, dy=0) for a in cfg['rotation_degrees']]: raise ValueError('Different rotation conditions.')
        records = d.partition_records(manifest, job, 'test'); labels = np.array([r['label'] for r in records]); ids = np.array([r['id'] for r in records])
        primary_ids = set(manifest['partitions'][job['partition']]['primary_test'])
        keep = np.array([p in primary_ids for p in ids])
        with np.load(directory/'physical.npz', allow_pickle=False) as z:
            pred = z['predictions']
            if (not np.array_equal(z['labels'], labels) or not np.array_equal(z['source_ids'], ids)
                    or not np.array_equal(z['native_angles'], [r['acquisition_angle'] for r in records])
                    or not np.array_equal(z['primary_mask'], keep) or pred.shape != (len(conditions), len(ids))
                    or pred.dtype.kind not in 'iu' or np.any(pred >= len(manifest['classes'])) or np.any(pred < 0)):
                raise ValueError('Invalid prediction identity, shape, classes or scoring mask.')
        suites = {name:dict(conditions=conditions, predicted=pred[:, mask], labels=labels[mask], source_ids=ids[mask],
                           balanced=score(pred[:, mask], labels[mask], len(manifest['classes'])),
                           consistency=(pred[:, mask] == pred[0, mask]).mean(1))
                  for name, mask in [('physical', keep), ('official', np.ones(len(ids), dtype=bool))]}
        loaded.append(dict(job=job, metadata=meta, history=history, suites=suites, completion_sha256=m.digest((directory/'complete.json').read_bytes())))
    return protocol, manifest, loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__); commands = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare','run'):
        p = commands.add_parser(name); p.add_argument('--root', type=Path, default=m.REPO)
        p.add_argument('--study', required=True, type=m.safe_name); p.add_argument('--data-root', required=True, type=Path)
        if name == 'prepare':
            p.add_argument('--config', required=True, type=Path); p.add_argument('--smoke', action='store_true')
        else:
            p.add_argument('--job-index', required=True, type=int); p.add_argument('--device', default='cuda')
            p.add_argument('--resume', action='store_true'); p.add_argument('--num-workers', type=int, default=0)
    a = parser.parse_args()
    if a.command == 'prepare': prepare(a.root, a.study, a.data_root, a.config, a.smoke)
    else: run(a.root, a.study, a.job_index, a.data_root, a.device, a.resume, a.num_workers)


if __name__ == '__main__': main()
