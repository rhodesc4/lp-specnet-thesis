"""UIUC grayscale and KTH/DTD RGB both-ON fits paired with frozen bare-backbone controls."""
import ast
from itertools import combinations
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from lpspecnet import matched as m, native_data as d, native_representations as n
from lpspecnet.kth_blurpool import reference_identity, RUNTIME_KEYS
from lpspecnet.models.lpspecnet import CircularConv2d, BlurPool2d
from lpspecnet.squeezenet_ablation import parameter_digest, convergence_metrics

EXPERIMENT = 'uiuc_polar_components_gray_224_v1'
REFERENCE = 'uiuc_representations_gray_224_v1'
REPS = ('spatial_ordinarypolar', 'fourier_logpolar')
BACKBONES = ('lpspecnet', 'squeezenet1_1', 'resnet18')
KTH_EXPERIMENT = 'kth_polar_components_rgb_224_v1'
KTH_REFERENCE = 'kth_representations_rgb_224_v1'
DTD_EXPERIMENT = 'dtd_polar_components_rgb_224_v1'
DTD_REFERENCE = 'dtd_representations_rgb_224_v1'


def settings(config):
    if config.get('experiment') == EXPERIMENT and config['dataset'] == 'uiuc':
        return REFERENCE, 'uiuc_both_on', 1, [str(s) for s in range(10)]
    if config.get('experiment') == KTH_EXPERIMENT and config['dataset'] == 'kth':
        return KTH_REFERENCE, 'kth_rgb_both_on', 3, list('abcd')
    if config.get('experiment') == DTD_EXPERIMENT and config['dataset'] == 'dtd':
        return DTD_REFERENCE, 'dtd_rgb_both_on', 3, [str(s) for s in range(1, 11)]
    raise ValueError('Expected the fixed UIUC grayscale or KTH/DTD RGB component recipe.')


def reference_config(config):
    cfg = {k:v for k,v in config.items() if k != 'experiment'}
    cfg['representations'] = m.read_json(m.REPO/f"configs/native_{config['dataset']}_224.json")['representations']
    return cfg


def validate_config(config, smoke=False):
    settings(config)
    d.validate_config(reference_config(config), smoke)
    expected = dict(reference_config(config), experiment=config['experiment'], representations=list(REPS))
    if config != expected:
        raise ValueError('Use the fixed SP/FLP both-ON configuration.')


class AngularMaxPool(nn.Module):
    """Preserve the stock radial max-pool boundary while wrapping angular rows."""
    def __init__(self, pool):
        super().__init__()
        self.pool = pool
        self.pool.padding = 0

    def forward(self, x):
        x = F.pad(x, (0, 0, 1, 1), mode='circular')
        return self.pool(F.pad(x, (1, 1, 0, 0), value=float('-inf')))


def build_model(job, classes):
    if (job['channels'] not in (1, 3) or not (job['circular'] and job['blurpool'])
            or job['backbone'] not in BACKBONES or job['representation'] not in REPS):
        raise ValueError('Expected SP/FLP with one or three channels and both components ON.')
    if job['channels'] == 1 and job['backbone'] != 'resnet18':
        return m.build_job_model(job, classes)
    if job['backbone'] == 'lpspecnet':
        from lpspecnet.models.lpspecnet import TextureClassifier
        return TextureClassifier(num_classes=classes, in_channels=3, use_dsp=False,
                                 circular=True, blurpool=True, blurpool_stem=True)
    bare = {k:v for k,v in job.items() if k != 'component_package'}
    model = n.build_model(dict(bare, circular=False, blurpool=False), classes)
    # Preserve initialized tensors and RNG: only boundaries and subsampling change.
    with torch.random.fork_rng(devices=[]):
        if job['backbone'] == 'squeezenet1_1':
            model.features[0].stride = (1, 1)
            model.features[1] = nn.Sequential(model.features[1], BlurPool2d(64, circular=True))
            for index, channels in ((2, 64), (5, 128), (8, 256)):
                pool = model.features[index]
                pool.stride = 1
                model.features[index] = nn.Sequential(pool, BlurPool2d(channels, circular=True))
        else:
            model.conv1.stride = (1, 1)
            model.relu = nn.Sequential(model.relu, BlurPool2d(64, circular=True))
            model.maxpool.stride = 1
            model.maxpool = nn.Sequential(AngularMaxPool(model.maxpool), BlurPool2d(64, circular=True))
            for layer in (model.layer2, model.layer3, model.layer4):
                block = layer[0]
                block.conv1.stride = (1, 1)
                block.conv2 = nn.Sequential(BlurPool2d(block.conv1.out_channels, circular=True), block.conv2)
                projection = block.downsample
                projection[0].stride = (1, 1)
                block.downsample = nn.Sequential(BlurPool2d(projection[0].in_channels, circular=True), *projection)
        def wrap(module):
            for name, child in list(module.named_children()):
                if isinstance(child, nn.Conv2d) and child.padding != (0, 0):
                    wrapper = CircularConv2d(child.in_channels, child.out_channels, child.kernel_size[0], stride=child.stride)
                    child.padding = (0, 0)
                    wrapper.conv = child
                    setattr(module, name, wrapper)
                else:
                    wrap(child)
        wrap(model)
    return model


def compatible_source(reference):
    """Only permit the explicit component dispatch, validation and reporting additions."""
    provenance = Path(reference)/'provenance'
    source = m.read_json(provenance/'source_manifest.json')
    guard = ast.parse('''if cfg.get("experiment") == "uiuc_polar_components_gray_224_v1":
    from lpspecnet.uiuc_components import validate_metadata
    validate_metadata(protocol, meta)
''').body[0]
    dispatch = ast.parse('''if job.get("component_package") == "uiuc_both_on":
    from lpspecnet.uiuc_components import build_model as build_components
    return build_components(job, classes)
''').body[0]
    guards = [guard, dispatch]
    for original, expanded in ((guard, '("uiuc_polar_components_gray_224_v1", "kth_polar_components_rgb_224_v1")'), (dispatch, '("uiuc_both_on", "kth_rgb_both_on")'),
                               (guard, '("uiuc_polar_components_gray_224_v1", "kth_polar_components_rgb_224_v1", "dtd_polar_components_rgb_224_v1")'), (dispatch, '("uiuc_both_on", "kth_rgb_both_on", "dtd_rgb_both_on")')):
        clone = ast.parse(ast.unparse(original)).body[0]
        clone.test.ops = [ast.In()]
        clone.test.comparators = [ast.parse(expanded, mode='eval').body]
        guards.append(clone)
    permitted = {ast.dump(node) for node in guards}
    class RemoveGuard(ast.NodeTransformer):
        def visit_If(self, node):
            if ast.dump(node) in permitted:
                return None
            return self.generic_visit(node)
    allowed = {'src/lpspecnet/native_data.py': {'validate_config', 'study_jobs'},
               'src/lpspecnet/native_representations.py': {'prepare'}}
    with zipfile.ZipFile(provenance/'source_snapshot.zip') as archive:
        if sorted(archive.namelist()) != sorted(source):
            raise ValueError('Reference snapshot file list differs.')
        for path, sha in source.items():
            old = archive.read(path)
            if m.digest(old) != sha: raise ValueError('Corrupt reference source snapshot.')
            if not path.startswith('src/') or path in {'src/lpspecnet/native_analysis.py', 'src/lpspecnet/uiuc_components.py'}:
                continue
            new = (m.REPO/path).read_bytes()
            if path in allowed:
                trees = [ast.parse(x) for x in (old, new)]
                for tree in trees:
                    RemoveGuard().visit(tree)
                    tree.body = [x for x in tree.body if not (isinstance(x, ast.FunctionDef) and x.name in allowed[path])]
                if ast.dump(trees[0]) != ast.dump(trees[1]):
                    raise ValueError(f'Shared numerical source changed: {path}')
            elif m.digest(new) != sha:
                raise ValueError(f'Shared numerical source changed: {path}')
    return dict(reference_source_sha256=m.digest(m.canonical(source)), checked='snapshot hashes; unchanged numerical source except exact component dispatch/metadata guards; registration, preparation and native reporting excluded')


def references(parent, manifest, config, smoke):
    reference, _, channels, groups = settings(config)
    path = Path(parent)/reference
    protocol, original, all_runs = n.load_study(path)
    if (protocol['config'] != reference_config(config) or protocol['synthetic_smoke'] != smoke
            or protocol['augmentation'] != 'none' or original != manifest):
        raise ValueError('Reference recipe, source images or partitions differ.')
    controls = [r for r in all_runs if r['job']['representation'] in REPS]
    expected = {(b, rep, str(s)) for b in BACKBONES for rep in REPS for s in groups}
    if len(controls) != len(expected) or {(r['job']['backbone'],r['job']['representation'],r['job']['partition']) for r in controls} != expected:
        raise ValueError(f'Expected {len(expected)} paired OFF controls from the complete {reference} study.')
    initial, environment = {}, None
    for run in controls:
        job, meta = run['job'], run['metadata']
        if job['circular'] or job['blurpool'] or job['channels'] != channels:
            raise ValueError('Reference components must be OFF with the registered channels.')
        init = {key:meta[key] for key in ('initial_parameters_sha256','parameters')}
        if job['backbone'] in initial and initial[job['backbone']] != init:
            raise ValueError('Reference initial parameters differ across paired splits/inputs.')
        initial[job['backbone']] = init
        software = {k:meta['runtime'][k] for k in RUNTIME_KEYS}
        if environment is not None and software != environment:
            raise ValueError('Mixed reference software or device settings.')
        environment = software
    return controls, dict(references={reference:reference_identity(protocol, controls)}, runtime=environment, initialization=initial)


def prepare_reference(root, manifest, config, smoke, software):
    reference, _, _, _ = settings(config)
    controls, contract = references(Path(root)/'results', manifest, config, smoke)
    if any(contract['runtime'][k] != v for k,v in software.items()):
        raise ValueError('Preparation software differs from completed OFF controls; restore that environment.')
    source_check = compatible_source(Path(root)/'results'/reference)
    with torch.random.fork_rng(devices=[]):
        for backbone in BACKBONES:
            job = next(j for j in d.study_jobs(config) if j['backbone'] == backbone)
            torch.manual_seed(job['seed']); model = n.build_model(job, len(manifest['classes']))
            actual = dict(parameters=sum(p.numel() for p in model.parameters()), initial_parameters_sha256=parameter_digest(model))
            if actual != contract['initialization'][backbone]:
                raise ValueError(f'Component adaptation changed initialized learned parameters: {backbone}')
    return dict(contract, source_compatibility=source_check)


def validate_metadata(protocol, meta):
    _, package, channels, _ = settings(protocol['config'])
    contract = protocol.get('component_references')
    if not contract: raise ValueError('Missing frozen component reference contract.')
    job = meta['job']
    if (job.get('component_package') != package or not (job['circular'] and job['blurpool'])
            or job['channels'] != channels or job['representation'] not in REPS or job['backbone'] not in BACKBONES):
        raise ValueError('Invalid component cell.')
    if any(meta[k] != v for k,v in contract['initialization'][job['backbone']].items()):
        raise ValueError('New/reference learned initialization or parameter count differs.')
    if any(meta['runtime'][k] != v for k,v in contract['runtime'].items()):
        raise ValueError('New/reference training runtime differs.')


def comparison_runs(results, protocol, manifest, runs):
    controls, current = references(Path(results).parent, manifest, protocol['config'], protocol['synthetic_smoke'])
    if any(protocol['component_references'].get(k) != v for k,v in current.items()):
        raise ValueError('OFF controls changed after preparation.')
    for run in runs: validate_metadata(protocol, run['metadata'])
    return controls + list(runs)


def analyze(results, analysis_id, protocol, manifest, runs):
    combined = comparison_runs(results, protocol, manifest, runs)
    _, _, _, groups = settings(protocol['config'])
    destination = Path(results)/'analysis'/m.safe_name(analysis_id)
    return render_comparison(destination, protocol, combined, groups)


def render_comparison(destination, protocol, combined, groups):
    from lpspecnet.matched_analysis import csv_file
    import matplotlib.pyplot as plt
    dataset_label = 'UIUC · grayscale' if protocol['config']['dataset'] == 'uiuc' else protocol['config']['dataset'].upper()+' · RGB'
    destination = Path(destination)
    if destination.exists(): raise FileExistsError('Analysis exists; choose a new ID.')
    figures = destination/'figures'; figures.mkdir(parents=True)
    metrics, curves, convergence = [], [], []
    indexed = {}
    for run in combined:
        job = run['job']; data = run['suites']['physical']; on = job['circular'] and job['blurpool']
        group = str(job['seed']) if protocol['config']['dataset'] in ('eurosat','cifar10') else job['partition']
        key = (job['backbone'],job['representation'],on,group); indexed[key] = run
        identity = dict(study=run['metadata']['protocol']['study'],run_id=job['run_id'],backbone=job['backbone'],
                        representation=job['representation'],components_on=on,split=group,seed=job['seed'],reused_control=run['metadata']['protocol']['study'] != protocol['study'])
        metrics.append(dict(identity,native=float(data['balanced'][0]),worst_rotation=float(data['balanced'].min()),
                            mean_rotation=float(data['balanced'].mean()),official_native=float(run['suites'].get('official',data)['balanced'][0]),parameters=run['metadata']['parameters'],gpu=run['metadata']['runtime']['gpu']))
        convergence.append(dict(identity,**convergence_metrics(run['history'])))
        for i,condition in enumerate(data['conditions']):
            curves.append(dict(identity,**condition,balanced_accuracy=float(data['balanced'][i]),prediction_consistency=float(data['consistency'][i])))
    aggregate=[]; paired=[]; model_pairs=[]
    by={(x['backbone'],x['representation'],x['components_on'],x['split']):x for x in metrics}
    keys=('native','worst_rotation','mean_rotation')
    if protocol['config']['dataset'] == 'dtd': keys += ('official_native',)
    for b in BACKBONES:
        for rep in REPS:
            for on in (False,True):
                for metric in keys:
                    v=[by[b,rep,on,g][metric] for g in groups]
                    aggregate.append(dict(backbone=b,representation=rep,components_on=on,metric=metric,mean=float(np.mean(v)),descriptive_sd=float(np.std(v,ddof=1)),n_splits=len(groups)))
        for g in groups:
            sp0,sp1,flp0,flp1=[by[b,rep,on,g] for rep in REPS for on in (False,True)]
            for label,a,z in [('SP_package_gain',sp1,sp0),('FLP_package_gain',flp1,flp0),('FLP_minus_SP_OFF',flp0,sp0),('FLP_minus_SP_ON',flp1,sp1)]:
                paired.append(dict(backbone=b,split=g,contrast=label,**{k+'_pp':100*(a[k]-z[k]) for k in keys}))
            paired.append(dict(backbone=b,split=g,contrast='package_interaction',**{k+'_pp':100*((flp1[k]-flp0[k])-(sp1[k]-sp0[k])) for k in keys}))
    for a,b in combinations(BACKBONES,2):
        for rep in REPS:
            for on in (False,True):
                for g in groups:
                    model_pairs.append(dict(left=a,right=b,representation=rep,components_on=on,split=g,
                                            **{k+'_pp':100*(by[a,rep,on,g][k]-by[b,rep,on,g][k]) for k in keys}))
    for name,rows in [('per_run_metrics',metrics),('aggregate_metrics',aggregate),('paired_component_differences',paired),
                      ('paired_backbone_differences',model_pairs),('convergence',convergence),('transformation_metrics',curves)]:
        csv_file(destination/f'{name}.csv',rows)
    labels={REPS[0]:'Spatial ordinary polar',REPS[1]:'Fourier log-polar'}
    model_names={'lpspecnet':'LP-SpecNet','squeezenet1_1':'SqueezeNet 1.1','resnet18':'ResNet-18'}
    def save(fig,name,title):
        prefix='SYNTHETIC SMOKE — ' if protocol['synthetic_smoke'] else ''
        fig.suptitle(prefix+dataset_label+' · no augmentation · '+title)
        fig.tight_layout(rect=(0,0,1,.94),h_pad=2.5)
        path=figures/name;path.parent.mkdir(parents=True,exist_ok=True)
        for suffix in ('png','pdf'):fig.savefig(path.with_suffix('.'+suffix),dpi=150)
        plt.close(fig)
    lookup={(x['backbone'],x['representation'],x['components_on'],x['metric']):x for x in aggregate}
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for row,rep in enumerate(REPS):
        for col,key in enumerate(keys[:2]):
            ax=axes[row,col]
            for on in (False,True):
                vals=[lookup[b,rep,on,key] for b in BACKBONES]
                ax.bar(np.arange(3)+(int(on)-.5)*.34,[100*x['mean'] for x in vals],width=.32,
                       yerr=[100*x['descriptive_sd'] for x in vals],capsize=3,label='Both ON' if on else 'Both OFF')
            ax.set(xticks=range(3),xticklabels=[model_names[b] for b in BACKBONES],ylabel='Balanced accuracy (%)',ylim=(0,101),title=labels[rep]+' · '+key.replace('_',' '))
            ax.legend();ax.grid(axis='y',alpha=.2)
    save(fig,'accuracy_comparison','component package comparison')
    for metric in ('balanced','consistency'):
        fig,axes=plt.subplots(3,2,figsize=(13,11))
        for row,b in enumerate(BACKBONES):
            for col,rep in enumerate(REPS):
                ax=axes[row,col]
                for on in (False,True):
                    v=np.array([indexed[b,rep,on,g]['suites']['physical'][metric] for g in groups])*100
                    ax.plot(protocol['config']['rotation_degrees'],v.mean(0),label='Both ON' if on else 'Both OFF')
                    ax.fill_between(protocol['config']['rotation_degrees'],v.min(0),v.max(0),alpha=.12)
                ax.set(title=model_names[b]+' · '+labels[rep],xlabel='Additional synthetic image rotation (degrees)',
                       ylabel='Balanced accuracy (%)' if metric=='balanced' else 'Prediction consistency (%)',ylim=(0,101))
                ax.legend();ax.grid(alpha=.2)
        save(fig,'rotation_'+metric,'both OFF versus both ON')
    for b in BACKBONES:
        modes = [('train','Training mode'),('eval_train','Clean training')]
        if protocol['config']['dataset'] in ('uiuc','dtd','eurosat','cifar10'): modes.append(('val','Validation (diagnostic)'))
        for mode,label in modes:
            for metric in ('loss','accuracy'):
                key='val_balanced_accuracy' if mode=='val' and metric=='accuracy' else mode+'_'+metric
                fig,axes=plt.subplots(2,2,figsize=(13,8))
                for row,rep in enumerate(REPS):
                    for col,on in enumerate((False,True)):
                        ax=axes[row,col]
                        for g in groups:
                            h=indexed[b,rep,on,g]['history']
                            ax.plot([int(x['epoch']) for x in h],[float(x[key])*(100 if metric=='accuracy' else 1) for x in h],label=g,alpha=.7)
                        ax.set(title=labels[rep]+(' · Both ON' if on else ' · Both OFF'),xlabel='Epoch',
                               ylabel=label+' '+('balanced accuracy (%)' if mode=='val' and metric=='accuracy' else 'accuracy (%)' if metric=='accuracy' else 'loss'))
                        if metric=='accuracy':ax.set_ylim(0,101)
                        ax.legend(fontsize=6,ncol=5);ax.grid(alpha=.2)
                save(fig,f'convergence/{b}__{mode}_{metric}',model_names[b])
    flags=[x['run_id'] for x in convergence if x['review_needed']]
    lines=[f"# {protocol['study']}",'',f'{sum(r["job"]["circular"] for r in combined)} both-ON fits + {sum(not r["job"]["circular"] for r in combined)} paired both-OFF controls. Fixed final epoch; any validation is diagnostic only.',
           '', '| Backbone | Input | Components | Native (%) | Worst rotation (%) | Mean rotation (%) |','|---|---|---|---:|---:|---:|']
    if protocol['config']['dataset'] == 'dtd':
        lines[-2] += ' Official native (%) |'
        lines[-1] += '---:|'
    for b in BACKBONES:
        for rep in REPS:
            for on in (False,True):
                vals=[100*lookup[b,rep,on,k]['mean'] for k in keys]
                lines.append(f"| {model_names[b]} | {labels[rep]} | {'ON' if on else 'OFF'} | "+' | '.join(f'{v:.2f}' for v in vals)+' |')
    partition_note = ('ten overlapping image splits' if protocol['config']['dataset'] in ('uiuc','dtd') else 'four held-out specimen folds with overlapping training sets')
    lines += ['',f'Convergence review flags: {len(flags)}/{len(combined)}; inspect convergence.csv. No automatic extension, selection or exclusion.',
              ('Means/SD describe seeds 42/43/44 on one shared fixed image split; not independent test sets or confidence intervals. Rotation bands show seed ranges.' if protocol['config']['dataset'] in ('eurosat','cifar10') else f'Means/SD describe {partition_note} with seed 42, not independent confidence intervals. Rotation bands show partition ranges.'),
              ('Package comparison specified before this dataset’s outcomes; tests both switches together, not their isolated effects.' if protocol['config']['dataset'] in ('eurosat','cifar10') else 'Exploratory follow-up informed by completed baseline/component results. Tests the combined component package, not the separate effect of either switch.'),
              'SP versus FLP changes domain and radial spacing together. This is not an isolated Fourier effect. All models share a fixed recipe, not independently tuned optima.',
              'Circular padding wraps angular rows only. BlurPool includes the stem. ResNet filters both residual branches at stage transitions; capacity and initialized learned tensors are unchanged.',
              'No new latency or edge-device claim. GPU allocations can differ; see per_run_metrics.csv.']
    if protocol['config']['dataset'] == 'dtd':
        lines += ['Primary DTD scores use the frozen duplicate-screened test subset; official native retains all official test images. Validation retains known duplicate overlap and is diagnostic only; it never selects the checkpoint.']
    (destination/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    m.write_json(destination/'analysis_manifest.json',dict(created_at=m.now(),protocol_sha256=m.digest(m.canonical(protocol)),
                 component_references=protocol.get('component_references', {}),inputs={r['metadata']['protocol']['study']+'/'+r['job']['run_id']:r['completion_sha256'] for r in combined},
                 convergence_review_runs=flags,source_manifest=m.source_manifest()))
    print('Saved:',destination)
    return destination
