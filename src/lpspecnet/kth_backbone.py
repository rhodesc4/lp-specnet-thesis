"""Eight fixed KTH specimen-transfer fits; carry the Outex recipe without retuning."""
from __future__ import annotations
import numpy as np
from lpspecnet import matched as m
from lpspecnet.squeezenet_ablation import BACKBONES, convergence_metrics

EXPERIMENT = 'kth_backbone_224_v1'


def validate_config(config):
    expected = dict(experiment=EXPERIMENT, dataset='kth_tips2b',
                    representations=['spatial_linearpolar'], seeds=[42], folds=list('abcd'), image_size=224)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'KTH backbone comparison requires {key}={value}.')


def validate_protocol(config, smoke=False):
    m.validate_config(config)
    expected = m.read_json(m.REPO/'configs/matched_kth_backbone_224.json')
    if smoke:
        for key in ('epochs', 'batch_size', 'rotation_degrees'):
            expected[key] = config[key]
    if config != expected:
        raise ValueError('Use the fixed eight-fit, 224-pixel, 300-epoch KTH backbone protocol without edits.')


def study_jobs(config):
    validate_config(config)
    jobs = []
    for fold in config['folds']:
        for backbone in BACKBONES:
            jobs.append(dict(index=len(jobs), backbone=backbone, fold=fold, seed=42,
                             representation='spatial_linearpolar', circular=True, blurpool=False,
                             run_id=f'{backbone}__circ-1__bp-0__fold-{fold}__seed-0000000042'))
    return jobs


def protocol_details(config):
    from lpspecnet.polar_control import sampling_geometry
    return dict(
        model='CNN-only LP-SpecNet vs scratch SqueezeNet 1.1; circular padding on; BlurPool off; 11-class heads',
        budget='two backbones x four held-out specimen folds x seed 42 = eight fresh 300-epoch fits; no extensions',
        primary_endpoint='native unseen-specimen balanced accuracy averaged over four folds; LP-SpecNet minus SqueezeNet paired by fold',
        test_sources='one held-out specimen letter per material; other three letters train; 3564 train and 1188 test images per fold',
        selection='fixed final epoch; no KTH tuning, validation selection, or test-selected checkpoint',
        recipe_origin='outex_training_check_v1 selected LR 0.0001 for both backbones; transferred with 300 epochs, Adam, cosine, batch 32, weight decay 0.0001',
        normalization='identical grayscale, center-square crop, bilinear resize to 224, ordinary polar, per-image min-max',
        lp_centers='spatial pixel center (N-1)/2; common radial support',
        sampling_geometry=sampling_geometry(config['image_size']),
        initialization='scratch; paired seed and independent data-loader RNG; same initialized parameters within each backbone across folds',
        circular_padding='angular axis only at existing padded convolutions; radius never wraps; unpadded SqueezeNet stem and max-pools remain unpadded',
        blurpool='disabled in both backbones, including stem',
        secondary_endpoint='13 additional synthetic rotations, 0 to 180 degrees in 15-degree steps, zero translation; zero exact roll is a sanity check only',
        convergence_checks=dict(tail_epochs=25, low_fit_last_eval_accuracy_below=.99,
                                still_improving_tail_loss_relative_drop_above=.05,
                                meaning='diagnostics only; no automatic extra fits or epochs'),
        limitations='one seed; overlapping training folds; descriptive fold SD, no population confidence interval; all acquisition scales present in train/test; no unseen-scale or latency claim; recipe chosen on Outex and not a KTH-specific optimum')


def analyze(results, analysis_id, protocol, manifest, runs):
    from lpspecnet.matched_analysis import csv_file
    import matplotlib.pyplot as plt
    destination = results/'analysis'/analysis_id
    if destination.exists():
        raise FileExistsError('Analysis exists; choose a new ID.')
    destination.mkdir(parents=True)
    figures = destination/'figures'; figures.mkdir()
    folds = protocol['config']['folds']
    indexed = {(r['job']['backbone'], r['job']['fold']): r for r in runs}
    convergence = [{**r['job'], **convergence_metrics(r['history'])} for r in runs]
    metrics = []; curves = []
    for r in runs:
        data = r['suites']['physical']
        metrics.append({**r['job'], 'parameters':r['metadata']['parameters'], 'gpu':r['metadata']['runtime']['gpu'],
                        'native':float(data['balanced'][0]), 'worst_rotation':float(data['balanced'].min()),
                        'mean_rotation':float(data['balanced'].mean())})
        for i, condition in enumerate(data['conditions']):
            curves.append({**r['job'], **condition, 'balanced_accuracy':float(data['balanced'][i]),
                           'prediction_consistency':float(data['consistency'][i])})
    csv_file(destination/'per_run_metrics.csv', metrics)
    csv_file(destination/'transformation_metrics.csv', curves)
    csv_file(destination/'convergence.csv', convergence)
    keys = ('native', 'worst_rotation', 'mean_rotation')
    paired = []
    for fold in folds:
        pair = {r['backbone']:r for r in metrics if r['fold'] == fold}
        paired.append({'fold':fold, **{key+'_LP_minus_Squeeze_pp':100*(pair[BACKBONES[0]][key]-pair[BACKBONES[1]][key]) for key in keys}})
    csv_file(destination/'paired_differences.csv', paired)
    aggregate = []
    for backbone in BACKBONES:
        for key in keys:
            values = np.array([r[key] for r in metrics if r['backbone'] == backbone])
            aggregate.append(dict(backbone=backbone, metric=key, mean=float(values.mean()),
                                  fold_sd=float(values.std(ddof=1)), n_folds=len(folds)))
    csv_file(destination/'aggregate_metrics.csv', aggregate)

    def save(fig, name):
        if protocol['synthetic_smoke']:
            fig.suptitle('SYNTHETIC SMOKE — NOT RESEARCH RESULTS', color='darkred')
        fig.tight_layout(); fig.savefig(figures/f'{name}.png', dpi=160); fig.savefig(figures/f'{name}.pdf'); plt.close(fig)

    for mode in ('train', 'eval_train'):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for row, backbone in enumerate(BACKBONES):
            for fold in folds:
                history = indexed[(backbone, fold)]['history']
                for ax, key in zip(axes[row], (mode+'_loss', mode+'_accuracy')):
                    ax.plot([int(h['epoch']) for h in history], [float(h[key]) for h in history], label=f'fold {fold.upper()}')
                    ax.set(title=backbone, xlabel='Epoch', ylabel=key.replace('_', ' ')); ax.grid(alpha=.2)
            axes[row, 0].legend()
        save(fig, mode+'_convergence')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, keys[:2]):
        for backbone in BACKBONES:
            values = [next(r[key] for r in metrics if r['backbone']==backbone and r['fold']==f)*100 for f in folds]
            ax.plot(range(len(folds)), values, marker='o', label=backbone)
        ax.set_xticks(range(len(folds)), [f.upper() for f in folds])
        ax.set(xlabel='Held-out specimen fold', ylabel='Balanced accuracy (%)', title=key.replace('_', ' '), ylim=(0, 101))
        ax.grid(alpha=.2); ax.legend()
    save(fig, 'fold_accuracy')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for backbone in BACKBONES:
        for ax, key in zip(axes, ('balanced', 'consistency')):
            values = np.array([indexed[(backbone, f)]['suites']['physical'][key] for f in folds])*100
            xs = protocol['config']['rotation_degrees']
            ax.plot(xs, values.mean(0), label=backbone)
            ax.fill_between(xs, values.min(0), values.max(0), alpha=.15)
            ax.set(xlabel='Additional synthetic image rotation (degrees)',
                   ylabel='Balanced accuracy (%)' if key=='balanced' else 'Prediction consistency (%)', ylim=(0, 101))
            ax.grid(alpha=.2)
    axes[0].legend(); save(fig, 'physical')
    for backbone in BACKBONES:
        confusion = np.zeros((len(manifest['classes']), len(manifest['classes'])), dtype=int)
        for fold in folds:
            r = indexed[(backbone, fold)]
            labels = np.array([x['label'] for x in m.job_manifest(manifest, r['job'])['records'] if x['split']=='test'])
            np.add.at(confusion, (labels, r['suites']['physical']['predicted'][0]), 1)
        np.savetxt(destination/f'confusion_{backbone}.csv', confusion, fmt='%d', delimiter=',')
    m.write_json(destination/'class_names.json', manifest['classes'])
    flagged = [r['run_id'] for r in convergence if r['review_needed']]
    lines = [f"# {'SYNTHETIC SMOKE — ' if protocol['synthetic_smoke'] else ''}{protocol['study']}", '',
             'Eight fits: two backbones × four held-out specimen folds, seed 42. Identical 224×224 ordinary-polar inputs; circular padding on, BlurPool off.',
             'The Outex-selected learning rate 0.0001 and 300-epoch recipe are transferred without KTH retuning. Final epoch only.', '',
             '| Backbone | Native mean ± fold SD (%) | Mean worst-rotation (%) |', '|---|---:|---:|']
    for backbone in BACKBONES:
        values = {r['metric']:r for r in aggregate if r['backbone']==backbone}
        lines.append(f"| {backbone} | {100*values['native']['mean']:.2f} ± {100*values['native']['fold_sd']:.2f} | {100*values['worst_rotation']['mean']:.2f} |")
    lines += ['', f"Mean paired native LP-SpecNet minus SqueezeNet: {np.mean([r['native_LP_minus_Squeeze_pp'] for r in paired]):+.2f} percentage points.",
              f"Convergence review flags: {len(flagged)}/8. Inspect convergence.csv and both learning-curve figures; flags do not authorize extra training.", '',
              'Fold SD describes different held-out specimens, not random-seed variation or a confidence interval. Training folds overlap. Rotation bands show the fold range, not uncertainty intervals.',
              'Each original image contributes once per backbone to the native confusion matrix across the four held-out folds; rows are true classes and columns predicted classes, ordered by class_names.json.',
              'All acquisition scales occur in training and testing. Additional rotations are synthetic image warps; native images are unmodified held-out acquisitions. The saved exact-roll suite is zero-roll sanity only.',
              'This tests transfer of the Outex recipe, not either architecture’s KTH-optimal recipe. No population significance, unseen-scale, edge-device or inference-time claim. Review per-fold results and training fit before interpreting the mean.',
              'Historical 200-pixel KTH radial-spacing results are separate experiments and are not pooled with this comparison.']
    (destination/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    m.write_json(destination/'analysis_manifest.json', dict(created_at=m.now(), protocol_sha256=m.digest(m.canonical(protocol)),
                 inputs={r['job']['run_id']:r['completion_sha256'] for r in runs}, source_manifest=m.source_manifest(),
                 convergence_review_runs=flagged, bootstrap=None, aggregation_unit='held_out_specimen_fold'))
    print('Saved KTH backbone analysis:', destination)
    return destination
