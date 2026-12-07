"""Six representations, one unchanged SqueezeNet, separate Outex and KTH studies."""
from __future__ import annotations
import numpy as np
from lpspecnet import matched as m
from lpspecnet.squeezenet_ablation import convergence_metrics

REPRESENTATIONS = ('spatial_cartesian', 'spatial_ordinarypolar', 'spatial_logpolar',
                   'fourier_cartesian', 'fourier_ordinarypolar', 'fourier_logpolar')
LABELS = dict(zip(REPRESENTATIONS, ('Spatial Cartesian', 'Spatial ordinary polar', 'Spatial log-polar',
                                   'Fourier magnitude Cartesian', 'Fourier magnitude ordinary polar',
                                   'Fourier magnitude log-polar')))
SHORT = dict(zip(REPRESENTATIONS, ('SC', 'SP', 'SLP', 'FC', 'FP', 'FLP')))
EXPERIMENTS = {'outex_representations_224_v1': 'outex', 'kth_representations_224_v1': 'kth'}


def validate_config(config):
    dataset = EXPERIMENTS.get(config.get('experiment'))
    if dataset is None:
        raise ValueError('Unknown six-representation experiment.')
    expected = dict(dataset='kth_tips2b' if dataset == 'kth' else 'outex_tc10_r',
                    representations=list(REPRESENTATIONS), image_size=224,
                    seeds=[42] if dataset == 'kth' else [42, 43, 44])
    if dataset == 'kth':
        expected['folds'] = list('abcd')
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Six-representation protocol requires {key}={value}.')


def validate_protocol(config, smoke=False):
    m.validate_config(config)
    expected = m.read_json(m.REPO/f"configs/matched_{EXPERIMENTS[config['experiment']]}_representations_224.json")
    if smoke:
        for key in ('epochs', 'batch_size', 'rotation_degrees'):
            expected[key] = config[key]
    if config != expected:
        raise ValueError('Use the fixed 224-pixel, 300-epoch representation protocol without edits.')


def study_jobs(config):
    validate_config(config)
    jobs = []
    for fold in config.get('folds', [None]):
        for seed in config['seeds']:
            for rep in REPRESENTATIONS:
                suffix = f'__fold-{fold}' if fold else ''
                job = dict(index=len(jobs), backbone='squeezenet1_1', representation=rep,
                           seed=seed, circular=False, blurpool=False,
                           run_id=f'squeezenet1_1__{rep}{suffix}__seed-{seed:010d}')
                if fold:
                    job['fold'] = fold
                jobs.append(job)
    return jobs


def protocol_details(config):
    from lpspecnet.polar_control import sampling_geometry
    kth = config['dataset'] == 'kth_tips2b'
    return dict(
        model='scratch torchvision SqueezeNet 1.1; identical one-channel stem and dataset-specific class head in all six arms',
        budget='24 new fits: six representations x four specimen folds, seed 42' if kth else '18 new fits: six representations x seeds 42/43/44',
        representation_names=LABELS, representation_abbreviations=SHORT,
        primary_endpoint='native held-out balanced accuracy; paired representation differences within each dataset',
        aggregation_unit='held_out_specimen_fold' if kth else 'training_seed_on_fixed_official_split',
        test_sources='one held-out specimen letter per material; all acquisition scales retained' if kth else 'official TC10-r test images at their native acquired angles; train only official zero-angle images',
        selection='fixed final epoch; no test-selected checkpoint or per-representation tuning',
        recipe_origin='shared 300-epoch Adam/cosine recipe, LR 0.0001, weight decay 0.0001, batch 32; informed by earlier Outex training check, not tuned separately for these representations',
        initialization='identical learned initial parameters within each seed; independent matched loader RNG; same model parameter count for all six arms',
        circular_padding='off for every representation; stock convolution/max-pool padding and strides',
        blurpool='off everywhere, including stem; no DSP, pretrained weights or training augmentation',
        normalization='grayscale, center-square crop, bilinear resize to 224; transform then per-image min-max to [0,1]; float32 one-channel CNN input',
        fourier_definition='log1p(abs(fftshift(fft2(x)))) before coordinate remapping; existing intensity rule divides uint8 or float max>1 by 255, leaves float max<=1 unchanged; no Hann window or mean subtraction; phase discarded',
        lp_centers='spatial: ((N-1)/2,(N-1)/2); Fourier: shifted DC at (N//2,N//2)',
        sampling_geometry=sampling_geometry(config['image_size']),
        coordinate_definition='rows are angle, columns radius; OpenCV INTER_LINEAR; log-polar radius exp(j*log(N/2)/N)-1; ordinary radii equally spaced with identical first/last sampled radius; Cartesian keeps the full square',
        secondary_endpoint='13 additional synthetic evaluation rotations, 0 to 180 degrees by 15; zero translation; polar zero-roll sanity only',
        convergence_checks=dict(tail_epochs=25, low_fit_last_eval_accuracy_below=.99,
                                still_improving_tail_loss_relative_drop_above=.05,
                                meaning='diagnostics only; no automatic extensions or winner-dependent tuning'),
        limitations='follow-up informed by earlier results; one backbone and fixed recipe, not universal representation optima; polar crops square corners and resamples, Fourier discards phase and compresses magnitude; no pure coordinate-only or domain-only causal claim; no latency claim; compare within-dataset gains rather than raw accuracy across tasks')


def group(job):
    return job['fold'] if 'fold' in job else str(job['seed'])


def analyze(results, analysis_id, protocol, manifest, runs):
    from lpspecnet.matched_analysis import csv_file
    import matplotlib.pyplot as plt
    backbone_label = 'LP-SpecNet backbone' if runs[0]['job']['backbone'] == 'lpspecnet' else 'SqueezeNet 1.1'
    destination = results/'analysis'/analysis_id
    if destination.exists():
        raise FileExistsError('Analysis exists; choose a new ID.')
    figures = destination/'figures'; figures.mkdir(parents=True)
    kth = protocol['config']['dataset'] == 'kth_tips2b'
    groups = protocol['config']['folds'] if kth else [str(s) for s in protocol['config']['seeds']]
    unit = 'specimen fold' if kth else 'training seed'
    indexed = {(r['job']['representation'], group(r['job'])): r for r in runs}
    metrics, curves, convergence = [], [], []
    keys = ('native', 'worst_rotation', 'mean_rotation')
    for run in runs:
        data = run['suites']['physical']; job = run['job']
        identity = dict(job, representation_label=LABELS[job['representation']], paired_group=group(job))
        metrics.append(dict(identity, parameters=run['metadata']['parameters'], gpu=run['metadata']['runtime']['gpu'],
                            native=float(data['balanced'][0]), worst_rotation=float(data['balanced'].min()),
                            mean_rotation=float(data['balanced'].mean())))
        convergence.append(dict(identity, **convergence_metrics(run['history'])))
        for i, condition in enumerate(data['conditions']):
            curves.append(dict(identity, **condition, balanced_accuracy=float(data['balanced'][i]),
                               prediction_consistency=float(data['consistency'][i])))
    aggregate = []
    for rep in REPRESENTATIONS:
        for key in keys:
            values = [r[key] for r in metrics if r['representation'] == rep]
            aggregate.append(dict(representation=rep, label=LABELS[rep], metric=key,
                                  mean=float(np.mean(values)), descriptive_sd=float(np.std(values, ddof=1)),
                                  n_groups=len(groups), aggregation_unit=unit))
    # Report planned simple contrasts rather than selecting pairs after seeing the rankings.
    contrasts = [('versus_SC', rep, REPRESENTATIONS[0]) for rep in REPRESENTATIONS[1:]]
    contrasts += [('Fourier_minus_spatial', REPRESENTATIONS[i+3], REPRESENTATIONS[i]) for i in range(3)]
    for start in (0, 3):
        contrasts += [('ordinary_minus_Cartesian', REPRESENTATIONS[start+1], REPRESENTATIONS[start]),
                      ('log_minus_ordinary', REPRESENTATIONS[start+2], REPRESENTATIONS[start+1])]
    paired = []
    for family, left, right in contrasts:
        for g in groups:
            a = next(r for r in metrics if r['representation'] == left and r['paired_group'] == g)
            b = next(r for r in metrics if r['representation'] == right and r['paired_group'] == g)
            paired.append(dict(contrast=family, left=left, right=right, paired_group=g,
                               **{key+'_left_minus_right_pp': 100*(a[key]-b[key]) for key in keys}))
    for name, rows in (('per_run_metrics', metrics), ('aggregate_metrics', aggregate),
                       ('paired_differences', paired), ('transformation_metrics', curves), ('convergence', convergence)):
        csv_file(destination/f'{name}.csv', rows)
    colors = dict(zip(REPRESENTATIONS, ('#3975a6', '#278558', '#9951a1', '#d77727', '#ba4646', '#746b39')))

    def save(fig, name):
        if protocol['synthetic_smoke']:
            fig.suptitle(f'SYNTHETIC SMOKE — {backbone_label} — NOT RESEARCH RESULTS', color='darkred')
        else:
            fig.suptitle(backbone_label)
        fig.tight_layout(rect=(0, 0, 1, .96), h_pad=2.5)
        for suffix in ('png', 'pdf'):
            fig.savefig(figures/f'{name}.{suffix}', dpi=160)
        plt.close(fig)

    for mode in ('train', 'eval_train'):
        for metric in ('loss', 'accuracy'):
            fig, axes = plt.subplots(3, 2, figsize=(12, 10))
            for ax, rep in zip(axes.flat, REPRESENTATIONS):
                for g in groups:
                    history = indexed[rep, g]['history']
                    ax.plot([int(h['epoch']) for h in history], [float(h[f'{mode}_{metric}']) for h in history],
                            label=f'{unit} {g.upper()}')
                ax.set(title=LABELS[rep], xlabel='Epoch', ylabel=f'{mode.replace("_", " ")} {metric}')
                ax.grid(alpha=.2); ax.legend(fontsize=8)
            save(fig, f'{mode}_{metric}')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key in zip(axes, keys[:2]):
        entries = [next(r for r in aggregate if r['representation'] == rep and r['metric'] == key) for rep in REPRESENTATIONS]
        ax.bar(range(6), [100*r['mean'] for r in entries], yerr=[100*r['descriptive_sd'] for r in entries],
               color=[colors[r] for r in REPRESENTATIONS], capsize=3, alpha=.7)
        for g in groups:
            values = [next(r[key] for r in metrics if r['representation'] == rep and r['paired_group'] == g)*100 for rep in REPRESENTATIONS]
            ax.plot(range(6), values, marker='o', linewidth=.8, alpha=.7, label=f'{unit} {g.upper()}')
        ax.set_xticks(range(6), [SHORT[r] for r in REPRESENTATIONS])
        ax.set(title=key.replace('_', ' '), ylabel='Balanced accuracy (%)', ylim=(0, 101))
        ax.grid(axis='y', alpha=.2); ax.legend(fontsize=8)
    save(fig, 'accuracy_comparison')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for rep in REPRESENTATIONS:
        for ax, key in zip(axes, ('balanced', 'consistency')):
            values = np.array([indexed[rep, g]['suites']['physical'][key] for g in groups])*100
            xs = protocol['config']['rotation_degrees']
            ax.plot(xs, values.mean(0), color=colors[rep], label=f'{SHORT[rep]}: {LABELS[rep]}')
            ax.fill_between(xs, values.min(0), values.max(0), color=colors[rep], alpha=.08)
            ax.set(xlabel='Additional synthetic image rotation (degrees)', ylim=(0, 101),
                   ylabel='Balanced accuracy (%)' if key == 'balanced' else 'Prediction consistency (%)')
            ax.grid(alpha=.2)
    axes[0].legend(fontsize=8); save(fig, 'physical')
    for rep in REPRESENTATIONS:
        confusion = np.zeros((len(manifest['classes']), len(manifest['classes'])), dtype=int)
        for g in groups:
            run = indexed[rep, g]
            labels = [r['label'] for r in m.job_manifest(manifest, run['job'])['records'] if r['split'] == 'test']
            np.add.at(confusion, (labels, run['suites']['physical']['predicted'][0]), 1)
        np.savetxt(destination/f'confusion_{rep}.csv', confusion, fmt='%d', delimiter=',')
    m.write_json(destination/'class_names.json', manifest['classes'])
    flagged = [r['run_id'] for r in convergence if r['review_needed']]
    lines = [f"# {'SYNTHETIC SMOKE — ' if protocol['synthetic_smoke'] else ''}{protocol['study']}", '',
             protocol['budget']+f'. Same scratch {backbone_label}, 224×224 one-channel inputs, standard padding; no BlurPool or training augmentation.',
             'Research recipe: 300 epochs, Adam LR 0.0001, cosine, batch 32, weight decay 0.0001; fixed final checkpoint.', '',
             f'| ID | Representation | Native mean ± {unit} SD (%) | Mean worst rotation (%) |', '|---|---|---:|---:|']
    for rep in REPRESENTATIONS:
        rows = {r['metric']: r for r in aggregate if r['representation'] == rep}
        lines.append(f"| {SHORT[rep]} | {LABELS[rep]} | {100*rows['native']['mean']:.2f} ± {100*rows['native']['descriptive_sd']:.2f} | {100*rows['worst_rotation']['mean']:.2f} |")
    lines += ['', f'Convergence review flags: {len(flagged)}/{len(runs)}. Inspect convergence.csv and all four learning-curve figures before interpreting rankings. No automatic extensions.',
              'Primary is native balanced accuracy; synthetic-rotation robustness is secondary. All planned paired contrasts appear in paired_differences.csv; signs are LEFT minus RIGHT. No test-selected checkpoints or significance claims.',
              f'Error bars are descriptive {unit} SD; rotation shading is the group range, not a confidence interval. Outex seeds share the same test images; KTH training folds overlap and use only seed 42.',
              'KTH confusion matrices include each image once per representation across held-out folds. Outex confusion matrices sum repeated predictions over three seeds, not independent test images. Rows true, columns predicted; class_names.json gives the order.',
              'Fourier means log1p-compressed FFT magnitude with phase discarded. Log magnitude compression and logarithmic radial spacing are different operations. Polar arms share sampled radial endpoints; Cartesian arms retain square corners. The comparison includes these information/support differences.',
              'Compare within-dataset gains/rankings across textures and malware; raw accuracy across tasks is not a representation effect. Convergence problems qualify conclusions under this fixed recipe; this does not establish a universally best representation.',
              'No circular padding, BlurPool, pretrained weights, representation-specific optimization, extra training fits or latency claims. Historical component-ablation results are not pooled with this study.']
    (destination/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    m.write_json(destination/'analysis_manifest.json', dict(created_at=m.now(), protocol_sha256=m.digest(m.canonical(protocol)),
                 inputs={r['job']['run_id']: r['completion_sha256'] for r in runs}, source_manifest=m.source_manifest(),
                 convergence_review_runs=flagged, aggregation_unit=protocol['aggregation_unit'], bootstrap=None))
    print('Saved six-representation analysis:', destination)
    return destination
