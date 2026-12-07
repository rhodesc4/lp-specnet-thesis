"""Validated legacy or four-dataset native-color six-input backbone overview."""
import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from lpspecnet import matched as m, representation_backbones as b, representation_comparison as r
from lpspecnet.matched_analysis import load_study, csv_file
from lpspecnet import native_representations as n

MODELS = (("lpspecnet", "LP-SpecNet"), ("squeezenet1_1", "SqueezeNet 1.1"), ("resnet18", "ResNet-18"))
NATIVE_STUDIES = (("outex_resnet18_gray_224_v1", "Outex · grayscale", 54),
                  ("kth_representations_rgb_224_v1", "KTH-TIPS2-b · RGB", 72),
                  ("uiuc_representations_gray_224_v1", "UIUC · grayscale", 180),
                  ("dtd_representations_rgb_224_v1", "DTD · RGB, screened test", 180))


def summarize(runs, dataset):
    per_run, aggregate = [], []
    for run in runs:
        job = run['job']
        accuracy = run['suites']['physical']['balanced']
        per_run.append(dict(dataset=dataset, backbone=job['backbone'], representation=job['representation'],
                            group=str(job['seed']) if dataset in ('outex','eurosat','cifar10') else str(job['partition']), run_id=job['run_id'], native=float(accuracy[0]),
                            worst_rotation=float(np.min(accuracy))))
    cells = [(x['backbone'], x['representation'], x['group']) for x in per_run]
    if len(cells) != len(set(cells)):
        raise ValueError('Duplicate backbone/representation/partition cell.')
    groups = {x['group'] for x in per_run}
    for backbone, _ in MODELS:
        if not any(x['backbone'] == backbone for x in per_run): continue
        for rep in r.REPRESENTATIONS:
            selected = [x for x in per_run if x['backbone']==backbone and x['representation']==rep]
            if {x['group'] for x in selected} != groups:
                raise ValueError('Incomplete representation/partition matrix.')
            for metric in ('native', 'worst_rotation'):
                values = [x[metric] for x in selected]
                aggregate.append(dict(dataset=dataset, backbone=backbone, representation=rep, metric=metric,
                                      mean_percent=100*float(np.mean(values)),
                                      sd_percent=100*float(np.std(values, ddof=1)), n=len(values)))
    return per_run, aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-id', default='v1', type=m.safe_name)
    parser.add_argument('--native-matrix', action='store_true', help='All three backbones on completed Outex, KTH RGB, original UIUC and DTD baselines.')
    parser.add_argument('--extended-matrix', action='store_true', help='Six reviewed datasets including native-resolution EuroSAT/CIFAR.')
    args = parser.parse_args()
    if args.extended_matrix: args.native_matrix = True
    destination = m.REPO/('results/comparisons/six_representations_backbones_native' if args.extended_matrix else 'results/comparisons/six_representations_backbones_224')/args.analysis_id
    if destination.exists():
        raise FileExistsError(f'{destination} exists; choose a new --analysis-id.')
    per_run, aggregate, provenance = [], [], {}
    datasets = []
    selections = [(study, None, title, count) for study, title, count in NATIVE_STUDIES] if args.native_matrix else [
        (study, reference, 'Outex · grayscale' if study.startswith('outex') else 'KTH-TIPS2-b · grayscale', None)
        for study, reference in b.EXPERIMENTS.items()]
    if args.extended_matrix:
        selections += [('eurosat_representations_rgb_64_v1', None, 'EuroSAT · RGB 64×64', 54), ('cifar10_representations_rgb_32_v1', None, 'CIFAR-10 · RGB 32×32', 54)]
    for study, reference, title, count in selections:
        protocol, manifest, runs = load_study(m.REPO/'results'/study)
        if protocol['synthetic_smoke']:
            raise ValueError('Research overview requires real completed studies.')
        if args.native_matrix:
            controls, identities = n.outex_references(m.REPO/'results', manifest, protocol['config'], False) if protocol['references'] else ([], {})
            if identities != protocol['references']:
                raise ValueError('Outex reference identities changed.')
            combined = [x for x in runs + controls if not x['job']['circular'] and not x['job']['blurpool']]
            if len(combined) != count or any(x['job']['circular'] or x['job']['blurpool'] for x in combined):
                raise ValueError('Expected the complete components-OFF native matrix.')
            reference = identities
        else:
            combined = b.comparison_runs(protocol, manifest, runs, m.REPO/'results'/reference)
        dataset = study.split('_')[0]; datasets.append((dataset, title))
        rows, summaries = summarize(combined, dataset)
        per_run.extend(rows); aggregate.extend(summaries)
        provenance[study] = dict(protocol_sha256=m.digest(m.canonical(protocol)), reference=reference,
            inputs={x['metadata']['protocol']['study']+'/'+x['job']['run_id']: x['completion_sha256'] for x in combined})
    destination.mkdir(parents=True)
    csv_file(destination/'per_run_metrics.csv', per_run)
    csv_file(destination/'aggregate_metrics.csv', aggregate)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = MODELS if args.native_matrix else MODELS[:2]
    fig, axes = plt.subplots(len(datasets), 2, figsize=(16, 5*len(datasets)), sharey=True)
    lookup = {(x['dataset'],x['backbone'],x['representation'],x['metric']): x for x in aggregate}
    for row, (dataset, title) in enumerate(datasets):
        for col, (metric, label) in enumerate([('native','Native held-out'), ('worst_rotation','Worst additional rotation')]):
            ax = axes[row,col]
            for i, (backbone, name) in enumerate(models):
                values = [lookup[dataset,backbone,rep,metric] for rep in r.REPRESENTATIONS]
                bars = ax.bar(np.arange(6)+(i-(len(models)-1)/2)*(.8/len(models)), [x['mean_percent'] for x in values], width=.75/len(models),
                              yerr=[x['sd_percent'] for x in values], capsize=3, label=name,
                              color=['#2878B5','#E48932','#409467'][i], error_kw={'elinewidth':1})
                ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=8)
            ax.set_xticks(range(6), ['Spatial\nCartesian','Spatial\nordinary polar','Spatial\nlog-polar',
                                    'Fourier\nCartesian','Fourier\nordinary polar','Fourier\nlog-polar'], fontsize=9)
            ax.set(title=f'{title} · {label}', ylabel='Balanced accuracy (%)', ylim=(0,112))
            ax.set_yticks(range(0,101,20)); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.suptitle('Six input representations × '+('three' if args.native_matrix else 'two')+' backbones', fontsize=20, y=.98)
    fig.text(.5,.937,('Textures: 224² · EuroSAT: 64² · CIFAR-10: 32² · ' if args.extended_matrix else '224 × 224 · ')+'300 epochs · both components OFF · no augmentation', ha='center', fontsize=12)
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.925), ncol=len(models), frameon=False)
    fig.text(.5,.045,'Bars: means; descriptive SD across 3 Outex seeds, 4 KTH folds'+(', 10 UIUC/DTD splits' if args.native_matrix else '')+(', 3 EuroSAT/CIFAR seeds' if args.extended_matrix else '')+'. Not confidence intervals.', ha='center', fontsize=10)
    if args.native_matrix:
        fig.text(.5,.032,'KTH/UIUC/DTD partitions overlap; seed repeats share each dataset’s test set. DTD uses duplicate-screened test images.', ha='center', fontsize=10)
    fig.text(.5,.023,'Worst rotation: minimum over 0–180° (15° steps) within each run, then averaged. Native Outex already includes acquired rotations.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0,.07,1,.89), h_pad=3)
    for suffix in ('png','pdf'):
        fig.savefig(destination/f'backbone_overview.{suffix}', dpi=180)
    plt.close(fig)
    m.write_json(destination/'analysis_manifest.json', dict(created_at=m.now(), native_matrix=args.native_matrix, studies=provenance,
                 script_sha256=m.digest(Path(__file__).read_bytes()),
                 aggregation='mean and sample SD across seeds/folds; minimum over angles per run before aggregation'))
    print(destination)


if __name__ == '__main__':
    main()
