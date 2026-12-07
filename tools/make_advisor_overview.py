"""Observed representation winners and paired component effects across reviewed datasets."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from lpspecnet import matched as m, native_representations as n, uiuc_components as u
from lpspecnet.matched_analysis import load_study, csv_file
from lpspecnet.representation_comparison import REPRESENTATIONS

MODELS = [('lpspecnet','LP-SpecNet'),('squeezenet1_1','SqueezeNet 1.1'),('resnet18','ResNet-18')]
REPS = dict(zip(REPRESENTATIONS, ['SC','SP','SLP','FC','FP','FLP']))
FULL_NAMES = dict(zip(REPRESENTATIONS, ['Spatial Cartesian','Spatial ordinary polar','Spatial log-polar','Fourier Cartesian','Fourier ordinary polar','Fourier log-polar']))
STUDIES = [
    ('outex','Outex','grayscale · 224² · 3 seeds','outex_resnet18_gray_224_v1',None,3),
    ('kth','KTH-TIPS2-b','RGB · 224² · 4 specimen folds','kth_representations_rgb_224_v1','kth_polar_components_rgb_224_v1',4),
    ('uiuc','UIUC','original grayscale · 224² · 10 splits','uiuc_representations_gray_224_v1','uiuc_polar_components_gray_224_v1',10),
    ('dtd','DTD','RGB · 224² · screened test · 10 splits','dtd_representations_rgb_224_v1','dtd_polar_components_rgb_224_v1',10),
    ('eurosat','EuroSAT','RGB · 64² · 3 seeds','eurosat_representations_rgb_64_v1',None,3),
]
CIFAR = ('cifar10','CIFAR-10','RGB · 32² · 3 seeds','cifar10_representations_rgb_32_v1',None,3)


def load_inputs(studies):
    rows, provenance = [], {}
    for dataset, _, _, study, component, count in studies:
        path=m.REPO/'results'/study
        protocol, manifest, runs=load_study(path)
        if protocol['synthetic_smoke'] or protocol['config']['epochs'] != 300 or protocol['augmentation'] != 'none':
            raise ValueError('Expected real completed 300-epoch studies without augmentation.')
        combined=list(runs)
        if protocol['references']:
            controls, identities=n.outex_references(path.parent,manifest,protocol['config'],False)
            if identities != protocol['references']:raise ValueError('Outex reference identities changed.')
            combined += controls
        if component:
            cp, cm, cr=load_study(path.parent/component)
            paired=u.comparison_runs(path.parent/component,cp,cm,cr)
            baseline_ids={x['job']['run_id']:x['completion_sha256'] for x in combined}
            if any(baseline_ids.get(x['job']['run_id']) != x['completion_sha256'] for x in paired if not x['job']['circular']):
                raise ValueError('Component controls differ from the loaded baseline.')
            combined += cr
            provenance[component]=dict(protocol_sha256=m.digest(m.canonical(cp)))
        expected=count*(18 if dataset=='outex' else 24)
        if len(combined)!=expected:raise ValueError(f'{dataset}: expected {expected} unique fits.')
        provenance[study]=dict(protocol_sha256=m.digest(m.canonical(protocol)),
            inputs={x['metadata']['protocol']['study']+'/'+x['job']['run_id']:x['completion_sha256'] for x in combined})
        for run in combined:
            job=run['job']; values=run['suites']['physical']['balanced']
            if job['circular'] != job['blurpool']:raise ValueError('Single-switch historical fits are outside this matrix.')
            rows.append(dict(dataset=dataset,backbone=job['backbone'],representation=job['representation'],
                components_on=bool(job['circular']),group=str(job['seed']) if dataset in ('outex','eurosat','cifar10') else str(job['partition']),
                study=run['metadata']['protocol']['study'],run_id=job['run_id'],
                native=100*float(values[0]),worst_rotation=100*float(np.min(values))))
    return rows,provenance


def summarize(rows, studies):
    cells=defaultdict(dict)
    for row in rows:
        key=(row['dataset'],row['backbone'],row['representation'],row['components_on'])
        if row['group'] in cells[key]:raise ValueError('Duplicate configuration/group cell.')
        cells[key][row['group']]=row
    expected=set()
    for dataset,_,_,_,_,count in studies:
        groups=None
        for backbone,_ in MODELS:
            for on in (False,True):
                if on and dataset=='outex':continue
                for rep in u.REPS if on else REPRESENTATIONS:
                    key=dataset,backbone,rep,on;expected.add(key)
                    current=set(cells[key])
                    if len(current)!=count or (groups is not None and current!=groups):
                        raise ValueError('Incomplete or unpaired configuration matrix.')
                    groups=current
    if set(cells)!=expected:raise ValueError('Unexpected configuration in matrix.')
    aggregate=[];effects=[]
    for (dataset,backbone,rep,on),grouped in cells.items():
        for metric in ('native','worst_rotation'):
            values=[x[metric] for x in grouped.values()]
            aggregate.append(dict(dataset=dataset,backbone=backbone,representation=rep,components_on=on,
                metric=metric,mean_percent=float(np.mean(values)),sd_percent=float(np.std(values,ddof=1)),n=len(values)))
            if on:
                off=cells[dataset,backbone,rep,False]
                delta=[x[metric]-off[g][metric] for g,x in sorted(grouped.items())]
                effects.append(dict(dataset=dataset,backbone=backbone,representation=rep,metric=metric,
                    mean_gain_pp=float(np.mean(delta)),paired_sd_pp=float(np.std(delta,ddof=1)),
                    min_gain_pp=min(delta),max_gain_pp=max(delta),positive_groups=sum(x>1e-10 for x in delta),n=len(delta)))
    winners=[]
    for dataset,_,_,_,_,_ in studies:
        for backbone,_ in MODELS:
            for metric in ('native','worst_rotation'):
                for scope in ('baseline','best_tested'):
                    subset=[x for x in aggregate if x['dataset']==dataset and x['backbone']==backbone and x['metric']==metric
                            and (scope=='best_tested' or not x['components_on'])]
                    best=max(x['mean_percent'] for x in subset)
                    ties=[x for x in subset if abs(x['mean_percent']-best)<1e-10]
                    for row in ties:winners.append(dict(row,scope=scope,tie_count=len(ties)))
    return aggregate,effects,winners


def label(row):
    return REPS[row['representation']]+(' + both' if row['components_on'] else ' (OFF)')


def figures(destination, studies, winners, effects):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42})
    def save(fig,name):
        for extension in ('png','pdf'):fig.savefig(destination/f'{name}.{extension}',dpi=180,facecolor=fig.get_facecolor())
        plt.close(fig)
    for metric in ('native','worst_rotation'):
        for scope in ('best_tested','baseline'):
            fig,ax=plt.subplots(figsize=(13,7 if len(studies)==5 else 8),facecolor='white')
            ax.set(xlim=(0,10),ylim=(0,len(studies)+.6));ax.axis('off')
            columns=[0,2.6,5.15,7.7]
            ax.axhspan(len(studies),len(studies)+.5,color='#edf1f5',zorder=0)
            for x,heading in zip(columns,['Dataset']+[name for _,name in MODELS]):
                ax.text(x,len(studies)+.25,heading,fontsize=12,fontweight='medium',va='center')
            ax.hlines(len(studies),0,10,color='#262626',linewidth=1)
            for i,(dataset,name,_,_,_,_) in enumerate(studies):
                y=len(studies)-1-i
                ax.text(0,y+.52,name,fontsize=12,va='center')
                for col,(backbone,_) in enumerate(MODELS):
                    selected=[x for x in winners if (x['dataset'],x['backbone'],x['metric'],x['scope'])==(dataset,backbone,metric,scope)]
                    x=columns[col+1]
                    names=' / '.join(FULL_NAMES[row['representation']] for row in selected)
                    ax.text(x,y+.67,names,fontsize=11,va='center')
                    values=' / '.join(f"{row['mean_percent']:.2f}%" for row in selected)
                    ax.text(x,y+.30,values,fontsize=14,fontweight='medium',va='center')
                    states={row['components_on'] for row in selected}
                    if states=={True}:
                        ax.text(x+1.05,y+.30,'BOTH ON',fontsize=9,fontweight='bold',va='center',color='white',
                                bbox=dict(facecolor='#334c66',edgecolor='none',boxstyle='square,pad=.3'))
                    else:
                        ax.text(x+1.05,y+.30,'OFF' if states=={False} else 'ON/OFF TIE',fontsize=9,va='center',color='#666666')
                ax.hlines(y,0,10,color='#c8c8c8' if i<len(studies)-1 else '#262626',linewidth=.5 if i<len(studies)-1 else 1)
            title='Best representation by dataset' if metric=='native' else 'Best representation under additional rotation'
            if scope=='baseline':title+=' — baseline'
            subtitle='Native held-out balanced accuracy (%)' if metric=='native' else 'Worst balanced accuracy over additional 0–180° rotation (%)'
            fig.text(.055,.945,title,fontsize=19,fontweight='medium',ha='left')
            fig.text(.055,.902,subtitle+' · highest observed mean per backbone',fontsize=11,color='#555555')
            note='BOTH ON = circular padding + BlurPool enabled. OFF = both disabled. Outex: current matched comparison is OFF only.' if scope=='best_tested' else 'Circular padding and BlurPool OFF for every entry; all six representations compared.'
            fig.text(.055,.112,note,fontsize=10,color='#444444')
            fig.text(.055,.075,'Outex/UIUC: gray 224² · KTH/DTD: RGB 224² · EuroSAT: RGB 64²'+(' · CIFAR-10: RGB 32²' if any(s[0]=='cifar10' for s in studies) else '')+'. DTD: screened test.',fontsize=9,color='#555555')
            fig.text(.055,.04,'Means across seeds/folds/splits; descriptive rankings. Full variability and protocol notes are in the accompanying tables.',fontsize=9,color='#555555')
            fig.subplots_adjust(left=.055,right=.98,bottom=.17,top=.85)
            name=('best_representations' if metric=='native' else 'best_rotation_robustness') if scope=='best_tested' else ('baseline_representations' if metric=='native' else 'baseline_rotation_robustness')
            save(fig,name)
    datasets=[s for s in studies if s[0]!='outex'];cols=2;nr=(len(datasets)+1)//2
    fig,axes=plt.subplots(nr,cols,figsize=(14,3.5*nr+1.5),squeeze=False,facecolor='white')
    for ax,(dataset,name,_,_,_,_) in zip(axes.flat,datasets):
        for offset,rep,color in [(-.17,u.REPS[0],'#334c66'),(.17,u.REPS[1],'#a5a5a5')]:
            vals=[next(x['mean_gain_pp'] for x in effects if (x['dataset'],x['backbone'],x['representation'],x['metric'])==(dataset,b,rep,'native')) for b,_ in MODELS]
            bars=ax.barh(np.arange(3)+offset,vals,height=.29,color=color,label='SP — Spatial ordinary polar' if rep==u.REPS[0] else 'FLP — Fourier log-polar')
            ax.bar_label(bars,labels=[f'{v:+.2f}' for v in vals],padding=4,fontsize=10)
        ax.set_yticks(range(3),[name for _,name in MODELS]);ax.invert_yaxis();ax.axvline(0,color='#526071',linewidth=1)
        ax.set(title=name+(' *' if dataset=='cifar10' else ''),xlabel='Native accuracy change (percentage points)')
        native_gains=[x['mean_gain_pp'] for x in effects if x['metric']=='native']
        ax.set_xlim(min(-3.,min(native_gains)-3),max(native_gains)+6)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    for ax in list(axes.flat)[len(datasets):]:ax.axis('off')
    fig.suptitle('Effect of circular padding + BlurPool',fontsize=19,fontweight='medium',y=.98)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.935),ncol=2,frameon=False)
    fig.text(.5,.025,'Paired mean: both ON minus both OFF for the same representation, backbone and split/seed. Negative means worse.\nJoint package only; no matched Outex package block. * CIFAR SqueezeNet FLP ON includes one chance-level seed; retained, not excluded.',ha='center',fontsize=10,color='#526071')
    fig.tight_layout(rect=(0,.09,1,.88),h_pad=2.5);save(fig,'component_effects')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-id',type=m.safe_name,default='v1')
    parser.add_argument('--include-cifar10',action='store_true',help='Include all 72 completed imported CIFAR fits; fail if incomplete.')
    args=parser.parse_args();studies=STUDIES+([CIFAR] if args.include_cifar10 else [])
    parent=m.REPO/'results/representation_overview';destination=parent/args.analysis_id
    if destination.exists():raise FileExistsError('Overview exists; use a new --analysis-id.')
    rows,provenance=load_inputs(studies);aggregate,effects,winners=summarize(rows,studies)
    destination.mkdir(parents=True)
    for name,values in [('per_run_metrics',rows),('all_configurations',aggregate),('component_effects',effects),('best_configurations',winners)]:csv_file(destination/f'{name}.csv',values)
    figures(destination,studies,winners,effects)
    lines=['# Representation study — advisor overview','',
           'Start with **best_representations.png** (or PDF): highest mean among six OFF inputs plus the two both-ON inputs. A navy BOTH ON badge marks circular padding + BlurPool enabled; OFF is labeled explicitly. The badge encodes the configuration, not whether its score is good or bad. The separate **baseline_representations.png** shows the best OFF input; the figures use identical dataset/model ordering. The tables use full representation names, with no representation color coding. Each winner is chosen after averaging a fixed configuration across seeds/folds, not by choosing a different winner per run.','',
           '**component_effects.png** isolates the observed paired ON−OFF change for each of SP and FLP. **best_rotation_robustness.png** and **baseline_rotation_robustness.png** give the separate secondary-metric ranking; it does not replace the native primary metric.','',
           'SC = spatial Cartesian; SP = spatial ordinary polar; SLP = spatial log-polar; FC = Fourier Cartesian; FP = Fourier ordinary polar; FLP = Fourier log-polar. “both” = circular angular padding + BlurPool.','']
    for metric,title in [('native','Native held-out balanced accuracy'),('worst_rotation','Worst additional synthetic rotation')]:
        lines += ['## '+title,'','| Dataset | Model | Best OFF | Best tested | Gain of winning ON input vs its own OFF |','|---|---|---|---|---|']
        for dataset,name,_,_,_,_ in studies:
            for backbone,model in MODELS:
                def chosen(scope):return [x for x in winners if (x['dataset'],x['backbone'],x['metric'],x['scope'])==(dataset,backbone,metric,scope)]
                fmt=lambda values:'; '.join(f"{label(x)}: {x['mean_percent']:.2f} ± {x['sd_percent']:.2f}%" for x in values)
                best=chosen('best_tested');gains=[]
                for x in best:
                    if x['components_on']:
                        effect=next(e for e in effects if (e['dataset'],e['backbone'],e['representation'],e['metric'])==(dataset,backbone,x['representation'],metric))
                        gains.append(f"{REPS[x['representation']]}: {effect['mean_gain_pp']:+.2f} pp")
                lines.append(f"| {name} | {model} | {fmt(chosen('baseline'))} | {fmt(best)} | "+('; '.join(gains) if gains else 'Not tested in matched matrix' if dataset=='outex' else 'OFF remains best')+' |')
    lines += ['', '## Reading this correctly','',
              '- Highest observed means are descriptive; no significance or universally best representation claim. Small winner gaps require the full paired results. SD describes seeds/folds, not confidence intervals.',
              '- The ON pool contains only SP and FLP. Other ON representations were not tested. The package cannot identify the individual effects of its two switches.',
              '- Current matrix only: KTH RGB and original UIUC. Older KTH grayscale studies and unmatched Outex ablations are deliberately outside this comparison.',
              '- All fits use 300 epochs and no augmentation. Native Outex includes captured rotations; extra rotation is synthetic. DTD is duplicate-screened. EuroSAT uses one image split, not a geographic holdout.',
              '- Cross-dataset changes also involve color, resolution, partition protocol and sample size. These results do not by themselves establish why a representation wins.',
              f'- {len(rows)} unique completed fits validated from saved artifacts; controls are counted once. CIFAR-10 '+('included.' if args.include_cifar10 else 'not included: await completion/import/review.'),
              '', '## Update after the next reviewed dataset','', 'From the repository, using the local project Python:', '', '```bash',
              f'python tools/make_advisor_overview.py --analysis-id {"v"+str(int(args.analysis_id[1:])+1) if args.analysis_id.startswith("v") and args.analysis_id[1:].isdigit() else "next"} --include-cifar10','```',
              '', 'The script validates complete studies, creates a new version and preserves previous figures. Outputs are local analysis only; do not pull code into an active cluster study.',
              '', 'Source identities, completion hashes and script hash are in analysis_manifest.json. Full configuration means/SD, paired component effects and per-run scores are in the CSVs.']
    (destination/'README.md').write_text('\n'.join(lines)+'\n')
    m.write_json(destination/'analysis_manifest.json',dict(created_at=m.now(),studies=provenance,unique_fits=len(rows),
        script_sha256=m.digest(Path(__file__).read_bytes()),winner_rule='highest configuration mean within dataset/backbone/metric; exact ties retained',
        aggregation='native mean; worst is mean of each run minimum; component effects paired within split/seed'))
    index=parent/'README.md'
    if not index.exists():index.write_text('# Advisor overview\n\nVersioned figures and tables for the representation study. Start with [v1/README.md](v1/README.md).\n\nRegenerate with `python tools/make_advisor_overview.py --analysis-id v2 --include-cifar10` after all CIFAR results are imported and reviewed.\n')
    if args.include_cifar10:
        with (destination/'README.md').open('a') as f:
            f.write('\nCIFAR qualification: SqueezeNet FLP both-ON seed 44 learned no discrimination (10% train/test; one predicted class). It is retained in every mean. Seeds 42/43 improved native accuracy individually. No repair, exclusion or rerun was performed. Stock downsampling at 32x32 and the shared recipe limit architecture rankings.\n')
    print(destination)


if __name__=='__main__':main()
