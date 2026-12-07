"""Registered 24-fit backbone/component comparison; shared runner and transfer format."""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from torch import nn
from lpspecnet.models.lpspecnet import TextureClassifier, CircularConv2d, BlurPool2d

EXPERIMENT = "outex_squeezenet_224_v1"
BACKBONES = ("lpspecnet", "squeezenet1_1")
COMPONENTS = ((False, False), (True, False), (False, True), (True, True))  # blur, circular
COMPONENT_LABELS = ("Neither", "BlurPool", "Circular", "Both")


def validate_config(config):
    if config.get("experiment") != EXPERIMENT:
        raise ValueError("Unknown registered backbone ablation.")
    for key, value in {"dataset":"outex_tc10_r", "representations":["spatial_linearpolar"],
                       "image_size":224, "seeds":[42,43,44]}.items():
        if config.get(key) != value:
            raise ValueError(f"Backbone ablation requires {key}={value}.")


def validate_protocol(config, smoke=False):
    from lpspecnet.matched import REPO, read_json, validate_config as validate_shared
    validate_shared(config)
    if not smoke and config != read_json(REPO / "configs/matched_outex_squeezenet_224.json"):
        raise ValueError("Use the registered 224-pixel, 150-epoch, 24-fit config without edits.")


def study_jobs(config):
    validate_config(config)
    jobs=[]
    for seed in config["seeds"]:
        for backbone in BACKBONES:
            for blur, circular in COMPONENTS:
                variant=f"{backbone}__bp-{int(blur)}__circ-{int(circular)}"
                jobs.append({"index":len(jobs), "seed":seed, "representation":"spatial_linearpolar",
                             "backbone":backbone, "blurpool":blur, "circular":circular,
                             "variant":variant, "run_id":f"{variant}__seed-{seed:010d}"})
    return jobs


def protocol_details(config):
    from lpspecnet.polar_control import sampling_geometry
    return {"model":"CNN-only LP-SpecNet vs torchvision SqueezeNet 1.1; 2 x 4 x 3 = 24 fits",
            "primary_endpoint":"native held-out balanced accuracy; paired LP-SpecNet minus SqueezeNet in each component cell",
            "initialization":"scratch; identical learned parameter tensors within backbone/seed across four cells; independent loader RNG",
            "normalization":"same grayscale source, bilinear resize to 224, spatial linear polar, per-image min-max",
            "lp_centers":"spatial pixel center (N-1)/2; equal shared radial support",
            "sampling_geometry":sampling_geometry(config["image_size"]),
            "blurpool":"fixed Tri-3 before all four stride-2 subsamplings INCLUDING stem in both backbones; dense original operator then filter/subsample",
            "circular_padding":"angular axis only at existing padded convolutions and added BlurPool filters; radius never wraps; unpadded SqueezeNet stem/max-pool remain unpadded",
            "boundary_without_circular":"convolutions zero-pad; BlurPool reflects; circular treatment replaces angular boundary only",
            "squeezenet":"stock 1.1 Fire blocks, max-pool geometry, dropout 0.5 and classifier ReLU; 1-channel Kaiming stem, 24-class stock-initialized head; no pretrained weights",
            "convergence_checks":{"tail_epochs":25, "low_fit_last_eval_accuracy_below":0.99,
                "still_improving_tail_loss_relative_drop_above":0.05,
                "meaning":"diagnostic flags only; no automatic pass, checkpoint selection, extra epochs or extra fits"},
            "limits":"shared fixed recipe, not separately tuned model optima; architecture-specific BN/dropout retained; 224 upsamples 128-pixel sources"}


def build_model(job, n_classes):
    if job["backbone"] not in BACKBONES or any(type(job[k]) is not bool for k in ("blurpool","circular")):
        raise ValueError("Invalid backbone/component cell.")
    blur, circular = job["blurpool"], job["circular"]
    if job["backbone"] == "lpspecnet":
        return TextureClassifier(num_classes=n_classes, in_channels=job.get("channels", 1), use_dsp=False, circular=circular,
                                 blurpool=blur, blurpool_stem=blur)
    from torchvision.models import squeezenet1_1
    model=squeezenet1_1(weights=None, num_classes=n_classes)
    if job.get("channels", 1) == 1:
        model.features[0]=nn.Conv2d(1,64,3,stride=2)
        nn.init.kaiming_uniform_(model.features[0].weight)
        nn.init.zeros_(model.features[0].bias)
    # Wrapping must not change the initialized tensors or consume training RNG.
    with torch.random.fork_rng(devices=[]):
        if circular:
            for fire in model.features:
                if hasattr(fire,"expand3x3"):
                    conv=fire.expand3x3
                    wrapper=CircularConv2d(conv.in_channels,conv.out_channels,3)
                    conv.padding=(0,0)
                    wrapper.conv=conv
                    fire.expand3x3=wrapper
        if blur:
            model.features[0].stride=(1,1)
            model.features[1]=nn.Sequential(model.features[1],BlurPool2d(64,circular=circular))
            for index, channels in ((2,64),(5,128),(8,256)):
                pool=model.features[index]
                pool.stride=1
                model.features[index]=nn.Sequential(pool,BlurPool2d(channels,circular=circular))
    return model


def parameter_digest(model):
    """Ignore deterministic filter buffers and wrapper-dependent parameter names."""
    sha=hashlib.sha256()
    for tensor in model.parameters():
        array=tensor.detach().cpu().contiguous().numpy()
        sha.update(str(array.shape).encode());sha.update(array.tobytes())
    return sha.hexdigest()


def convergence_metrics(history):
    if not history:raise ValueError("Empty convergence history.")
    keys=("train_loss","train_accuracy","eval_train_loss","eval_train_accuracy")
    values={key:np.array([float(row[key]) for row in history]) for key in keys}
    if any(not np.isfinite(v).all() for v in values.values()):raise ValueError("Nonfinite convergence history.")
    if any(np.any((values[key]<0)|(values[key]>1)) for key in ("train_accuracy","eval_train_accuracy")):
        raise ValueError("Invalid training accuracy.")
    if any(np.any(values[key]<0) for key in ("train_loss","eval_train_loss")):
        raise ValueError("Negative training loss.")
    tail=values["eval_train_loss"][-25:]
    slope=float(np.polyfit(np.arange(len(tail)),tail,1)[0]) if len(tail)>1 else 0.
    relative_drop=-slope*max(0,len(tail)-1)/max(float(tail.mean()),1e-8)
    low_fit=bool(values["eval_train_accuracy"][-1]<.99)
    improving=bool(len(tail)==25 and tail.mean()>.001 and relative_drop>.05)
    return {**{f"final_{k}":float(v[-1]) for k,v in values.items()},
            "tail_epochs":len(tail), "tail_eval_accuracy_min":float(values["eval_train_accuracy"][-25:].min()),
            "tail_eval_loss_slope":slope, "tail_eval_loss_relative_drop":float(relative_drop),
            "low_training_fit_flag":low_fit, "still_improving_loss_flag":improving,
            "review_needed":low_fit or improving}


def analyze(results, analysis_id, protocol, manifest, runs):
    from lpspecnet.matched import canonical, digest, now, source_manifest, write_json
    from lpspecnet.matched_analysis import csv_file
    import matplotlib.pyplot as plt
    destination=results/"analysis"/analysis_id
    if destination.exists():raise FileExistsError("Analysis exists. Use a new --analysis-id.")
    convergence=[{**r["job"],**convergence_metrics(r["history"])} for r in runs]
    destination.mkdir(parents=True);figures=destination/"figures";figures.mkdir()
    cfg=protocol["config"];seeds=cfg["seeds"]
    indexed={(r["job"]["backbone"],r["job"]["blurpool"],r["job"]["circular"],r["job"]["seed"]):r for r in runs}
    def subset(backbone, cell):return [indexed[(backbone,*cell,seed)] for seed in seeds]
    rows=[];curves=[]
    for run in runs:
        job=run["job"];data=run["suites"]["physical"]
        rows.append({**job,"parameters":run["metadata"]["parameters"],"gpu":run["metadata"]["runtime"]["gpu"],
                     "native_balanced_accuracy":float(data["balanced"][0]),
                     "worst_grid_balanced_accuracy":float(data["balanced"].min()),
                     "mean_grid_balanced_accuracy":float(data["balanced"].mean())})
        for suite, data in run["suites"].items():
            for i,c in enumerate(data["conditions"]):
                curves.append({**job,"suite":suite,**{k:c.get(k,"") for k in ("angle","dx","dy","roll_bins")},
                               "balanced_accuracy":float(data["balanced"][i]),"prediction_consistency":float(data["consistency"][i])})
    csv_file(destination/"per_run_metrics.csv",rows)
    csv_file(destination/"transformation_metrics.csv",curves)
    csv_file(destination/"convergence.csv",convergence)
    metrics=("native_balanced_accuracy","worst_grid_balanced_accuracy","mean_grid_balanced_accuracy")
    table={(r["backbone"],r["blurpool"],r["circular"],r["seed"]):r for r in rows}
    aggregate=[];effects=[]
    for metric in metrics:
        for backbone in BACKBONES:
            for cell,label in zip(COMPONENTS,COMPONENT_LABELS):
                vals=[table[(backbone,*cell,seed)][metric] for seed in seeds]
                aggregate.append({"backbone":backbone,"components":label,"metric":metric,
                                  "mean":float(np.mean(vals)),"seed_sd":float(np.std(vals,ddof=1)),"n_seeds":len(vals)})
        for seed in seeds:
            for cell,label in zip(COMPONENTS,COMPONENT_LABELS):
                delta=table[(BACKBONES[0],*cell,seed)][metric]-table[(BACKBONES[1],*cell,seed)][metric]
                effects.append({"comparison":"LP-SpecNet minus SqueezeNet", "context":label,"metric":metric,"seed":seed,"difference_pp":100*delta})
            for backbone in BACKBONES:
                v={cell:table[(backbone,*cell,seed)][metric] for cell in COMPONENTS}
                contrasts={"BlurPool with circular off":v[(True,False)]-v[(False,False)],
                           "BlurPool with circular on":v[(True,True)]-v[(False,True)],
                           "Circular with BlurPool off":v[(False,True)]-v[(False,False)],
                           "Circular with BlurPool on":v[(True,True)]-v[(True,False)],
                           "BlurPool x circular interaction":v[(True,True)]-v[(True,False)]-v[(False,True)]+v[(False,False)]}
                effects.extend({"comparison":name,"context":backbone,"metric":metric,"seed":seed,"difference_pp":100*delta} for name,delta in contrasts.items())
    csv_file(destination/"aggregate_metrics.csv",aggregate);csv_file(destination/"paired_effects.csv",effects)
    smoke=protocol["synthetic_smoke"]
    def save(fig,name):
        if smoke:fig.suptitle("SYNTHETIC SMOKE — NOT RESEARCH RESULTS",color="darkred")
        fig.tight_layout();fig.savefig(figures/f"{name}.png",dpi=160);fig.savefig(figures/f"{name}.pdf");plt.close(fig)
    colors=("#5c677d","#c06a32","#176b87","#507d50")
    for mode in ("train","eval_train"):
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for row,backbone in enumerate(BACKBONES):
            for cell,label,color in zip(COMPONENTS,COMPONENT_LABELS,colors):
                for ax,key in zip(axes[row],(f"{mode}_loss",f"{mode}_accuracy")):
                    values=np.array([[float(h[key]) for h in r["history"]] for r in subset(backbone,cell)])
                    xs=np.arange(1,values.shape[1]+1)
                    ax.plot(xs,values.mean(0),label=label,color=color)
                    for v in values:ax.plot(xs,v,color=color,alpha=.22,lw=.7)
                    ax.set(xlabel="Epoch",ylabel=key.replace("_"," "),title=backbone);ax.grid(alpha=.2)
            axes[row,0].legend(fontsize=8)
        save(fig,f"{mode}_convergence")
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,metric in zip(axes,metrics[:2]):
        for b,backbone in enumerate(BACKBONES):
            means=[];sd=[]
            for c,cell in enumerate(COMPONENTS):
                vals=np.array([table[(backbone,*cell,s)][metric] for s in seeds])*100
                means.append(vals.mean());sd.append(vals.std(ddof=1))
                ax.scatter(np.full(len(vals),c+(b-.5)*.32),vals,s=12,color="black",zorder=3)
            ax.bar(np.arange(4)+(b-.5)*.32,means,width=.3,yerr=sd,capsize=3,label=backbone,alpha=.7)
        ax.set_xticks(range(4),COMPONENT_LABELS);ax.set(ylabel="Balanced accuracy (%)",ylim=(0,105),title=metric.replace("_"," "));ax.legend(fontsize=8)
    save(fig,"accuracy_comparison")
    for suite in ("physical","exact_roll"):
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for row,backbone in enumerate(BACKBONES):
            for cell,label,color in zip(COMPONENTS,COMPONENT_LABELS,colors):
                selected=subset(backbone,cell);conditions=selected[0]["suites"][suite]["conditions"]
                indices=[i for i,c in enumerate(conditions) if suite=="exact_roll" or c["dx"]==c["dy"]==0]
                xs=[conditions[i]["roll_bins"]*360/224 if suite=="exact_roll" else conditions[i]["angle"] for i in indices]
                for ax,key in zip(axes[row],("balanced","consistency")):
                    v=np.array([r["suites"][suite][key][indices] for r in selected])*100
                    ax.plot(xs,v.mean(0),label=label,color=color);ax.fill_between(xs,v.min(0),v.max(0),alpha=.15,color=color)
                    ax.set(xlabel="Exact angular array shift (degrees)" if suite=="exact_roll" else "Additional synthetic image rotation (degrees)",
                           ylabel="Balanced accuracy (%)" if key=="balanced" else "Prediction consistency (%)",title=backbone,ylim=(-1,101));ax.grid(alpha=.2)
            axes[row,0].legend(fontsize=8)
        save(fig,suite)
    fig,axes=plt.subplots(2,4,figsize=(17,8))
    for row,backbone in enumerate(BACKBONES):
        for col,(cell,label) in enumerate(zip(COMPONENTS,COMPONENT_LABELS)):
            v=np.mean([r["suites"]["physical"]["balanced"] for r in subset(backbone,cell)],axis=0)
            ax=axes[row,col];im=ax.imshow(v.reshape(len(cfg["translations"]),-1)*100,vmin=0,vmax=100,aspect="auto")
            ax.set_xticks(range(len(cfg["rotation_degrees"])),cfg["rotation_degrees"],rotation=90)
            ax.set_yticks(range(len(cfg["translations"])),[str(tuple(t)) for t in cfg["translations"]],fontsize=7)
            ax.set(title=f"{backbone}\n{label}",xlabel="Synthetic rotation (degrees)",ylabel="Translation (pixels)")
            fig.colorbar(im,ax=ax,shrink=.7,label="Balanced accuracy (%)")
    save(fig,"translation_rotation")
    flagged=[r["run_id"] for r in convergence if r["review_needed"]]
    gpus=sorted({str(r["gpu"]) for r in rows})
    lines=[f"# {'SYNTHETIC SMOKE — ' if smoke else ''}{protocol['study']}","",
           "24 fits: two backbones × four component cells × three seeds. Primary: native held-out balanced accuracy.","",
           "| Backbone | Components | Native mean ± seed SD (%) | Worst grid mean (%) |",
           "|---|---|---:|---:|"]
    for backbone in BACKBONES:
        for label in COMPONENT_LABELS:
            selected={r["metric"]:r for r in aggregate if r["backbone"]==backbone and r["components"]==label}
            native=selected[metrics[0]];worst=selected[metrics[1]]
            lines.append(f"| {backbone} | {label} | {100*native['mean']:.2f} ± {100*native['seed_sd']:.2f} | {100*worst['mean']:.2f} |")
    lines += ["",f"Convergence review flags: {len(flagged)}/24. Inspect convergence.csv and both learning-curve figures before interpreting test differences.",
              "Flags mean final evaluation-mode train accuracy below 99%, or a >5% fitted loss drop over the last 25 epochs with mean loss >0.001. They are diagnostics, not a proof of convergence or an instruction to add fits.",
              "Training-mode curves include dropout and (where present) batch statistics. Evaluation-mode training curves disable dropout and use running statistics. No test-selected checkpoint or per-epoch test evaluation.",
              "", "paired_effects.csv reports each seed's LP-SpecNet minus SqueezeNet in each cell, conditional component effects within each backbone, and their interaction. SD, points and curve bands describe three fitted seeds, not independent datasets or population confidence intervals.",
              "", "All inputs are the same spatial ordinary polar tensor at 224×224. No 200×200 historical fits are reused. Learned initialization is paired only within a backbone; batch order is paired across all variants. BlurPool includes the stem here. Unpadded SqueezeNet stem/max-pools stay unpadded; circular padding affects Fire 3×3 convolutions and BlurPool boundaries.",
              "", f"GPU models: {gpus}. See per_run_metrics.csv for allocation. Mixed hardware must be disclosed; these timings are not an inference benchmark.",
              "", "This is a controlled fixed-recipe comparison, not a separately tuned optimum for either architecture. Poor training fit makes an architecture superiority claim inconclusive. No publication verdict or extra sweep is generated."]
    (destination/"SUMMARY.md").write_text("\n".join(lines)+"\n")
    write_json(destination/"analysis_manifest.json",{"created_at":now(),"protocol_sha256":digest(canonical(protocol)),
        "source_manifest":source_manifest(),"inputs":{r["job"]["run_id"]:r["completion_sha256"] for r in runs},
        "convergence_review_runs":flagged,"gpu_models":gpus})
    print(f"Saved validated ablation analysis: {destination}")
    return destination
