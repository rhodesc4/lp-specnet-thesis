"""Validate and plot one complete matched study, including copied-back results."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lpspecnet.matched import canonical, digest, now, read_json, safe_name, write_json, source_manifest, study_jobs, job_manifest

COLORS = {"spatial_logpolar":"#C06A32", "fourier_logpolar":"#176B87",
          "spatial_cartesian":"#9470A8", "fourier_cartesian":"#5C8262", "spatial_linearpolar":"#507D50",
          "spatial_ordinarypolar":"#507D50", "fourier_ordinarypolar":"#B77730"}
LABELS = {k:k.replace("_", " ").title().replace("Logpolar", "log-polar").replace("Linearpolar", "linear-polar").replace("Ordinarypolar", "ordinary polar") for k in COLORS}


def load_study(results, phase=None):
    results=Path(results)
    protocol=read_json(results/"provenance/protocol.json")
    if protocol.get("kind") == "native_representations_v1":
        from lpspecnet.native_representations import load_study as load_native
        return load_native(results)
    if protocol.get("kind") == "inference_timing":
        from lpspecnet.inference_timing import load_study as load_timing
        return load_timing(results)
    manifest=read_json(results/"provenance/manifest.json")
    jobs=read_json(results/"provenance/jobs.json")
    if digest(canonical(manifest))!=protocol["manifest_sha256"]:
        raise ValueError("Transferred manifest does not match the protocol.")
    if digest(canonical(read_json(results/"provenance/source_manifest.json")))!=protocol["source_sha256"]:
        raise ValueError("Source provenance checksum mismatch.")
    if jobs != study_jobs(protocol["config"]):
        raise ValueError("Job manifest differs from registered conditions/seeds/folds.")
    ablation="experiment" in protocol["config"]
    if ablation:
        from lpspecnet.matched import experiment_module
        experiment_module(protocol["config"]).validate_protocol(protocol["config"], protocol["synthetic_smoke"])
    loaded=[]; initial={}; software=None
    if phase is not None and (phase != "pilot" or protocol["config"].get("experiment") != "outex_training_check_v1"):
        raise ValueError("Partial loading is only for the six training-check pilots.")
    for job in jobs:
        if phase is not None and job.get("phase") != phase:continue
        pilot=job.get("phase") == "pilot"
        records=[r for r in job_manifest(manifest,job)["records"] if r["split"]=="test"]
        ids=np.array([r["id"] for r in records]);labels=np.array([r["label"] for r in records])
        native_angles=np.array([r["acquisition_angle"] for r in records])
        expected_id=job["run_id"]
        directory=results/expected_id
        if not (directory/"complete.json").is_file():
            raise ValueError(f"Missing/incomplete job: {expected_id}. Analysis requires the entire registered study.")
        complete=read_json(directory/"complete.json")
        suites_to_load=("validation",) if pilot else (("physical","exact_roll") if job["representation"].endswith("polar") else ("physical",))
        required={"metadata.json","metrics.json","history.csv","environment.txt","attempts.jsonl"}
        required.update(f"{suite}{suffix}" for suite in suites_to_load for suffix in (".npz","_conditions.json"))
        if complete["state"]!="complete" or not required<=set(complete["artifacts"]):
            raise ValueError(f"Invalid completion record: {expected_id}")
        for filename,sha in complete["artifacts"].items():
            if Path(filename).name!=filename or digest((directory/filename).read_bytes())!=sha:
                raise ValueError(f"Corrupt/changed result file: {expected_id}/{filename}")
        meta=read_json(directory/"metadata.json")
        if meta["protocol_sha256"]!=digest(canonical(protocol)) or meta["job"]!=job:
            raise ValueError("Mixed study protocols/jobs.")
        if protocol["config"].get("experiment") == "kth_blurpool_224_v1":
            from lpspecnet.kth_blurpool import validate_metadata
            validate_metadata(protocol, meta)
        if protocol["config"].get("experiment") in {"outex_lpspecnet_representations_224_v1", "kth_lpspecnet_representations_224_v1"}:
            from lpspecnet.representation_backbones import validate_metadata
            validate_metadata(protocol, meta)
        if protocol["config"].get("experiment") == "kth_flp_ablation_224_v1":
            from lpspecnet.kth_flp_ablation import validate_metadata
            validate_metadata(protocol, meta)
        if protocol["config"].get("experiment") == "kth_flp_components_224_v1":
            from lpspecnet.kth_flp_components import validate_metadata
            validate_metadata(protocol, meta)
        if protocol["config"].get("experiment") == "kth_squeezenet_flp_components_224_v1":
            from lpspecnet.kth_squeezenet_flp import validate_metadata
            validate_metadata(protocol, meta)
        pair=(job.get("backbone"),job["seed"])
        initial_hash=meta["initial_parameters_sha256" if ablation else "initial_state_sha256"]
        if pair in initial and initial[pair]!=initial_hash:
            raise ValueError("Models did not share identical initialization for a paired seed/backbone.")
        initial[pair]=initial_hash
        versions={k:meta["runtime"][k] for k in ("python","torch","numpy","opencv","cuda","cudnn","device","deterministic_algorithms")}
        if ablation:versions["torchvision"]=meta["runtime"]["torchvision"]
        if software is not None and versions!=software:raise ValueError("Mixed training software/device settings.")
        software=versions
        physical_conditions=[{"angle":a,"dx":dx,"dy":dy} for dx,dy in protocol["config"]["translations"] for a in protocol["config"]["rotation_degrees"]]
        if not pilot:
            conditions=read_json(directory/"physical_conditions.json")
            if conditions!=physical_conditions:raise ValueError("Physical transformation grids differ.")
        suites={}
        for suite in suites_to_load:
            if suite=="exact_roll" and not job["representation"].endswith("polar"):continue
            with np.load(directory/f"{suite}.npz",allow_pickle=False) as archive:
                arrays={k:archive[k] for k in archive.files}
            suite_conditions=read_json(directory/f"{suite}_conditions.json")
            if suite=="validation" and suite_conditions!=[{"identity":True}]:raise ValueError("Validation identity condition differs.")
            if suite=="exact_roll" and suite_conditions!=[{"roll_bins":k} for k in protocol["config"]["exact_roll_bins"]]:
                raise ValueError("Exact-roll grids differ.")
            if not np.array_equal(arrays["source_ids"],ids) or not np.array_equal(arrays["labels"],labels) or not np.array_equal(arrays["native_angles"],native_angles):
                raise ValueError("Held-out source order, labels, or acquisition angles differ.")
            shape=(len(suite_conditions),len(ids));n_classes=len(manifest["classes"])
            if "logits" in arrays:
                logits=arrays["logits"]
                if "predictions" in arrays or logits.shape!=(*shape,n_classes) or not np.isfinite(logits).all():
                    raise ValueError("Invalid prediction array.")
                predictions=logits.argmax(-1)
            else:
                predictions=arrays.get("predictions")
                if (predictions is None or predictions.shape!=shape or predictions.dtype.kind not in "iu"
                        or np.any(predictions<0) or np.any(predictions>=n_classes)):
                    raise ValueError("Invalid compact prediction array.")
            correct=predictions==labels
            class_accuracy=np.stack([correct[:,labels==c].mean(1) for c in range(len(manifest["classes"]))],axis=1)
            suites[suite]={"conditions":suite_conditions,"predicted":predictions,"correct":correct,
                           "class_accuracy":class_accuracy,"balanced":class_accuracy.mean(1),
                           "consistency":(predictions==predictions[0]).mean(1)}
        with (directory/"history.csv").open() as f:history=list(csv.DictReader(f))
        if [int(row["epoch"]) for row in history]!=list(range(1,protocol["config"]["epochs"]+1)):
            raise ValueError("Incomplete/mixed training histories.")
        if ablation:
            from lpspecnet.squeezenet_ablation import convergence_metrics
            convergence_metrics(history)
        loaded.append({"job":job,"metadata":meta,"history":history,"suites":suites,
                       "completion_sha256":digest((directory/"complete.json").read_bytes())})
    if protocol["config"].get("experiment") == "outex_training_check_v1":
        from lpspecnet.training_check import validate_runs
        validate_runs(results, protocol, manifest, loaded, phase)
    return protocol,manifest,loaded


def csv_file(path, rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def paired_interval(spatial, fourier, worst=False, repetitions=2000):
    """Class-cluster interval, conditional on the fitted seeds and this test suite."""
    rng=np.random.default_rng(2026);values=[];classes=spatial.shape[-1]
    for _ in range(repetitions):
        indices=rng.integers(classes,size=classes)
        a=spatial[:,:,indices].mean(-1);b=fourier[:,:,indices].mean(-1)
        delta=(b.min(1)-a.min(1)) if worst else (b[:,0]-a[:,0])
        values.append(delta.mean())
    return np.percentile(values,[2.5,97.5]).tolist()


def analyze(results, analysis_id="v1", reference_results=None):
    results=Path(results);safe_name(analysis_id)
    protocol,manifest,runs=load_study(results)
    if protocol.get("kind") == "native_representations_v1":
        if 'backfill' in protocol:
            from lpspecnet.component_backfill import analyze as analyze_backfill
            return analyze_backfill(results, analysis_id, protocol, manifest, runs)
        if protocol['config']['dataset'] == 'malwarebazaar':
            from lpspecnet.malware_matrix import analyze
            return analyze(results, analysis_id, protocol, manifest, runs)
        if protocol["config"]["dataset"] in ("ucmerced", "1200tex", "aid"):
            from lpspecnet.full_images import analyze as analyze_full
            return analyze_full(results, analysis_id, protocol, manifest, runs)
        if protocol["config"]["dataset"] in ("eurosat", "cifar10"):
            from lpspecnet.eurosat import analyze as analyze_eurosat
            return analyze_eurosat(results, analysis_id, protocol, manifest, runs)
        from lpspecnet.native_analysis import analyze as analyze_native
        return analyze_native(results, analysis_id, protocol, manifest, runs)
    if protocol.get("kind") == "inference_timing":
        from lpspecnet.inference_timing import analyze as analyze_timing
        return analyze_timing(results, analysis_id)
    if protocol["config"].get("experiment") == "kth_blurpool_224_v1":
        from lpspecnet.kth_blurpool import analyze as analyze_blurpool
        return analyze_blurpool(results, analysis_id, protocol, manifest, runs, reference_results)
    if protocol["config"].get("experiment") in {"outex_lpspecnet_representations_224_v1", "kth_lpspecnet_representations_224_v1"}:
        from lpspecnet.representation_backbones import analyze as analyze_backbones
        return analyze_backbones(results, analysis_id, protocol, manifest, runs, reference_results)
    if "experiment" in protocol["config"]:
        if reference_results is not None:raise ValueError("The backbone ablation uses all-new fits; no reference study.")
        from lpspecnet.matched import experiment_module
        return experiment_module(protocol["config"]).analyze(results, analysis_id, protocol, manifest, runs)
    kth=protocol["config"]["dataset"] == "kth_tips2b"
    polar_control=protocol["config"]["representations"] == ["spatial_linearpolar"]
    if kth:
        if reference_results is not None:raise ValueError("KTH fits both arms; no reused reference.")
        pair_reps=("spatial_logpolar","spatial_linearpolar")
        difference_key="mean_linearpolar_minus_logpolar_pp"
        difference_label="Spatial linear-polar − spatial log-polar"
    elif polar_control:
        from lpspecnet.polar_control import comparison_runs
        runs=comparison_runs(protocol,manifest,runs,reference_results)
        pair_reps=("spatial_linearpolar","spatial_logpolar")
        difference_key="mean_logpolar_minus_linearpolar_pp"
        difference_label="Spatial log-polar − spatial linear-polar"
    else:
        if reference_results is not None:raise ValueError("Reference results apply only to the registered polar control.")
        pair_reps=("spatial_logpolar","fourier_logpolar")
        difference_key="mean_fourier_minus_spatial_pp"
        difference_label="Fourier LP − spatial LP"
    destination=results/"analysis"/analysis_id
    if destination.exists():raise FileExistsError("Analysis exists. Use a new --analysis-id to preserve it.")
    destination.mkdir(parents=True)
    figures=destination/"figures";figures.mkdir()
    cfg=protocol["config"];representations=list(pair_reps) if polar_control else cfg["representations"]
    grouped={rep:[r for r in runs if r["job"]["representation"]==rep] for rep in representations}
    smoke="SYNTHETIC SMOKE — NOT RESEARCH RESULTS\n" if protocol["synthetic_smoke"] else ""
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        if smoke:fig.suptitle(smoke.strip(),color="darkred",fontsize=11)
        fig.tight_layout()
        fig.savefig(figures/f"{name}.png",dpi=180,bbox_inches="tight")
        fig.savefig(figures/f"{name}.pdf",bbox_inches="tight")
        plt.close(fig)
    rows=[]; curves=[];aggregates=[]
    for rep,subset in grouped.items():
        for run in subset:
            physical=run["suites"]["physical"]
            values={"native_balanced_accuracy":float(physical["balanced"][0]),
                    "minimum_balanced_accuracy":float(physical["balanced"].min()),
                    "mean_transformed_accuracy":float(physical["balanced"].mean()),
                    "always_correct_fraction":float(physical["correct"].all(0).mean())}
            rows.append({"representation":rep,"seed":run["job"]["seed"],**({"fold":run["job"]["fold"]} if kth else {}),**values})
            for suite,data in run["suites"].items():
                for i,condition in enumerate(data["conditions"]):
                    curves.append({"representation":rep,"seed":run["job"]["seed"],**({"fold":run["job"]["fold"]} if kth else {}),"suite":suite,
                                   "angle":condition.get("angle",""),"dx":condition.get("dx",""),"dy":condition.get("dy",""),
                                   "roll_bins":condition.get("roll_bins",""),"balanced_accuracy":float(data["balanced"][i]),
                                   "prediction_consistency":float(data["consistency"][i])})
        for metric in values:
            vals=[r[metric] for r in rows if r["representation"]==rep]
            aggregates.append({"representation":rep,"metric":metric,"mean":float(np.mean(vals)),
                               ("fold_sd" if kth else "seed_sd"):float(np.std(vals,ddof=1)) if len(vals)>1 else None,("n_folds" if kth else "n_seeds"):len(vals)})
    csv_file(destination/"per_run_metrics.csv",rows);csv_file(destination/"aggregate_metrics.csv",aggregates)
    csv_file(destination/"transformation_metrics.csv",curves)
    paired=[]
    a=np.stack([r["suites"]["physical"]["class_accuracy"] for r in grouped[pair_reps[0]]])
    b=np.stack([r["suites"]["physical"]["class_accuracy"] for r in grouped[pair_reps[1]]])
    for worst in (False,True):
        metric="minimum_balanced_accuracy" if worst else "native_balanced_accuracy"
        delta=(b.mean(-1).min(1)-a.mean(-1).min(1)) if worst else (b[:,0].mean(-1)-a[:,0].mean(-1))
        low,high=(None,None) if kth else paired_interval(a,b,worst)
        paired.append({"metric":metric,difference_key:float(100*delta.mean()),
                       **({} if kth else {"class_bootstrap_lower_pp":100*low,"class_bootstrap_upper_pp":100*high}),
                       ("per_fold_differences_pp" if kth else "per_seed_differences_pp"):(100*delta).tolist()})
    write_json(destination/"paired_comparison.json",paired)
    unit="fold" if kth else "seed"
    differences_key=f"per_{unit}_differences_pp"
    units=cfg["folds"] if kth else cfg["seeds"]
    csv_file(destination/f"paired_{unit}_differences.csv",[
        {unit:value,**{p["metric"]+"_difference_pp":p[differences_key][i] for p in paired}}
        for i,value in enumerate(units)])
    # Learning curves expose failures to converge; test is never evaluated during training.
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for rep,subset in grouped.items():
        for metric,ax in zip(("train_loss","train_accuracy"),axes):
            values=np.array([[float(row[metric]) for row in r["history"]] for r in subset])
            xs=np.arange(1,values.shape[1]+1)
            ax.plot(xs,values.mean(0),label=LABELS[rep],color=COLORS[rep])
            for curve in values:ax.plot(xs,curve,alpha=.2,color=COLORS[rep],lw=.7)
            ax.set(xlabel="Epoch",ylabel=metric.replace("_"," "));ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);save(fig,"training_curves")
    if all(all(row.get("eval_train_loss") for row in r["history"]) for r in runs):
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for rep,subset in grouped.items():
            for metric,ax in zip(("eval_train_loss","eval_train_accuracy"),axes):
                values=np.array([[float(row[metric]) for row in r["history"]] for r in subset])
                xs=np.arange(1,values.shape[1]+1)
                ax.plot(xs,values.mean(0),label=LABELS[rep],color=COLORS[rep])
                for curve in values:ax.plot(xs,curve,alpha=.2,color=COLORS[rep],lw=.7)
                ax.set(xlabel="Epoch",ylabel=metric.replace("_"," "));ax.grid(alpha=.2)
        axes[0].legend(fontsize=8);save(fig,"training_eval_curves")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,metric,title in zip(axes,("native_balanced_accuracy","minimum_balanced_accuracy"),("Native held-out images","Worst condition in registered physical grid")):
        for i,rep in enumerate(representations):
            vals=np.array([r[metric] for r in rows if r["representation"]==rep])*100
            ax.bar(i,vals.mean(),color=COLORS[rep],alpha=.65)
            ax.scatter(np.full(len(vals),i),vals,color="black",s=16,zorder=3)
        ax.set_xticks(range(len(representations)),[LABELS[r].replace(" ","\n") for r in representations])
        ax.set(ylabel="Balanced accuracy (%)",ylim=(0,102),title=title);ax.grid(axis="y",alpha=.2)
    save(fig,"accuracy_comparison")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for rep,subset in grouped.items():
        conditions=subset[0]["suites"]["physical"]["conditions"]
        indices=[i for i,c in enumerate(conditions) if c["dx"]==c["dy"]==0]
        for ax,key in zip(axes,("balanced","consistency")):
            values=np.array([r["suites"]["physical"][key][indices] for r in subset])*100
            ax.plot(cfg["rotation_degrees"],values.mean(0),label=LABELS[rep],color=COLORS[rep])
            ax.fill_between(cfg["rotation_degrees"],values.min(0),values.max(0),alpha=.13,color=COLORS[rep])
            ax.set(xlabel="Additional image rotation (degrees)",ylabel="Balanced accuracy (%)" if key=="balanced" else "Prediction consistency (%)",ylim=(-1,101));ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);save(fig,"physical_rotation")
    if not kth:
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        for ax,rep in zip(axes,pair_reps):
            values=np.mean([r["suites"]["physical"]["balanced"] for r in grouped[rep]],axis=0)
            grid=values.reshape(len(cfg["translations"]),len(cfg["rotation_degrees"]))*100
            im=ax.imshow(grid,aspect="auto",vmin=0,vmax=100,cmap="viridis")
            ax.set_xticks(range(len(cfg["rotation_degrees"])),cfg["rotation_degrees"],rotation=60)
            ax.set_yticks(range(len(cfg["translations"])),[f"({dx}, {dy})" for dx,dy in cfg["translations"]])
            ax.set(title=LABELS[rep],xlabel="Rotation (degrees)",ylabel="Translation (dx, dy), pixels")
            fig.colorbar(im,ax=ax,label="Balanced accuracy (%)")
        save(fig,"translation_rotation")
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for rep in pair_reps:
            for ax,key in zip(axes,("balanced","consistency")):
                vals=np.array([r["suites"]["exact_roll"][key] for r in grouped[rep]])*100
                degrees=np.array(cfg["exact_roll_bins"])*360/cfg["image_size"]
                ax.plot(degrees,vals.mean(0),marker="o",label=LABELS[rep],color=COLORS[rep])
                ax.fill_between(degrees,vals.min(0),vals.max(0),alpha=.13,color=COLORS[rep])
                ax.set(xlabel="Exact angular array shift (degrees)",ylabel="Balanced accuracy (%)" if key=="balanced" else "Prediction consistency (%)",ylim=(-1,101));ax.grid(alpha=.2)
        axes[0].legend(fontsize=8);save(fig,"exact_rolls")
    fig,ax=plt.subplots(figsize=(7,4))
    for i,pair in enumerate(paired):
        mean=pair[difference_key]
        if not kth:ax.plot([pair["class_bootstrap_lower_pp"],pair["class_bootstrap_upper_pp"]],[i,i],color="#176B87",lw=3)
        ax.scatter([mean],[i],color="#176B87",s=45)
        if kth:
            for j,(fold,value) in enumerate(zip(units,pair[differences_key])):
                y=i+.10+j*.045
                ax.scatter(value,y,color="black",s=18)
                ax.annotate(fold.upper(),(value,y),xytext=(5,0),textcoords="offset points",fontsize=8)
        else:
            ax.scatter(pair[differences_key],np.full(len(units),i+.1),color="black",s=18)
    ax.axvline(0,color="gray",ls="--");ax.set_yticks([0,1],["Native accuracy","Worst physical condition"])
    ax.set(xlabel=f"{difference_label} (percentage points)",title="Paired specimen folds; no confidence interval" if kth else "Paired seeds; interval resamples texture classes")
    save(fig,"paired_comparison")
    n=len(manifest["classes"])
    fig,axes=plt.subplots(1,len(representations),figsize=(5*len(representations),5),squeeze=False)
    for ax,rep in zip(axes[0],representations):
        matrix=np.zeros((n,n),dtype=int)
        for run in grouped[rep]:
            labels=np.array([r["label"] for r in job_manifest(manifest,run["job"])["records"] if r["split"]=="test"])
            np.add.at(matrix,(labels,run["suites"]["physical"]["predicted"][0]),1)
        normalized=matrix/np.maximum(matrix.sum(1,keepdims=True),1)
        im=ax.imshow(normalized,vmin=0,vmax=1,cmap="Blues");ax.set(title=LABELS[rep],xlabel="Predicted class index",ylabel="True class index")
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04,label="Fraction of true class")
        ticks=np.arange(0,n,max(1,n//8));ax.set_xticks(ticks);ax.set_yticks(ticks)
        np.savetxt(destination/f"confusion_{rep}.csv",matrix,fmt="%d",delimiter=",")
    save(fig,"native_confusion")
    write_json(destination/"class_names.json",manifest["classes"])
    lines=[f"# {smoke}{protocol['study']} — matched representation results", "",
           "All registered jobs passed source/label/grid/initialization/software and file-integrity checks.", "",
           f"| Representation | Native mean (%) | Worst-grid mean (%) | {unit.title()}s |", "|---|---:|---:|---:|"]
    for rep in representations:
        selected=[r for r in rows if r["representation"]==rep]
        lines.append(f"| {LABELS[rep]} | {100*np.mean([r['native_balanced_accuracy'] for r in selected]):.2f} | {100*np.mean([r['minimum_balanced_accuracy'] for r in selected]):.2f} | {len(selected)} |")
    lines += ["", "## Primary paired comparison"]
    for pair in paired:
        if kth:
            lines += ["",f"{pair['metric']}: {difference_label} = {pair[difference_key]:+.2f} pp; folds A–D: {pair[differences_key]} pp."]
            continue
        lines += ["",f"{pair['metric']}: {difference_label} = {pair[difference_key]:+.2f} pp; class-cluster 95% bootstrap interval [{pair['class_bootstrap_lower_pp']:+.2f}, {pair['class_bootstrap_upper_pp']:+.2f}] pp."]
    if not kth:
        context=("Both spatial polar arms use the same CNN, angular circular padding, stage BlurPool, seeds, training schedule, image center and sampled radial endpoints. Linear spacing changes the allocation of radial samples; equal support does not make information weighting identical. The spatial log-polar runs were reused through the frozen reference contract. No scale robustness is tested."
                 if polar_control else "Both LP arms use the same CNN, circular padding, stage BlurPool, seeds and optimizer; Cartesian references use nonperiodic padding and are contextual controls. The spatial LP origin is the image pixel center; the Fourier LP origin is the FFT DC bin.")
        lines += ["", "Intervals resample the texture classes with all images/angles and paired fitted seeds kept together. They are conditional on these fitted models and this suite; they do not measure new-specimen population uncertainty. Black points show individual seeds, not independent datasets. Rotation bands show the seed range, not confidence intervals.",
                  "", "The minimum metric is the minimum class-balanced accuracy across the registered physical grid, averaged over seeds. It differs from the fraction of images correct under every perturbation. Native acquisition angles and additional synthetic rotations are distinct.",
                  "", context + " Exact array rolls are not physical rotations.",
                  "", "No statistical or publication success verdict is generated automatically. Inspect convergence, paired differences, and the audit's decision gates before extending the study."]
    else:
        native=paired[0][differences_key];worst=paired[1][difference_key]
        gate=paired[0][difference_key]>=2 and sum(v>0 for v in native)>=3 and worst>=-1
        gpu_pairs={fold:{r["job"]["representation"]:r["metadata"]["runtime"]["gpu"] for r in runs if r["job"]["fold"]==fold} for fold in cfg["folds"]}
        write_json(destination/"decision_gate.json", {"exploratory_gate_met":gate,"not_a_significance_test":True,
            "native_mean_gain_pp":paired[0][difference_key],"positive_native_folds":sum(v>0 for v in native),
            "worst_rotation_mean_difference_pp":worst,"gpu_by_fold_and_arm":gpu_pairs})
        lines += ["One seed (42), four fixed specimen folds with overlapping training sets. Fold SD, points and rotation bands describe fold variation, not confidence intervals or optimization variance.",
                  "", "Primary: native unseen-specimen balanced accuracy. Secondary: minimum accuracy and prediction consistency over 13 additional physical rotations (0–180°, no translation). All acquisition scales are retained; no held-out-scale conclusion. The exact-roll file contains only an identity sanity check.",
                  "", "Both spatial arms share initialization, CNN, training order/policy, center and sampled radial endpoints. Images are grayscale, center-square cropped and resized with bilinear interpolation. No augmentation, Fourier, DSP or pretraining; fixed final epoch, no test selection.",
                  "", f"Exploratory practical gate met: {gate}. Requires linear−log native mean ≥2 pp, positive in ≥3/4 folds and worst-rotation mean harm ≤1 pp. Inspect convergence before interpretation; this is not a significance test or publication verdict.",
                  "", f"GPU architecture by fold/arm: {gpu_pairs}. Mixed architectures must be disclosed; determinism does not imply cross-hardware identity."]
    (destination/"SUMMARY.md").write_text("\n".join(lines)+"\n")
    write_json(destination/"analysis_manifest.json",{"created_at":now(),"protocol_sha256":digest(canonical(protocol)),
        "reference":protocol.get("polar_control",{}).get("reference"),
        "source_manifest":source_manifest(),"inputs":{r["job"]["run_id"]:r["completion_sha256"] for r in runs},
        "bootstrap":None if kth else {"unit":"texture_class","repetitions":2000,"seed":2026,"conditional_on_fitted_models":True}})
    print(f"Saved validated analysis: {destination}")
    return destination


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",required=True,type=Path)
    parser.add_argument("--analysis-id",default="v1",type=safe_name)
    parser.add_argument("--reference-results",type=Path)
    args=parser.parse_args();analyze(args.results,args.analysis_id,args.reference_results)


if __name__=="__main__":main()
