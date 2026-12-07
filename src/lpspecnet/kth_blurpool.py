"""Eight KTH circular + BlurPool fits paired with the completed circular-only controls."""
from __future__ import annotations
import ast
from pathlib import Path
import zipfile
import numpy as np
from lpspecnet import matched as m, kth_backbone
from lpspecnet.polar_control import VERSION_KEYS
from lpspecnet.squeezenet_ablation import BACKBONES, convergence_metrics

EXPERIMENT = "kth_blurpool_224_v1"
REFERENCE = "kth_backbone_224_v1"
RUNTIME_KEYS = (*VERSION_KEYS, "torchvision")


def validate_config(config):
    kth_backbone.validate_config(dict(config, experiment=REFERENCE))
    if config.get("experiment") != EXPERIMENT:
        raise ValueError("Use the registered KTH BlurPool experiment.")


def validate_protocol(config, smoke=False):
    m.validate_config(config)
    kth_backbone.validate_protocol(dict(config, experiment=REFERENCE), smoke)


def study_jobs(config):
    validate_config(config)
    return [dict(job, blurpool=True, run_id=job["run_id"].replace("__bp-0__", "__bp-1__"))
            for job in kth_backbone.study_jobs(dict(config, experiment=REFERENCE))]


def protocol_details(config):
    details = kth_backbone.protocol_details(config)
    details.update(
        model="CNN-only LP-SpecNet vs scratch SqueezeNet 1.1; circular padding AND BlurPool on",
        budget="eight new fits: two backbones x four specimen folds, seed 42; reuse eight completed circular-only controls",
        primary_endpoint="within-backbone native balanced accuracy: BlurPool on minus off, paired by specimen fold",
        initialization="same learned initial parameters and loader seed as circular-only controls; fixed BlurPool buffers are not learned parameters",
        blurpool="existing Outex ablation treatment: stem plus three downsampling stages; dense original operator then fixed binomial filter and stride two; angular circular padding retained",
        scope="bounded follow-up motivated by previously inspected Outex/KTH results; no rotation augmentation, new recipe search or automatic extensions",
    )
    return details


def compatible_source(reference):
    """Verify the reference archive and preserve all shared numerical training code."""
    provenance = Path(reference)/"provenance"
    source = m.read_json(provenance/"source_manifest.json")
    with zipfile.ZipFile(provenance/"source_snapshot.zip") as archive:
        for path, sha in source.items():
            if m.digest(archive.read(path)) != sha:
                raise ValueError(f"Reference source snapshot is corrupt: {path}")
            if path.startswith("src/") and path not in {
                "src/lpspecnet/matched.py", "src/lpspecnet/matched_analysis.py",
                "src/lpspecnet/inference_timing.py", "src/lpspecnet/kth_blurpool.py",
            } and m.digest((m.REPO/path).read_bytes()) != sha:
                raise ValueError(f"Shared scientific source changed: {path}")
        old = ast.parse(archive.read("src/lpspecnet/matched.py"))
    new = ast.parse((m.REPO/"src/lpspecnet/matched.py").read_text())
    hook = ast.parse(
        'if config.get("experiment") == "kth_blurpool_224_v1":\n'
        '    from lpspecnet.kth_blurpool import validate_metadata\n'
        '    validate_metadata(protocol, metadata)\n').body[0]

    class RemoveNewGuard(ast.NodeTransformer):
        def visit_If(self, node):
            return None if ast.dump(node) == ast.dump(hook) else self.generic_visit(node)

    for tree in (old, new):
        RemoveNewGuard().visit(tree)
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.FunctionDef) and node.name in {"experiment_module", "validate_config", "prepare"})]
    if ast.dump(old) != ast.dump(new):
        raise ValueError("Reference training/evaluation implementation changed beyond registration and the reference guard.")
    return dict(reference_source_sha256=m.digest(m.canonical(source)),
                checked="all archived file hashes; shared src files; matched AST except registration/preparation and new metadata guard")


def reference_identity(protocol, runs):
    return dict(study=protocol["study"], protocol_sha256=m.digest(m.canonical(protocol)),
                manifest_sha256=protocol["manifest_sha256"],
                runs={r["job"]["run_id"]: dict(
                    metadata_sha256=m.digest(m.canonical(r["metadata"])),
                    history_sha256=m.digest(m.canonical(r["history"])),
                    predictions_sha256={s: m.digest(np.asarray(d["predicted"], dtype="<i8").tobytes())
                                        for s, d in r["suites"].items()}) for r in runs})


def check_config(config, reference, smoke):
    if (reference["config"].get("experiment") != REFERENCE
            or dict(config, experiment=REFERENCE) != reference["config"]
            or smoke != reference["synthetic_smoke"] or reference["augmentation"] != "none"):
        raise ValueError("BlurPool/reference settings differ beyond the registered BlurPool treatment.")


def prepare_reference(root, manifest, config, smoke):
    from lpspecnet.matched_analysis import load_study
    import torchvision
    reference = Path(root)/"results"/REFERENCE
    protocol, original_manifest, runs = load_study(reference)
    check_config(config, protocol, smoke)
    if manifest != original_manifest:
        raise ValueError("BlurPool/reference datasets differ.")
    source_check = compatible_source(reference)
    runtime = {k: runs[0]["metadata"]["runtime"][k] for k in RUNTIME_KEYS}
    local = dict(m.runtime(m.torch.device("cpu")), torchvision=torchvision.__version__)
    if any(local[k] != runtime[k] for k in RUNTIME_KEYS if k not in {"device", "deterministic_algorithms"}):
        raise ValueError("Preparation software differs from reference training; restore the original environment.")
    contract = dict(reference=reference_identity(protocol, runs), source_compatibility=source_check,
                    runtime=runtime, initializations={
                        r["job"]["backbone"]: {k: r["metadata"][k] for k in ("initial_parameters_sha256", "parameters")}
                        for r in runs})
    print(f"Frozen {len(runs)} completed controls from {REFERENCE}; exactly eight NEW fits.")
    return contract


def validate_metadata(protocol, metadata):
    contract = protocol.get("blurpool_control")
    if not contract:
        raise ValueError("Missing frozen BlurPool reference contract; prepare the study with its completed controls present.")
    expected = contract["initializations"][metadata["job"]["backbone"]]
    if any(metadata[k] != v for k, v in expected.items()):
        raise ValueError("BlurPool/reference learned initialization or parameter count differs.")
    if any(metadata["runtime"][k] != contract["runtime"][k] for k in RUNTIME_KEYS):
        raise ValueError("BlurPool/reference training software/device settings differ.")


def comparison_runs(protocol, manifest, runs, reference_results):
    from lpspecnet.matched_analysis import load_study
    if reference_results is None:
        raise ValueError("Supply --reference-results results/kth_backbone_224_v1 for the paired BlurPool analysis.")
    original, original_manifest, controls = load_study(reference_results)
    check_config(protocol["config"], original, protocol["synthetic_smoke"])
    contract = protocol.get("blurpool_control")
    if (not contract or original_manifest != manifest
            or reference_identity(original, controls) != contract["reference"]):
        raise ValueError("Reference no longer matches the frozen BlurPool contract.")
    for run in runs:
        validate_metadata(protocol, run["metadata"])
    return controls + runs


def analyze(results, analysis_id, protocol, manifest, runs, reference_results):
    from lpspecnet.matched_analysis import csv_file
    import matplotlib.pyplot as plt
    runs = comparison_runs(protocol, manifest, runs, reference_results)
    destination = results/"analysis"/analysis_id
    if destination.exists():
        raise FileExistsError("Analysis exists; choose a new ID.")
    figures = destination/"figures"; figures.mkdir(parents=True)
    folds = protocol["config"]["folds"]
    indexed = {(r["job"]["backbone"], r["job"]["blurpool"], r["job"]["fold"]): r for r in runs}
    metrics, curves, convergence = [], [], []
    for r in runs:
        data = r["suites"]["physical"]
        identity = dict(r["job"], study=r["metadata"]["protocol"]["study"],
                        reused_control=not r["job"]["blurpool"])
        metrics.append(dict(identity, native=float(data["balanced"][0]),
                            worst_rotation=float(data["balanced"].min()), mean_rotation=float(data["balanced"].mean()),
                            parameters=r["metadata"]["parameters"], gpu=r["metadata"]["runtime"]["gpu"]))
        convergence.append(dict(identity, **convergence_metrics(r["history"])))
        for i, condition in enumerate(data["conditions"]):
            curves.append(dict(identity, **condition, balanced_accuracy=float(data["balanced"][i]),
                               prediction_consistency=float(data["consistency"][i])))
    keys = ("native", "worst_rotation", "mean_rotation")
    paired, aggregate = [], []
    for backbone in BACKBONES:
        for fold in folds:
            pair = {r["blurpool"]: r for r in metrics if r["backbone"] == backbone and r["fold"] == fold}
            paired.append(dict(backbone=backbone, fold=fold, **{
                key+"_BP_on_minus_off_pp": 100*(pair[True][key]-pair[False][key]) for key in keys}))
        for blur in (False, True):
            for key in keys:
                values = [r[key] for r in metrics if r["backbone"] == backbone and r["blurpool"] == blur]
                aggregate.append(dict(backbone=backbone, blurpool=blur, metric=key, mean=float(np.mean(values)),
                                      fold_sd=float(np.std(values, ddof=1)), n_folds=len(folds)))
    for name, rows in (("per_run_metrics", metrics), ("transformation_metrics", curves), ("convergence", convergence),
                       ("paired_differences", paired), ("aggregate_metrics", aggregate)):
        csv_file(destination/f"{name}.csv", rows)

    def save(fig, name):
        if protocol["synthetic_smoke"]:
            fig.suptitle("SYNTHETIC SMOKE — NOT RESEARCH RESULTS", color="darkred")
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(figures/f"{name}.{suffix}", dpi=160)
        plt.close(fig)

    # Separate backbones keep eight overlaid fold curves readable.
    for backbone in BACKBONES:
        for mode in ("train", "eval_train"):
            fig, axes = plt.subplots(1, 2, figsize=(13, 4))
            for i, fold in enumerate(folds):
                for blur in (False, True):
                    history = indexed[backbone, blur, fold]["history"]
                    for ax, metric in zip(axes, ("loss", "accuracy")):
                        ax.plot([int(h["epoch"]) for h in history],
                                [float(h[f"{mode}_{metric}"]) for h in history],
                                color=f"C{i}", linestyle="-" if blur else "--",
                                label=f"{fold.upper()} · BP {'on (new)' if blur else 'off (reused)'}")
                        ax.set(xlabel="Epoch", ylabel=f"{mode.replace('_', ' ')} {metric}", title=backbone)
                        ax.grid(alpha=.2)
            axes[0].legend(ncol=2, fontsize=8)
            save(fig, f"{backbone}_{mode}_convergence")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for row, backbone in enumerate(BACKBONES):
        for ax, key in zip(axes[row], keys[:2]):
            for blur in (False, True):
                values = [next(r[key] for r in metrics if r["backbone"] == backbone and r["fold"] == f
                               and r["blurpool"] == blur)*100 for f in folds]
                ax.plot(range(4), values, marker="o", label="Circ + BP (new)" if blur else "Circ only (reused)")
            ax.set_xticks(range(4), [f.upper() for f in folds])
            ax.set(xlabel="Held-out specimen fold", ylabel="Balanced accuracy (%)",
                   title=f"{backbone}: {key.replace('_', ' ')}", ylim=(0, 101))
            ax.grid(alpha=.2); ax.legend()
    save(fig, "fold_accuracy")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, backbone in enumerate(BACKBONES):
        for ax, key in zip(axes[row], ("balanced", "consistency")):
            for blur in (False, True):
                values = np.array([indexed[backbone, blur, f]["suites"]["physical"][key] for f in folds])*100
                xs = protocol["config"]["rotation_degrees"]
                ax.plot(xs, values.mean(0), label="Circ + BP (new)" if blur else "Circ only (reused)")
                ax.fill_between(xs, values.min(0), values.max(0), alpha=.15)
            ax.set(xlabel="Additional synthetic image rotation (degrees)", title=backbone, ylim=(0, 101),
                   ylabel="Balanced accuracy (%)" if key == "balanced" else "Prediction consistency (%)")
            ax.grid(alpha=.2); ax.legend()
    save(fig, "physical")
    for backbone in BACKBONES:
        for blur in (False, True):
            confusion = np.zeros((len(manifest["classes"]), len(manifest["classes"])), dtype=int)
            for fold in folds:
                run = indexed[backbone, blur, fold]
                labels = [x["label"] for x in m.job_manifest(manifest, run["job"])["records"] if x["split"] == "test"]
                np.add.at(confusion, (labels, run["suites"]["physical"]["predicted"][0]), 1)
            np.savetxt(destination/f"confusion_{backbone}_bp-{int(blur)}.csv", confusion, fmt="%d", delimiter=",")
    m.write_json(destination/"class_names.json", manifest["classes"])
    flagged = [r["run_id"] for r in convergence if r["review_needed"]]
    lines = [f"# {'SYNTHETIC SMOKE — ' if protocol['synthetic_smoke'] else ''}{protocol['study']}", "",
             "Eight new circular + BlurPool fits; eight completed circular-only controls reused. "
             "Both backbones: 224×224 ordinary polar, four specimen folds, seed 42, 300 epochs in the research protocol. "
             "No training augmentation; fixed final checkpoint.", "",
             "| Backbone | Circ only native mean ± fold SD (%) | Circ + BP native mean ± fold SD (%) | BP gain (pp) | Worst-rotation gain (pp) |",
             "|---|---:|---:|---:|---:|"]
    for backbone in BACKBONES:
        values = {r["blurpool"]: r for r in aggregate if r["backbone"] == backbone and r["metric"] == "native"}
        deltas = [r for r in paired if r["backbone"] == backbone]
        cells = [f"{100*values[b]['mean']:.2f} ± {100*values[b]['fold_sd']:.2f}" for b in (False, True)]
        lines.append(f"| {backbone} | {' | '.join(cells)} | "
                     f"{np.mean([r['native_BP_on_minus_off_pp'] for r in deltas]):+.2f} | "
                     f"{np.mean([r['worst_rotation_BP_on_minus_off_pp'] for r in deltas]):+.2f} |")
    lines += ["", f"Convergence review flags: {len(flagged)}/16 including reused controls. See convergence.csv and four learning-curve figures. "
              "Flags do not authorize extra epochs or fits; test accuracy is not tracked per epoch.",
              "Primary: within-backbone native balanced-accuracy difference, BP on minus off, with all four paired folds shown. "
              "Report mixed signs and convergence issues; improved prediction consistency alone is not improved recognition.",
              "Fold SD and rotation bands (fold range) are descriptive, not confidence intervals. One seed; training folds overlap. "
              "All acquisition scales remain in train/test. Additional rotations are synthetic evaluation warps only; zero exact roll is a sanity check.",
              "Native confusion matrices pool each original image once per cell, rows true and columns predicted, ordered by class_names.json.",
              "This is a follow-up informed by inspected results, not a fresh independent benchmark or an optimized KTH recipe. "
              "The reused controls span GPU models; software/device settings and learned initialization are checked, GPU model is disclosed per run. "
              "No latency claim: the existing BlurPool-off optimization timings do not describe these new models."]
    (destination/"SUMMARY.md").write_text("\n".join(lines)+"\n")
    m.write_json(destination/"analysis_manifest.json", dict(
        created_at=m.now(), protocol_sha256=m.digest(m.canonical(protocol)),
        inputs={r["job"]["run_id"]: r["completion_sha256"] for r in runs},
        reference=protocol["blurpool_control"]["reference"], source_manifest=m.source_manifest(),
        convergence_review_runs=flagged, aggregation_unit="held_out_specimen_fold", bootstrap=None))
    print("Saved KTH BlurPool analysis:", destination)
    return destination
