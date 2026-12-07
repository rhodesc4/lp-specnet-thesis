"""Registered linear-polar control reusing a frozen, completed spatial LP reference."""
from __future__ import annotations
import argparse
import ast
from pathlib import Path
import zipfile
import cv2
import numpy as np
from lpspecnet import matched as m

VERSION_KEYS = ("python", "torch", "numpy", "opencv", "cuda", "cudnn", "device", "deterministic_algorithms")


def linear_radius(n):
    # Match sampled endpoints, not OpenCV's differently interpreted nominal radius.
    return float(np.expm1((n-1)*np.log(n//2)/n)*n/(n-1))


def sampling_geometry(n):
    j = np.arange(n)
    radii = {"spatial_logpolar": np.expm1(j*np.log(n//2)/n),
             "spatial_linearpolar": j*linear_radius(n)/n}
    xx = np.broadcast_to(np.arange(n, dtype=np.float32), (n, n)).copy()
    for rep, flag, radius in (("spatial_logpolar", cv2.WARP_POLAR_LOG, n//2),
                              ("spatial_linearpolar", cv2.WARP_POLAR_LINEAR, linear_radius(n))):
        observed = cv2.warpPolar(xx, (n, n), ((n-1)/2, (n-1)/2), radius,
                                flag + cv2.INTER_LINEAR)[0] - (n-1)/2
        if not np.allclose(observed, radii[rep], atol=1/32, rtol=0):
            raise ValueError("OpenCV sampling law differs from the registered geometry.")
    return {"center": [(n-1)/2]*2, "angular_bins": n, "radial_bins": n,
            "radii_pixels": {k: v.tolist() for k,v in radii.items()},
            "linear_opencv_max_radius": linear_radius(n),
            "interpolation": "bilinear", "endpoint_policy": "same first and last sampled radius"}


def compatible_source(reference):
    """Allow the added arm/analysis, but reject changes to shared scientific code."""
    provenance = Path(reference)/"provenance"
    source = m.read_json(provenance/"source_manifest.json")
    with zipfile.ZipFile(provenance/"source_snapshot.zip") as archive:
        for path, sha in source.items():
            if m.digest(archive.read(path)) != sha:
                raise ValueError(f"Reference source snapshot is corrupt: {path}")
            if path.startswith("src/") and path not in {
                "src/lpspecnet/matched.py", "src/lpspecnet/matched_analysis.py",
                "src/lpspecnet/polar_control.py"}:
                if m.digest((m.REPO/path).read_bytes()) != sha:
                    raise ValueError(f"Shared scientific source changed: {path}")
        old = ast.parse(archive.read("src/lpspecnet/matched.py"))
    new = ast.parse((m.REPO/"src/lpspecnet/matched.py").read_text())
    old_functions = {x.name:x for x in old.body if isinstance(x, ast.FunctionDef)}
    new_functions = {x.name:x for x in new.body if isinstance(x, ast.FunctionDef)}
    # Registration/CLI can evolve; all shared loading, training and evaluation helpers stay fixed.
    exceptions = {"validate_config", "prepare", "represent", "main"}
    for name, node in old_functions.items():
        if name in exceptions:
            continue
        expected = ast.dump(node).replace("value='logpolar'", "value='polar'")
        if expected != ast.dump(new_functions[name]):
            raise ValueError(f"Reference training/evaluation implementation changed: {name}")
    # Only insertion of the new representation branch may differ in represent().
    candidate = new_functions["represent"]
    for node in list(ast.walk(candidate)) + list(ast.walk(old_functions["represent"])):
        if isinstance(node, ast.If) and node.orelse and isinstance(node.orelse[0], ast.If):
            branch = node.orelse[0]
            if "spatial_linearpolar" in ast.dump(branch.test):
                node.orelse = branch.orelse
    if ast.dump(candidate) != ast.dump(old_functions["represent"]):
        raise ValueError("Existing representation implementation changed.")
    return {"reference_source_sha256": m.digest(m.canonical(source)),
            "checked": "shared src files; matched helpers AST; original representation branches AST"}


def reference_identity(protocol, runs):
    selected = [r for r in runs if r["job"]["representation"] == "spatial_logpolar"]
    return {"study": protocol["study"], "protocol_sha256": m.digest(m.canonical(protocol)),
            "manifest_sha256": protocol["manifest_sha256"],
            "runs": {r["job"]["run_id"]: {
                "metadata_sha256": m.digest(m.canonical(r["metadata"])),
                "history_sha256": m.digest(m.canonical(r["history"])),
                # Semantic predictions survive lossless compact packaging.
                "predictions_sha256": {suite: m.digest(np.asarray(data["predicted"], dtype="<i8").tobytes())
                                       for suite,data in r["suites"].items()}}
                     for r in selected}}


def check_config(config, reference_protocol, smoke):
    expected = dict(reference_protocol["config"], representations=["spatial_linearpolar"])
    if config != expected or smoke != reference_protocol["synthetic_smoke"]:
        raise ValueError("Control/reference settings differ beyond radial spacing.")
    if not smoke and (config["epochs"] != 150 or config["seeds"] != [42,43,44]):
        raise ValueError("This control is registered for 150 epochs and seeds 42/43/44.")
    if "spatial_logpolar" not in reference_protocol["config"]["representations"]:
        raise ValueError("Reference has no spatial log-polar arm.")


def prepare(root, study, data_root, config_path, reference_study="outex_lp_150_v1", smoke=False):
    from lpspecnet.matched_analysis import load_study
    root = Path(root); m.safe_name(reference_study)
    reference = root/"results"/reference_study
    protocol, manifest, runs = load_study(reference)
    config = m.read_json(config_path); m.validate_config(config)
    check_config(config, protocol, smoke)
    source_check = compatible_source(reference)
    local_runtime = m.runtime(m.torch.device("cpu"))
    if any(local_runtime[k] != runs[0]["metadata"]["runtime"][k]
           for k in VERSION_KEYS if k not in {"device", "deterministic_algorithms"}):
        raise ValueError("Preparation software differs from reference training; restore the original environment.")
    if m.inspect_data(data_root, smoke) != manifest:
        raise ValueError("Control/reference datasets differ.")
    geometry = sampling_geometry(config["image_size"])
    registered, _, _ = m.prepare(root, study, data_root, config_path, smoke)
    registered["polar_control"] = {
        "reference": reference_identity(protocol, runs), "source_compatibility": source_check,
        "sampling": geometry, "comparison": "spatial_logpolar_minus_spatial_linearpolar",
        "primary": "minimum_balanced_accuracy_over_registered_physical_grid",
        "exploratory_gate": {"minimum_gain_pp": 2, "maximum_native_harm_pp": 1},
        "scope": "exploratory Outex pilot; previously inspected held-out suite; no scale claim"}
    registered["model"] = "CNN-only; k3; circular theta for both polar grids; BP stages; unfiltered stem"
    registered["lp_centers"] = "spatial pixel center (N-1)/2; linear and log(1+r) radii share sampled endpoints"
    for path in (root/"runs"/study/"protocol.json", root/"results"/study/"provenance/protocol.json"):
        m.write_json(path, registered)
    print(f"Reference frozen: {reference_study}; only {len(config['seeds'])} new linear-polar fits.")
    return registered


def comparison_runs(protocol, manifest, runs, reference_results):
    from lpspecnet.matched_analysis import load_study
    contract = protocol.get("polar_control")
    if not contract or not reference_results:
        raise ValueError("Linear-polar analysis requires its registered reference and --reference-results.")
    ref_protocol, ref_manifest, reference = load_study(reference_results)
    check_config(protocol["config"], ref_protocol, protocol["synthetic_smoke"])
    if manifest != ref_manifest or reference_identity(ref_protocol, reference) != contract["reference"]:
        raise ValueError("Reference no longer matches the frozen control contract.")
    spatial = [r for r in reference if r["job"]["representation"] == "spatial_logpolar"]
    for new, old in zip(runs, spatial):
        if new["job"]["seed"] != old["job"]["seed"]:
            raise ValueError("Paired seeds differ.")
        for key in ("initial_state_sha256", "parameters"):
            if new["metadata"][key] != old["metadata"][key]:
                raise ValueError(f"Control/reference {key} differs.")
        if any(new["metadata"]["runtime"][k] != old["metadata"]["runtime"][k] for k in VERSION_KEYS):
            raise ValueError("Control/reference software/device settings differ.")
    return runs + spatial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--root", type=Path, default=m.REPO)
    parser.add_argument("--study", type=m.safe_name, required=True)
    parser.add_argument("--reference-study", default="outex_lp_150_v1", type=m.safe_name)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=m.REPO/"configs/matched_outex_linearpolar_150.json")
    args = parser.parse_args()
    prepare(args.root, args.study, args.data_root, args.config, args.reference_study)


if __name__ == "__main__":
    main()
