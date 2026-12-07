"""Aggregate result files and create comparison figures.

Walks a plots/ tree, reads every results*.json (handles both single-config dicts
and ablation lists), and writes to plots/_summary/:
  - results_master.csv / results_master.md  — one row per (dataset, config)
  - acc_<dataset>.png            — accuracy by config (sorted bar chart, error bars)
  - crossdataset_ablations.png   — one line per dataset across the ablation axis
  - outex_consistency.png        — rotation consistency vs accuracy scatter
  - outex_per_angle.png          — per-angle accuracy curves for the best configs

Usage:
    python tools/summarize_results.py --plots_dir plots
    python tools/summarize_results.py --plots_dir plots --err seed
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Display order for known configuration suffixes.
CONFIG_ORDER = [
    "logpolar_dsp_circ",
    "logpolar_dsp_circ_bp",
    "logpolar_dsp_circ_roll",
    "logpolar_dsp_circ_bp_roll",
    "logpolar_dsp_circ_bp_roll_tta8",
    "logpolar_dsp_circ_bp_roll_win",
    "logpolar_dsp_circ_bp_roll_bpstem",
]
DATASET_HINTS = ["outex", "kth", "uiuc", "dtd"]
DATASET_ORDER = ["kth", "uiuc", "dtd", "outex"]
DATASET_COLORS = {"kth": "#4C72B0", "uiuc": "#55A868", "dtd": "#C44E52", "outex": "#8172B3"}


def _dataset_of(json_path: Path, record: dict) -> str:
    text = str(json_path).lower()
    for h in DATASET_HINTS:
        if h in text:
            return h
    # Infer datasets when paths have no dataset token.
    if "angle_accuracy" in record:
        return "outex"
    if "folds" in record:
        return "kth"
    # Bare results.json files use the KTH layout.
    if json_path.name == "results.json":
        return "kth"
    return "kth"


def collect(plots_dir: Path):
    records = []
    for jp in sorted(plots_dir.rglob("results*.json")):
        if "_summary" in str(jp):
            continue
        try:
            payload = json.loads(jp.read_text())
        except Exception as e:
            print(f"  skip unreadable {jp}: {e}")
            continue
        items = payload if isinstance(payload, list) else [payload]
        for rec in items:
            if not isinstance(rec, dict) or "mean_accuracy" not in rec:
                continue
            records.append(
                {
                    "dataset": _dataset_of(jp, rec),
                    "config": rec.get("config", jp.parent.name),
                    "mean_accuracy": rec["mean_accuracy"],
                    "std_accuracy": rec.get("std_accuracy", 0.0),
                    "n_seeds": rec.get("n_seeds"),
                    "seed_mean_std": rec.get("seed_mean_std"),
                    "n_runs": len(rec.get("split_accuracies", [])) or None,
                    "rotation_consistency": rec.get("rotation_consistency"),
                    "angle_accuracy": rec.get("angle_accuracy"),
                    "source": str(jp),
                }
            )
    # Keep the final record for duplicate dataset/configuration pairs.
    dedup = {}
    for r in records:
        dedup[(r["dataset"], r["config"])] = r
    return list(dedup.values())


def _sort_configs(recs):
    def key(r):
        try:
            return (CONFIG_ORDER.index(r["config"]), r["config"])
        except ValueError:
            return (len(CONFIG_ORDER), r["config"])

    return sorted(recs, key=key)


def _err_of(r, mode):
    """Return the requested error-bar value when available."""
    if mode == "seed" and r.get("seed_mean_std") is not None:
        return r["seed_mean_std"]
    return r["std_accuracy"]


def plot_accuracy_bars(recs, dataset, out_dir, err_mode):
    recs = _sort_configs([r for r in recs if r["dataset"] == dataset])
    if not recs:
        return
    names = [r["config"].replace("logpolar_dsp_", "") for r in recs]
    accs = [r["mean_accuracy"] * 100 for r in recs]
    errs = [_err_of(r, err_mode) * 100 for r in recs]

    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(recs)), 5))
    colors = ["#4C72B0" if r["config"] == "logpolar_dsp_circ" else "#55A868" for r in recs]
    ax.bar(range(len(recs)), accs, yerr=errs, capsize=4, color=colors)
    ax.set_xticks(range(len(recs)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Test accuracy (%)")

    # Describe the number of seeds represented.
    ns = {r["n_seeds"] for r in recs if r["n_seeds"]}
    nr = {r["n_runs"] for r in recs if r["n_runs"]}
    note = ""
    if ns and nr:
        note = f" — mean over {sorted(nr)[0]} runs ({sorted(ns)[0]} seeds)"
    err_note = "seed std" if err_mode == "seed" else "run std"
    ax.set_title(f"{dataset.upper()} — config comparison{note}\n"
                 f"(blue = baseline, error bars = {err_note})", fontsize=11)
    for i, a in enumerate(accs):
        ax.text(i, a + (errs[i] or 0) + 0.4, f"{a:.1f}", ha="center", fontsize=9)
    ax.set_ylim(0, min(105, max(accs) + max(errs + [5]) + 6))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"acc_{dataset}.png", dpi=200)
    plt.close(fig)


def plot_crossdataset_ablations(recs, out_dir):
    """Plot one ablation line per dataset."""
    datasets = [d for d in DATASET_ORDER
                if len({r["config"] for r in recs if r["dataset"] == d}) >= 2]
    if len(datasets) < 2:
        return
    configs = [c for c in CONFIG_ORDER
               if sum(1 for d in datasets
                      if any(r["dataset"] == d and r["config"] == c for r in recs)) >= 1]
    xlabels = [c.replace("logpolar_dsp_", "") for c in configs]

    fig, ax = plt.subplots(figsize=(max(9, 1.1 * len(configs)), 5.5))
    for d in datasets:
        by = {r["config"]: r for r in recs if r["dataset"] == d}
        ys, es = [], []
        for c in configs:
            r = by.get(c)
            ys.append(r["mean_accuracy"] * 100 if r else np.nan)
            es.append((r["std_accuracy"] * 100) if r else 0)
        ax.errorbar(range(len(configs)), ys, yerr=es, marker="o", linewidth=2,
                    capsize=3, color=DATASET_COLORS[d], label=d.upper())
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(xlabels, rotation=30, ha="right")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Ablation across datasets (mean ± run std; multi-seed averaged)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "crossdataset_ablations.png", dpi=200)
    plt.close(fig)


def plot_outex_consistency(recs, out_dir):
    recs = [r for r in recs if r["dataset"] == "outex" and r["rotation_consistency"] is not None]
    if len(recs) < 2:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    for r in recs:
        ax.scatter(r["rotation_consistency"] * 100, r["mean_accuracy"] * 100, s=70)
        ax.annotate(
            r["config"].replace("logpolar_dsp_", ""),
            (r["rotation_consistency"] * 100, r["mean_accuracy"] * 100),
            textcoords="offset points",
            xytext=(8, 5),
            fontsize=8,
        )
    ax.set_xlabel("Rotation consistency (%)  — argmax agreement under θ-rolls")
    ax.set_ylabel("Outex TC10 test accuracy (%)")
    ax.set_title("Equivariance vs accuracy (upper-right = better)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "outex_consistency.png", dpi=200)
    plt.close(fig)


def plot_outex_per_angle(recs, out_dir, max_lines=8):
    recs = _sort_configs(
        [r for r in recs if r["dataset"] == "outex" and r.get("angle_accuracy")]
    )
    if not recs:
        return
    # Keep the baseline and highest-accuracy configurations.
    best = sorted(recs, key=lambda r: -r["mean_accuracy"])[: max_lines - 1]
    keep = {r["config"] for r in best} | {"logpolar_dsp_circ"}
    recs = [r for r in recs if r["config"] in keep]

    fig, ax = plt.subplots(figsize=(8, 5))
    for r in recs:
        angles = sorted(int(a) for a in r["angle_accuracy"])
        accs = [r["angle_accuracy"][str(a)] * 100 for a in angles]
        style = "--o" if r["config"] == "logpolar_dsp_circ" else "-o"
        ax.plot(angles, accs, style, label=r["config"].replace("logpolar_dsp_", ""),
                linewidth=2 if r["config"] == "logpolar_dsp_circ" else 1.2)
    ax.set_xlabel("Test rotation angle (deg)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Outex TC10 — accuracy by unseen rotation angle")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "outex_per_angle.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots_dir", type=str, default="plots")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="default: <plots_dir>/_summary")
    ap.add_argument("--err", choices=["split", "seed"], default="split",
                    help="error bars: run/split std (default) or pure seed std (sweep-4)")
    args = ap.parse_args()

    plots_dir = Path(args.plots_dir)
    out_dir = Path(args.out_dir) if args.out_dir else plots_dir / "_summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = collect(plots_dir)
    if not records:
        print(f"No results*.json found under {plots_dir}")
        return

    records = sorted(records, key=lambda r: (r["dataset"], _sort_configs([r])[0]["config"]))

    # CSV and Markdown summaries
    with open(out_dir / "results_master.csv", "w") as f:
        f.write("dataset,config,mean_accuracy,std_accuracy,n_seeds,seed_mean_std,"
                "rotation_consistency,source\n")
        for r in records:
            rc = r["rotation_consistency"]
            ss = f"{r['seed_mean_std']:.4f}" if r["seed_mean_std"] is not None else ""
            f.write(f"{r['dataset']},{r['config']},{r['mean_accuracy']:.4f},"
                    f"{r['std_accuracy']:.4f},{r['n_seeds'] or ''},{ss},"
                    f"{rc if rc is not None else ''},{r['source']}\n")

    with open(out_dir / "results_master.md", "w") as f:
        f.write("| dataset | config | acc (%) | run std | seeds | seed std | rot-consistency |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in records:
            rc = f"{r['rotation_consistency'] * 100:.1f}" if r["rotation_consistency"] is not None else "—"
            ss = f"{r['seed_mean_std'] * 100:.1f}" if r["seed_mean_std"] is not None else "—"
            f.write(f"| {r['dataset']} | {r['config']} | {r['mean_accuracy'] * 100:.1f} "
                    f"| {r['std_accuracy'] * 100:.1f} | {r['n_seeds'] or '—'} | {ss} | {rc} |\n")

    for ds in DATASET_HINTS:
        plot_accuracy_bars(records, ds, out_dir, args.err)
    plot_crossdataset_ablations(records, out_dir)
    plot_outex_consistency(records, out_dir)
    plot_outex_per_angle(records, out_dir)

    print(f"Collected {len(records)} config results -> {out_dir}/")
    print("  results_master.csv / results_master.md")
    for p in sorted(out_dir.glob("*.png")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
