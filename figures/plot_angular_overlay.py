"""Overlay angular-sweep curves from multiple Outex result files.

Usage:
    python figures/plot_angular_overlay.py \
        plots/outex_logpolar_nodsp_circ_50ep/results_outex.json \
        plots/outex_logpolar_nodsp_50ep/results_outex.json \
        --out angular_overlay.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#4878a8", "#c0563c", "#5a8a5a", "#8a6d9e", "#b08a3c"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="+", help="results_outex.json files containing angular_sweep")
    ap.add_argument("--labels", nargs="*", default=None, help="Curve labels (default: config names)")
    ap.add_argument("--out", default="angular_overlay.png")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, path in enumerate(args.jsons):
        data = json.load(open(path))
        rec = next((r for r in (data if isinstance(data, list) else [data])
                    if "angular_sweep" in r), None)
        if rec is None:
            print(f"SKIP {path}: no angular_sweep entry (rerun with --angle_sweep)")
            continue
        sw = rec["angular_sweep"]
        label = args.labels[i] if args.labels and i < len(args.labels) else rec["config"]
        degs = sw["angles_deg"]
        mean = [v * 100 for v in sw["mean"]]
        std = [v * 100 for v in sw["std"]]
        ax.plot(degs, mean, linewidth=1.8, color=COLORS[i % len(COLORS)], label=label)
        ax.fill_between(degs, [m - s for m, s in zip(mean, std)],
                        [m + s for m, s in zip(mean, std)],
                        color=COLORS[i % len(COLORS)], alpha=0.15)

    ax.set_xlabel("Rotation angle (degrees) — exact theta-roll")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Outex TC10 — dense angular sweep")
    ax.set_ylim(0, 100); ax.set_xlim(0, 90)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
