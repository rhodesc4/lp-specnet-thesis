"""Train and evaluate LP-SpecNet on the Outex TC10 rotation protocol.

Training uses the official 0-degree split and reports accuracy at unseen angles.
Augmentation is disabled by default.

Usage:
    python experiments/train_outex.py --data_root /path/to/Outex_TC_00010 --ablation

    python experiments/train_outex.py --data_root /path/to/Outex_TC_00010 \
        --fft_mode logpolar --use_dsp

    python experiments/train_outex.py --data_root /path/to/Outex_TC_00010 \
        --ablation --augment
"""

import argparse
import datetime
import json
import os
import random
import sys
from pathlib import Path

import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lpspecnet.models.lpspecnet import TextureClassifier
from lpspecnet.training import (
    evaluate,
    plot_ablation_summary,
    plot_confusion_matrix,
    seed_all,
    train_one_epoch,
)
from lpspecnet.features.logpolar import logpolar_fft
from lpspecnet.data.uiuc import UIUCDataset, load_gray_square, precompute_dsp_cache
from lpspecnet.features.spectral_stats import group_index
from lpspecnet.data.outex import load_outex

COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974",
          "#64B5CD", "#DD8452", "#937860", "#DA8BC3", "#8C8C8C"]

_RUN_INFO = {}


def _init_run_info(args):
    """Capture the CLI arguments and job environment."""
    _RUN_INFO.update({
        "argv": sys.argv,
        "args": vars(args),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "host": os.environ.get("HOSTNAME"),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    })


def _stamp_run_info(plot_dir):
    """Write run metadata to an output directory."""
    if not _RUN_INFO:
        return
    with open(Path(plot_dir) / "run_info.json", "w") as f:
        json.dump(_RUN_INFO, f, indent=2, default=str)


@torch.no_grad()
def rotation_consistency(model, loader, device, rolls=(25, 50, 100)):
    """Measure prediction agreement under theta rolls of the test spectra."""
    model.eval()
    agree, total = 0, 0
    for batch in loader:
        spectrum = batch.get("spectrum")
        if spectrum is None:
            continue
        spectrum = spectrum.to(device)
        dsp = batch.get("dsp")
        if dsp is not None:
            dsp = dsp.to(device)
        base = model(spectrum, dsp).argmax(1)
        for k in rolls:
            rolled = torch.roll(spectrum, shifts=k, dims=-2)
            agree += (model(rolled, dsp).argmax(1) == base).sum().item() * 1.0
            total += spectrum.size(0)
    return agree / max(total, 1)


@torch.no_grad()
def angular_sweep(model, loader, device, n_bins, max_deg=90):
    """Measure accuracy across exact theta rolls up to ``max_deg``."""
    model.eval()
    k_max = int(round(n_bins * max_deg / 360.0))
    curve = []
    for k in range(0, k_max + 1):
        correct, total = 0, 0
        for batch in loader:
            spectrum = batch.get("spectrum")
            if spectrum is None:
                continue
            spectrum = torch.roll(spectrum.to(device), shifts=k, dims=-2)
            dsp = batch.get("dsp")
            if dsp is not None:
                dsp = dsp.to(device)
            label = batch["label"].to(device)
            correct += (model(spectrum, dsp).argmax(1) == label).sum().item()
            total += label.size(0)
        curve.append(correct / max(total, 1))
    return curve


@torch.no_grad()
def image_angular_sweep(model, items0, device, fft_size, img_size, window,
                        max_deg=180, step=1, batch_size=64):
    """Rotate 0-degree images and recompute their log-polar spectra."""
    model.eval()
    imgs = [load_gray_square(p, img_size) for p, _ in items0]
    labels = np.array([l for _, l in items0])
    n = len(imgs)
    center = (img_size / 2.0, img_size / 2.0)
    curve = []
    for ang in range(0, max_deg + 1, step):
        if ang == 0:
            rotated = imgs
        else:
            M = cv2.getRotationMatrix2D(center, float(ang), 1.0)
            rotated = [cv2.warpAffine(im, M, (img_size, img_size),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REFLECT_101)
                       for im in imgs]
        spec = np.stack([logpolar_fft(im, angular_bins=fft_size,
                                      radial_bins=fft_size,
                                      window=window)
                         for im in rotated]).astype(np.float32)[:, None]
        x = torch.from_numpy(spec)  # (N, 1, H, W)
        correct = 0
        for i in range(0, n, batch_size):
            pred = model(x[i:i + batch_size].to(device), None).argmax(1).cpu().numpy()
            correct += int((pred == labels[i:i + batch_size]).sum())
        curve.append(correct / max(n, 1))
    return curve


def plot_angular_sweep(sweep, config_name, plot_dir, angle_accuracy=None,
                       image_sweep=None):
    """Plot theta-roll and image-rotation sweep summaries."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x_max = 90.0
    if sweep:
        degs = sweep["angles_deg"]
        mean = [v * 100 for v in sweep["mean"]]
        std = [v * 100 for v in sweep["std"]]
        ax.plot(degs, mean, linewidth=1.8, color=COLORS[0],
                label=f"{config_name} (exact rolls, dense)")
        ax.fill_between(degs, [m - s for m, s in zip(mean, std)],
                        [m + s for m, s in zip(mean, std)], color=COLORS[0], alpha=0.2)
        x_max = max(x_max, max(degs))
    if image_sweep:
        degs_i = image_sweep["angles_deg"]
        mean_i = [v * 100 for v in image_sweep["mean"]]
        std_i = [v * 100 for v in image_sweep["std"]]
        ax.plot(degs_i, mean_i, linewidth=1.4, color=COLORS[2],
                label="synthetic image rotation (per-degree)")
        ax.fill_between(degs_i, [m - s for m, s in zip(mean_i, std_i)],
                        [m + s for m, s in zip(mean_i, std_i)],
                        color=COLORS[2], alpha=0.15)
        x_max = max(x_max, max(degs_i))
    if angle_accuracy:
        phys_a = sorted(int(a) for a in angle_accuracy.keys())
        phys_v = [angle_accuracy[str(a)] * 100 for a in phys_a]
        ax.plot(phys_a, phys_v, "o", color=COLORS[1], markersize=7,
                label="physical acquisitions (subset acc)")
    ax.set_xlabel("Rotation angle (degrees)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Outex TC10 — dense angular sweep: {config_name}")
    # Pad the range without exaggerating high-accuracy variation.
    _ys = []
    for _ln in ax.lines:
        _ys.extend(_ln.get_ydata())
    _lo, _hi = min(_ys), max(_ys)
    _pad = max(2.0, 0.1 * (_hi - _lo))
    ax.set_ylim(max(50.0, _lo - _pad), min(100.0, _hi + _pad))
    ax.set_xlim(0, x_max)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = plot_dir / f"angular_sweep_{config_name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved angular sweep: {path}")


def plot_angle_curves(all_results, angles, plot_dir):
    """Plot test accuracy by rotation angle for each configuration."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, r in enumerate(all_results):
        ys = [r["angle_accuracy"][str(a)] * 100 for a in angles]
        ax.plot(angles, ys, marker="o", linewidth=1.8,
                color=COLORS[i % len(COLORS)], label=r["config"])
    ax.set_xlabel("Test rotation angle (degrees) — unseen during training")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Outex TC10 — Accuracy vs. Rotation Angle (trained on 0 deg only)")
    _ys = [y for r in all_results for y in
           (r["angle_accuracy"][str(a)] * 100 for a in angles)]
    _lo, _hi = min(_ys), max(_ys)
    _pad = max(2.0, 0.15 * (_hi - _lo))
    ax.set_ylim(max(50.0, _lo - _pad), min(100.0, _hi + _pad))
    ax.set_xticks(angles)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = plot_dir / "accuracy_vs_angle.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved angle curves: {path}")


def run_config(class_names, train_items, test_items, test_angles, fft_mode, use_cnn,
               use_dsp, dsp_cache, n_runs, epochs, batch_size, lr, fft_size, img_size,
               device, num_workers, augment, plot_dir, circular=False, circular_r=False,
               fusion="concat", blurpool=False, blurpool_stem=False, theta_roll_aug=False,
               window=False, tta=0, seed=0, consistency=False, angle_sweep=False,
               angle_sweep_deg=90, angle_sweep_image=False,
               image_sweep_deg=180, image_sweep_step=1, kernel_size=3,
               dsp_groups=None, save_ckpt=False):
    eff_circular = (fft_mode == "logpolar") and circular
    eff_circular_r = (fft_mode == "logpolar") and circular_r
    eff_fusion = fusion if (use_cnn and use_dsp) else "concat"

    if not use_cnn:
        config_name = "dsponly"
    elif use_dsp:
        config_name = f"{fft_mode}_dsp"
    else:
        config_name = f"{fft_mode}_nodsp"
    if eff_circular:
        config_name += "_circ"
    if eff_circular_r:
        config_name += "_circr"
    if eff_fusion == "gated":
        config_name += "_gated"
    if blurpool:
        config_name += "_bp"
    if blurpool_stem:
        config_name += "_bpstem"
    if theta_roll_aug and fft_mode == "logpolar":
        config_name += "_roll"
    if window:
        config_name += "_win"
    if tta > 0 and fft_mode == "logpolar":
        config_name += f"_tta{tta}"
    if kernel_size != 3:
        config_name += f"_k{kernel_size}"
    if dsp_groups:
        config_name += "_feats-" + "+".join(dsp_groups)

    print(f"\n{'=' * 60}\nConfig: {config_name}\n{'=' * 60}")

    dsp_dim = len(next(iter(dsp_cache.values()))) if dsp_cache else 46
    if dsp_groups:
        dsp_dim = int(len(group_index(dsp_groups)))
    unique_angles = sorted(set(test_angles))
    angles_arr = np.array(test_angles)

    overall_accs = []
    per_angle_runs = []
    consistency_scores = []
    sweep_runs = []
    img_sweep_runs = []
    img_sweep_splits = []
    best_preds, best_labels, best_overall = None, None, 0.0

    for run in range(n_runs):
        seed_all(seed + run)

        train_ds = UIUCDataset(train_items, fft_mode, use_dsp, dsp_cache,
                               img_size=img_size, fft_size=fft_size,
                               augment=augment, compute_spectrum=use_cnn,
                               theta_roll_aug=theta_roll_aug, window=window,
                               dsp_groups=dsp_groups)
        test_ds = UIUCDataset(test_items, fft_mode, use_dsp, dsp_cache,
                              img_size=img_size, fft_size=fft_size,
                              augment=False, compute_spectrum=use_cnn,
                              window=window, dsp_groups=dsp_groups)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
                                  num_workers=num_workers, pin_memory=(device == "cuda"))
        # Preserve test order for per-angle metrics.
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                 num_workers=num_workers, pin_memory=(device == "cuda"))

        model = TextureClassifier(
            num_classes=len(class_names), in_channels=1,
            use_cnn=use_cnn, use_dsp=use_dsp, dsp_dim=dsp_dim,
            circular=eff_circular, circular_r=eff_circular_r,
            blurpool=blurpool, blurpool_stem=blurpool_stem,
            fusion=eff_fusion, kernel_size=kernel_size,
        ).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        for epoch in range(1, epochs + 1):
            train_one_epoch(model, train_loader, criterion, optimizer, device)
            scheduler.step()

        _, acc, preds, labels = evaluate(model, test_loader, criterion, device, tta=tta)
        overall_accs.append(acc)

        if consistency and use_cnn and fft_mode == "logpolar":
            rc = rotation_consistency(model, test_loader, device)
            consistency_scores.append(rc)

        if angle_sweep and use_cnn and fft_mode == "logpolar":
            sweep_runs.append(angular_sweep(model, test_loader, device, fft_size,
                                            max_deg=angle_sweep_deg))

        if angle_sweep_image and use_cnn and fft_mode == "logpolar" and not use_dsp:
            items0 = [it for it, a in zip(test_items, test_angles) if a == 0]
            split0 = "test"
            if not items0:
                # The test split has no 0-degree images; use the training images.
                items0 = list(train_items)
                split0 = "train"
                print("  [angle_sweep_image] official split has no 0-deg test "
                      "images; using 0-deg TRAIN images (in-sample at 0 deg -- "
                      "levels optimistic, shape is the signal)", flush=True)
            img_sweep_splits.append(split0)
            img_sweep_runs.append(image_angular_sweep(
                model, items0, device, fft_size, img_size, window,
                max_deg=image_sweep_deg, step=image_sweep_step))

        per_angle = {}
        for a in unique_angles:
            m = angles_arr == a
            per_angle[str(a)] = float((preds[m] == labels[m]).mean())
        per_angle_runs.append(per_angle)

        if acc > best_overall:
            best_overall, best_preds, best_labels = acc, preds, labels

        print(f"  run {run}: overall acc={acc:.4f}")

        # Outex has no validation partition, so save final-epoch weights.
        if save_ckpt:
            torch.save({
                "state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                "config": config_name,
                "run": run,
                "test_acc": float(acc),
                "selected": "final",
                "fft_mode": fft_mode, "use_cnn": use_cnn, "use_dsp": use_dsp,
                "theta_roll_aug": theta_roll_aug,
                "dsp_groups": dsp_groups,
            }, plot_dir / f"ckpt_{config_name}_run{run}.pt")
            print(f"  saved checkpoint -> {plot_dir}/ckpt_{config_name}_run{run}.pt")

    mean_acc = float(np.mean(overall_accs))
    std_acc = float(np.std(overall_accs))
    angle_accuracy = {
        str(a): float(np.mean([r[str(a)] for r in per_angle_runs])) for a in unique_angles
    }

    print(f"{config_name} => {mean_acc:.4f} +/- {std_acc:.4f}   per-angle: "
          + "  ".join(f"{a}deg={angle_accuracy[str(a)]*100:.0f}%" for a in unique_angles))
    if consistency_scores:
        print(f"  rotation consistency: {np.mean(consistency_scores):.4f} "
              f"+/- {np.std(consistency_scores):.4f}")

    if best_preds is not None:
        plot_confusion_matrix(best_preds, best_labels, class_names, config_name, "outex", plot_dir)

    result = {
        "config": config_name,
        "fft_mode": fft_mode,
        "use_cnn": use_cnn,
        "use_dsp": use_dsp,
        "circular": eff_circular,
        "circular_r": eff_circular_r,
        "fusion": eff_fusion,
        "dsp_groups": dsp_groups,
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "per_run": [float(a) for a in overall_accs],
        "angle_accuracy": angle_accuracy,
    }
    if consistency_scores:
        result["rotation_consistency"] = float(np.mean(consistency_scores))
        result["rotation_consistency_std"] = float(np.std(consistency_scores))
    if sweep_runs:
        n_pts = int(round(fft_size * angle_sweep_deg / 360.0)) + 1
        result["angular_sweep"] = {
            # Convert theta-bin offsets to degrees.
            "angles_deg": [round(k * 360.0 / fft_size, 2) for k in range(n_pts)],
            "mean": [float(np.mean([r[k] for r in sweep_runs])) for k in range(n_pts)],
            "std": [float(np.std([r[k] for r in sweep_runs])) for k in range(n_pts)],
            "per_run": [[float(v) for v in r] for r in sweep_runs],
        }
    if img_sweep_runs:
        img_angles = list(range(0, image_sweep_deg + 1, image_sweep_step))
        result["angular_sweep_image"] = {
            "split": img_sweep_splits[0],  # "train" when the split has no 0-deg test images
            "angles_deg": [float(a) for a in img_angles],
            "mean": [float(np.mean([r[k] for r in img_sweep_runs]))
                     for k in range(len(img_angles))],
            "std": [float(np.std([r[k] for r in img_sweep_runs]))
                    for k in range(len(img_angles))],
            "per_run": [[float(v) for v in r] for r in img_sweep_runs],
        }
    if sweep_runs or img_sweep_runs:
        plot_angular_sweep(result.get("angular_sweep"), config_name, plot_dir,
                           angle_accuracy=angle_accuracy,
                           image_sweep=result.get("angular_sweep_image"))
    return result


def main():
    parser = argparse.ArgumentParser(description="Outex TC10 rotation-invariance study")
    parser.add_argument("--data_root", type=str, required=True, help="Outex TC10 root (contains images/)")
    parser.add_argument("--images_dir", type=str, default=None)
    parser.add_argument("--train_list", type=str, default=None)
    parser.add_argument("--test_list", type=str, default=None)
    parser.add_argument("--classes_file", type=str, default=None)
    parser.add_argument("--defs_file", type=str, default=None)
    parser.add_argument("--fft_mode", type=str, default="cartesian", choices=["cartesian", "logpolar"])
    parser.add_argument("--use_dsp", action="store_true")
    parser.add_argument("--dsp_only", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--n_runs", type=int, default=3, help="Repeat with different seeds for error bars")
    parser.add_argument("--n_seeds", type=int, default=None,
                        help="Alias for --n_runs (uniform flag name across harnesses): "
                             "this many seeds per config, aggregated")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--fft_size", type=int, default=200)
    parser.add_argument("--img_size", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--augment", action="store_true",
                        help="Enable augmentation (OFF by default; ON contaminates the rotation test)")
    parser.add_argument("--circular", action="store_true",
                        help="Circular padding along theta (applied to log-polar only)")
    parser.add_argument("--circular_r", action="store_true",
                        help="Circular padding along log-r instead (exploratory: treats "
                             "frequency axis as periodic; log-polar only)")
    parser.add_argument("--fusion", type=str, default="concat", choices=["concat", "gated"],
                        help="Branch fusion for single runs: concat or gated (GMU)")
    parser.add_argument("--with_gated", action="store_true",
                        help="Ablation only: also run gated-fusion variants of the dsp configs")
    parser.add_argument("--with_circular", action="store_true",
                        help="Ablation only: also run circular-padding variants of the logpolar configs")
    parser.add_argument("--blurpool", action="store_true",
                        help="Anti-aliased downsampling (BlurPool Tri-3, circular-theta/reflect-r)")
    parser.add_argument("--blurpool_stem", action="store_true",
                        help="Also anti-alias the 5x5 stem (A/B this)")
    parser.add_argument("--theta_roll_aug", action="store_true",
                        help="Exact rotation augmentation via circular theta-rolls (logpolar only)")
    parser.add_argument("--dsp_groups", type=str, default=None,
                        help="Comma-separated subset of radial,angular,global: select "
                             "feature groups from the 46-d spectral-stats vector "
                             "(Table I group ablation). Default None = all 46.")
    parser.add_argument("--save_ckpt", action="store_true",
                        help="Save the final-epoch model weights of every run as "
                             "ckpt_<config>_run<X>.pt in the plot dir.")
    parser.add_argument("--window", action="store_true",
                        help="Hann window + mean removal before the FFT")
    parser.add_argument("--tta", type=int, default=0,
                        help="Theta-roll TTA: average softmax over N evenly spaced angular rolls")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    parser.add_argument("--consistency", action="store_true",
                        help="Also report rotation consistency (argmax agreement under theta-rolls)")
    parser.add_argument("--angle_sweep", action="store_true",
                        help="Dense rotation sweep: accuracy for exact theta-rolls 0..90 deg "
                             "at bin resolution (51 points), per run + mean/std. Saves "
                             "angular_sweep_<config>.png + angular_sweep in results_outex.json. "
                             "Log-polar + CNN only.")
    parser.add_argument("--kernel_size", type=int, default=3,
                        help="Conv kernel size for the CNN blocks (odd; stem stays 5x5, "
                             "BlurPool Tri-3 unchanged). !=3 appends _k<n> to the config.")
    parser.add_argument("--angle_sweep_deg", type=int, default=90,
                        help="Max angle for the exact-roll sweep in degrees (90 -> 51 pts, "
                             "180 -> 101 pts at 200 bins). 180 covers every physically "
                             "distinct rotation (FFT magnitude is centrosymmetric).")
    parser.add_argument("--angle_sweep_image", action="store_true",
                        help="Image-space rotation sweep: synthetically rotate the 0-deg test "
                             "images and recompute spectra at every degree (real interpolation "
                             "degradation; complements the exact-roll sweep). "
                             "Log-polar CNN without DSP only.")
    parser.add_argument("--angle_sweep_image_deg", type=int, default=180,
                        help="Max angle for the image-space sweep (default 180).")
    parser.add_argument("--angle_sweep_image_step", type=int, default=1,
                        help="Degree step for the image-space sweep (default 1 = every degree).")
    args = parser.parse_args()
    if args.n_seeds is not None:
        args.n_runs = args.n_seeds  # uniform flag name; n_runs does the seeding

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    class_names, train_items, test_items, test_angles = load_outex(
        args.data_root, args.images_dir, args.train_list, args.test_list,
        args.classes_file, args.defs_file,
    )
    unique_angles = sorted(set(test_angles))
    print(f"Loaded Outex: {len(class_names)} classes, "
          f"{len(train_items)} train (0 deg), {len(test_items)} test "
          f"across angles {unique_angles}")
    if args.augment:
        print("  WARNING: --augment is ON. This adds rotation augmentation, which "
              "partly defeats the purpose of the held-out-rotation test.")

    need_dsp = args.ablation or args.use_dsp or args.dsp_only
    dsp_cache = precompute_dsp_cache(train_items + test_items, args.img_size) if need_dsp else None
    if dsp_cache:
        print(f"  Precomputed DSP for {len(dsp_cache)} images "
              f"({len(next(iter(dsp_cache.values())))}-dim)")

    tag = "ablation" if args.ablation else ("dsponly" if args.dsp_only else args.fft_mode)
    if args.ablation:
        with_circ = args.with_circular or args.circular
        tag += ("_circ" if with_circ else "") + ("_gated" if args.with_gated else "")
    else:
        # Include flags in output paths to avoid collisions between parallel runs.
        tag += ("_nodsp" if not args.use_dsp else "")
        tag += ("_circ" if args.circular else "")
        tag += ("_circr" if args.circular_r else "")
        tag += ("_gated" if args.fusion == "gated" else "")
        tag += ("_bp" if args.blurpool else "") + ("_bpstem" if args.blurpool_stem else "")
        tag += ("_roll" if args.theta_roll_aug else "") + ("_win" if args.window else "")
        tag += (f"_tta{args.tta}" if args.tta > 0 else "")
        tag += (f"_k{args.kernel_size}" if args.kernel_size != 3 else "")
        tag += (f"_feats-{args.dsp_groups.replace(',', '+')}"
                if args.dsp_groups else "")
    plot_dir = Path("plots") / f"outex_{tag}_{args.epochs}ep"
    plot_dir.mkdir(parents=True, exist_ok=True)
    _init_run_info(args)
    _stamp_run_info(plot_dir)

    common = dict(
        class_names=class_names, train_items=train_items, test_items=test_items,
        test_angles=test_angles, dsp_cache=dsp_cache, n_runs=args.n_runs,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        fft_size=args.fft_size, img_size=args.img_size, device=device,
        num_workers=args.num_workers, augment=args.augment,
        plot_dir=plot_dir,
        blurpool=args.blurpool, blurpool_stem=args.blurpool_stem,
        theta_roll_aug=args.theta_roll_aug, window=args.window,
        tta=args.tta, seed=args.seed, consistency=args.consistency,
        kernel_size=args.kernel_size,
        angle_sweep=args.angle_sweep, angle_sweep_deg=args.angle_sweep_deg,
        angle_sweep_image=args.angle_sweep_image,
        image_sweep_deg=args.angle_sweep_image_deg,
        image_sweep_step=args.angle_sweep_image_step,
        dsp_groups=(args.dsp_groups.split(",") if args.dsp_groups else None),
        save_ckpt=args.save_ckpt,
    )
    if args.angle_sweep_image and args.use_dsp:
        print("  NOTE: --angle_sweep_image runs only on the nodsp CNN config "
              "(DSP features are not recomputed on rotated images).")

    if args.ablation:
        # (fft_mode, use_cnn, use_dsp, circular, fusion)
        configs = [
            ("cartesian", True, False, False, "concat"),
            ("cartesian", True, True, False, "concat"),
            ("logpolar", True, False, False, "concat"),
            ("logpolar", True, True, False, "concat"),
            ("none", False, True, False, "concat"),
        ]
        if with_circ:
            configs += [
                ("logpolar", True, False, True, "concat"),
                ("logpolar", True, True, True, "concat"),
            ]
        if args.with_gated:
            configs += [
                ("cartesian", True, True, False, "gated"),
                ("logpolar", True, True, False, "gated"),
            ]
        if with_circ and args.with_gated:
            configs += [("logpolar", True, True, True, "gated")]

        all_results = [run_config(fft_mode=fm, use_cnn=uc, use_dsp=ud,
                                  circular=circ, fusion=fus, **common)
                       for fm, uc, ud, circ, fus in configs]

        print("\n" + "=" * 60 + "\nOUTEX TC10 ABLATION SUMMARY\n" + "=" * 60)
        print(f"{'Config':<20}{'Mean':>10}{'Std':>10}")
        for r in all_results:
            print(f"{r['config']:<20}{r['mean_accuracy']*100:>9.1f}%{r['std_accuracy']*100:>9.1f}%")

        with open(plot_dir / "results_outex.json", "w") as f:
            json.dump(all_results, f, indent=2)
        plot_ablation_summary(all_results, plot_dir)
        plot_angle_curves(all_results, unique_angles, plot_dir)
        print(f"\nSaved results + plots to {plot_dir}")
    else:
        use_cnn = not args.dsp_only
        use_dsp = True if args.dsp_only else args.use_dsp
        fft_mode = "none" if args.dsp_only else args.fft_mode
        r = run_config(fft_mode=fft_mode, use_cnn=use_cnn, use_dsp=use_dsp,
                       circular=args.circular, circular_r=args.circular_r,
                       fusion=args.fusion, **common)
        with open(plot_dir / "results_outex.json", "w") as f:
            json.dump([r], f, indent=2)
        if r["angle_accuracy"]:
            plot_angle_curves([r], unique_angles, plot_dir)
        print(f"\nSaved results to {plot_dir}")


if __name__ == "__main__":
    main()
