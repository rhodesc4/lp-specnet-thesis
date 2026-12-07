"""KTH-TIPS2 training, evaluation, and ablation pipeline.

Usage:
    python experiments/train_kth.py --data_root /path/to/KTH-TIPS2-b \
        --fft_mode logpolar --use_dsp

    python experiments/train_kth.py --data_root /path/to/KTH-TIPS2-b --ablation
"""

import argparse
import datetime
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
from torch.utils.data import DataLoader

from lpspecnet.data.kth import SAMPLES, KTHTIPS2Dataset, get_fold_splits
from lpspecnet.models.lpspecnet import TextureClassifier


def seed_all(seed: int):
    """Seed every RNG that affects training (init, shuffle, augmentation)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def aggregate_seed_summaries(summaries):
    """Merge per-seed run_config summaries into one aggregated record.

    Reports spread across all runs and across per-seed means.
    """
    first = summaries[0]
    if "folds" in first:  # KTH: dict of per-fold accuracies
        all_accs = [float(a) for s in summaries for a in s["folds"].values()]
    else:  # UIUC/DTD: list of per-split accuracies
        all_accs = [float(a) for s in summaries for a in s["split_accuracies"]]
    per_seed_means = [float(s["mean_accuracy"]) for s in summaries]
    rec = {
        k: first[k]
        for k in ("config", "fft_mode", "use_cnn", "use_dsp", "circular", "fusion")
        if k in first
    }
    rec.update({
        "mean_accuracy": float(np.mean(all_accs)),
        "std_accuracy": float(np.std(all_accs)),
        "split_accuracies": all_accs,
        "n_seeds": len(summaries),
        "per_seed_means": per_seed_means,
        "seed_mean_std": float(np.std(per_seed_means)),
    })
    # Average per-scale accuracy across seeds.
    if "scale_split" in first:
        rec["scale_split"] = first["scale_split"]
    if "scale_accuracy" in first:
        all_keys = set()
        for s in summaries:
            all_keys |= {int(k) for k in s.get("scale_accuracy", {}).keys()}
        rec["scale_accuracy"] = {}
        for k in sorted(all_keys):
            vals = []
            for s in summaries:
                sa = s.get("scale_accuracy", {})
                v = sa.get(k, sa.get(str(k)))
                if v is not None:
                    vals.append(float(v))
            if vals:
                rec["scale_accuracy"][k] = float(np.mean(vals))
    return rec


# Training


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip: float = 0.0):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    skipped = 0

    for batch in loader:
        spectrum = batch.get("spectrum")
        if spectrum is not None:
            spectrum = spectrum.to(device)
        label = batch["label"].to(device)
        dsp = batch.get("dsp")
        if dsp is not None:
            dsp = dsp.to(device)

        optimizer.zero_grad()
        logits = model(spectrum, dsp)
        loss = criterion(logits, label)
        if not torch.isfinite(loss):
            # Skip invalid batches before gradients are computed.
            skipped += 1
            continue
        loss.backward()
        if grad_clip and grad_clip > 0:
            # Bound gradients when clipping is requested.
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * label.size(0)
        correct += (logits.argmax(1) == label).sum().item()
        total += label.size(0)

    if skipped:
        print(f"  [train_one_epoch] WARNING: skipped {skipped} non-finite-loss batches")
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, tta: int = 0):
    """Evaluate the model.

    Args:
        tta: Number of evenly spaced theta rolls used to average predictions.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for batch in loader:
        spectrum = batch.get("spectrum")
        if spectrum is not None:
            spectrum = spectrum.to(device)
        label = batch["label"].to(device)
        dsp = batch.get("dsp")
        if dsp is not None:
            dsp = dsp.to(device)

        logits = model(spectrum, dsp)
        loss = criterion(logits, label)

        if tta > 0 and spectrum is not None:
            H = spectrum.shape[-2]
            probs = torch.softmax(logits, dim=1)
            for k in range(1, tta):
                shift = round(k * H / tta)
                rolled = torch.roll(spectrum, shifts=shift, dims=-2)
                probs = probs + torch.softmax(model(rolled, dsp), dim=1)
            preds = probs.argmax(1)
        else:
            preds = logits.argmax(1)

        total_loss += loss.item() * label.size(0)
        correct += (preds == label).sum().item()
        total += label.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(label.cpu().numpy())

    return (
        total_loss / total,
        correct / total,
        np.array(all_preds),
        np.array(all_labels),
    )


# Plotting


def plot_training_curves(history: dict, config_name: str, fold: str, plot_dir: Path):
    """Plot train/test loss and accuracy curves for a single fold."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    epochs = history["epochs"]

    # loss
    ax1.plot(epochs, history["train_loss"], "b-", label="Train", linewidth=1.5)
    ax1.plot(epochs, history["test_loss"], "r-", label="Test", linewidth=1.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"Loss — {config_name} (fold {fold})")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # accuracy
    ax2.plot(epochs, history["train_acc"], "b-", label="Train", linewidth=1.5)
    ax2.plot(epochs, history["test_acc"], "r-", label="Test", linewidth=1.5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"Accuracy — {config_name} (fold {fold})")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)

    plt.tight_layout()
    path = plot_dir / f"curves_{config_name}_fold{fold}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_confusion_matrix(
    preds, labels, class_names, config_name: str, fold: str, plot_dir: Path
):
    """Plot confusion matrix for a single fold."""
    n = len(class_names)
    cm = np.zeros((n, n), dtype=int)
    for p, l in zip(preds, labels):
        cm[l, p] += 1

    # normalize by row (percentage correct per true class)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    short_names = [name[:10] for name in class_names]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion — {config_name} (fold {fold})")

    for i in range(n):
        for j in range(n):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(
                j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7, color=color
            )

    plt.tight_layout()
    path = plot_dir / f"confusion_{config_name}_fold{fold}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_ablation_summary(all_results: list, plot_dir: Path):
    """Bar chart comparing all configurations."""
    names = [r["config"] for r in all_results]
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(names)), 5))

    means = [r["mean_accuracy"] * 100 for r in all_results]
    stds = [r["std_accuracy"] * 100 for r in all_results]

    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974",
              "#64B5CD", "#DD8452", "#937860", "#DA8BC3", "#8C8C8C"]
    bars = ax.bar(
        range(len(names)),
        means,
        yerr=stds,
        capsize=5,
        color=[colors[i % len(colors)] for i in range(len(names))],
        edgecolor="black",
        linewidth=0.5,
    )

    for bar, m, s in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + s + 1,
            f"{m:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(
        [n.replace("_", "\n") for n in names],
        fontsize=10 if len(names) <= 6 else 8,
    )
    ax.set_ylabel("Mean Accuracy (%)")
    ax.set_title("Ablation Study — Leave-One-Sample-Out CV")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = plot_dir / "ablation_summary.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved ablation chart: {path}")


def plot_fold_comparison(all_results: list, plot_dir: Path):
    """Grouped bar chart showing per-fold accuracy for each config."""
    fig, ax = plt.subplots(figsize=(9, 5))

    n_configs = len(all_results)
    x = np.arange(len(SAMPLES))
    width = 0.8 / n_configs
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]

    for i, r in enumerate(all_results):
        fold_accs = [r["folds"][s] * 100 for s in SAMPLES]
        offset = (i - n_configs / 2 + 0.5) * width
        ax.bar(
            x + offset,
            fold_accs,
            width,
            label=r["config"],
            color=colors[i % len(colors)],
            edgecolor="black",
            linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"Sample {s}" for s in SAMPLES], fontsize=10)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Per-Fold Accuracy Comparison")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = plot_dir / "fold_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fold comparison: {path}")


# Cross-validation


def _fmt_scales(scales) -> str:
    """Compact scale list for config names: [2,3,4,5] -> '2-5'; [2,4,6] -> '2-4-6'."""
    s = sorted(int(x) for x in scales)
    if len(s) > 1 and s == list(range(s[0], s[-1] + 1)):
        return f"{s[0]}-{s[-1]}"
    return "-".join(str(x) for x in s)


def plot_scale_curve(scale_acc: dict, train_scales, config_name: str, plot_dir: Path):
    """Accuracy vs held-out acquisition scale (KTH-TIPS2 scale-split study).

    The x-axis is the held-out scale index; the shaded band marks the scales
    the model was trained on. A flat line = scale-invariant; a downward trend
    with growing |scale gap| = scale-sensitive.
    """
    if not scale_acc:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = sorted(scale_acc.keys())
    ys = [scale_acc[x] * 100 for x in xs]
    ax.plot(xs, ys, "o-", linewidth=1.8, markersize=7, color="tab:blue",
            label="held-out scale accuracy")
    mean_y = float(np.mean(ys))
    ax.axhline(mean_y, linestyle="--", linewidth=1.2, color="tab:orange",
               label=f"mean over held-out scales ({mean_y:.1f}%)")
    tr = sorted(int(s) for s in train_scales)
    ax.axvspan(min(tr) - 0.5, max(tr) + 0.5, color="gray", alpha=0.12,
               label=f"train scales ({_fmt_scales(tr)})")
    ax.set_xlabel("KTH-TIPS2 acquisition scale index (held out)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Scale generalization: {config_name}")
    _lo, _hi = min(ys + [mean_y]), max(ys + [mean_y])
    _pad = max(2.0, 0.15 * (_hi - _lo))
    ax.set_ylim(max(0.0, _lo - _pad), min(100.0, _hi + _pad))
    ax.set_xticks(xs)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = plot_dir / f"scale_curve_{config_name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved scale curve: {path}")


def run_cross_validation(
    data_root: str,
    fft_mode: str,
    use_dsp: bool,
    use_cnn: bool = True,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-4,  # changed from 1e-4
    fft_size: int = 200,
    device: str = "cpu",
    num_workers: int = 0,
    plot_dir: Path = None,
    dsp_cache_path: str = None,
    color_mode: str = "grayscale",
    circular: bool = False,
    circular_r: bool = False,
    fusion: str = "concat",
    blurpool: bool = False,
    blurpool_stem: bool = False,
    theta_roll_aug: bool = False,
    window: bool = False,
    tta: int = 0,
    seed: int = 0,
    kernel_size: int = 3,
    train_scales: list = None,
    test_scales: list = None,
    aug_mode: str = "full",
    dsp_groups: list = None,
    save_ckpt: bool = False,
) -> dict:
    """Run leave-one-sample-out 4-fold cross-validation.

    Model selection is done on a VALIDATION sample (one of the 3 training
    samples is held out per fold), never on the test sample — selecting on
    test leaks and inflates reported accuracy by ~1-2 points per fold.

    If train_scales/test_scales are given, the 4-fold sample CV is replaced by
    a SINGLE acquisition-scale split (scale-generalization study): fit on
    samples a,b,c at the train scales, validate on sample d at the train
    scales (selection never sees a test-scale image), then test on ALL four
    samples at the held-out test scales — reported overall AND per scale.
    """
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
    if theta_roll_aug and fft_mode == "logpolar" and aug_mode == "full":
        config_name += "_roll"
    if window:
        config_name += "_win"
    if tta > 0 and fft_mode == "logpolar":
        config_name += f"_tta{tta}"
    if kernel_size != 3:
        config_name += f"_k{kernel_size}"
    if aug_mode != "full":
        if aug_mode == "none":
            config_name += "_noaug"
        elif theta_roll_aug and fft_mode == "logpolar":
            config_name += "_rollonly"
        else:
            config_name += "_norot"
    if dsp_groups:
        config_name += "_feats-" + "+".join(dsp_groups)

    # Spatial rotation and theta-roll augmentation are controlled independently.
    train_augment = aug_mode != "none"
    train_aug_rotate = aug_mode == "full"

    if (train_scales is None) != (test_scales is None):
        raise ValueError("train_scales and test_scales must be provided together")
    scale_mode = train_scales is not None
    if scale_mode:
        overlap = set(int(s) for s in train_scales) & set(int(s) for s in test_scales)
        if overlap:
            raise ValueError(f"train/test scales overlap: {sorted(overlap)}")
        config_name += f"_sc{_fmt_scales(train_scales)}v{_fmt_scales(test_scales)}"

    if plot_dir is None:
        plot_dir = Path("plots") / f"{config_name}_{color_mode}_{epochs}ep"
    plot_dir.mkdir(parents=True, exist_ok=True)
    _stamp_run_info(plot_dir)
    print(f"\n{'=' * 60}")
    print(f"Config: {config_name}")
    print(f"{'=' * 60}")

    fold_results = {}
    class_names = None

    if scale_mode:
        # Fit and validate on training scales; test every sample at held-out scales.
        fold_plan = [{
            "tag": "scalesplit",
            "fit_samples": SAMPLES[:-1], "val_samples": [SAMPLES[-1]],
            "test_samples": list(SAMPLES),
            "fit_scales": list(train_scales), "val_scales": list(train_scales),
            "test_scales": list(test_scales),
        }]
    else:
        fold_plan = []
        for test_sample in SAMPLES:
            train_samples, test_samples = get_fold_splits(test_sample)
            # Reserve one training sample for checkpoint selection.
            fold_plan.append({
                "tag": test_sample,
                "fit_samples": train_samples[:-1],
                "val_samples": [train_samples[-1]],
                "test_samples": test_samples,
                "fit_scales": None, "val_scales": None, "test_scales": None,
            })

    for fold_i, fold in enumerate(fold_plan):
        seed_all(seed + fold_i)  # reproducible init/shuffle/aug per fold
        if scale_mode:
            print(
                f"\n--- Scale split: train scales {_fmt_scales(train_scales)} -> "
                f"test scales {_fmt_scales(test_scales)} "
                f"(fit on {fold['fit_samples']}, val on {fold['val_samples']}) ---"
            )
        else:
            print(
                f"\n--- Fold: test on sample {fold['tag']} "
                f"(fit on {fold['fit_samples']}, val on {fold['val_samples']}) ---"
            )

        # Datasets
        train_ds = KTHTIPS2Dataset(
            root=data_root,
            samples=fold["fit_samples"],
            fft_mode=fft_mode,
            use_dsp=use_dsp,
            fft_size=fft_size,
            dsp_cache_path=dsp_cache_path,
            color_mode=color_mode,
            augment=train_augment,
            compute_spectrum=use_cnn,
            theta_roll_aug=theta_roll_aug,
            window=window,
            scales=fold["fit_scales"],
            aug_rotate=train_aug_rotate,
            dsp_groups=dsp_groups,
        )
        val_ds = KTHTIPS2Dataset(
            root=data_root,
            samples=fold["val_samples"],
            fft_mode=fft_mode,
            use_dsp=use_dsp,
            fft_size=fft_size,
            dsp_cache_path=dsp_cache_path,
            color_mode=color_mode,
            augment=False,
            compute_spectrum=use_cnn,
            window=window,
            scales=fold["val_scales"],
            dsp_groups=dsp_groups,
        )
        test_ds = KTHTIPS2Dataset(
            root=data_root,
            samples=fold["test_samples"],
            fft_mode=fft_mode,
            use_dsp=use_dsp,
            fft_size=fft_size,
            dsp_cache_path=dsp_cache_path,
            color_mode=color_mode,
            augment=False,
            compute_spectrum=use_cnn,
            window=window,
            scales=fold["test_scales"],
            dsp_groups=dsp_groups,
        )

        if class_names is None:
            class_names = train_ds.materials

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,  # a size-1 tail batch breaks BatchNorm in train mode
            num_workers=num_workers,
            pin_memory=(device != "cpu"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device != "cpu"),
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device != "cpu"),
        )

        # Model and optimizer
        in_channels = 3 if color_mode == "rgb" else 1
        model = TextureClassifier(
            num_classes=train_ds.num_classes,
            in_channels=in_channels,
            use_cnn=use_cnn,
            use_dsp=use_dsp,
            dsp_dim=train_ds.dsp_dim,
            circular=eff_circular,
            circular_r=eff_circular_r,
            blurpool=blurpool,
            blurpool_stem=blurpool_stem,
            fusion=eff_fusion,
            kernel_size=kernel_size,
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        # Select checkpoints on validation accuracy.
        best_val_acc = 0.0
        best_state = None
        eval_interval = 5
        history = {
            "epochs": [],
            "train_loss": [],
            "train_acc": [],
            "test_loss": [],   # actually VAL loss (key kept for plot compat)
            "test_acc": [],    # actually VAL acc  (key kept for plot compat)
        }

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            scheduler.step()

            if epoch % eval_interval == 0 or epoch == epochs:
                val_loss, val_acc, _, _ = evaluate(
                    model, val_loader, criterion, device
                )

                history["epochs"].append(epoch)
                history["train_loss"].append(train_loss)
                history["train_acc"].append(train_acc)
                history["test_loss"].append(val_loss)
                history["test_acc"].append(val_acc)

                print(
                    f"  Epoch {epoch:3d}  train_loss={train_loss:.4f}  "
                    f"train_acc={train_acc:.3f}  val_acc={val_acc:.3f}"
                )

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = {
                        k: v.cpu().clone() for k, v in model.state_dict().items()
                    }

        # Evaluate the selected checkpoint on the test fold.
        if best_state is not None:
            model.load_state_dict(best_state)
        test_loss, test_acc, preds, labels = evaluate(
            model, test_loader, criterion, device, tta=tta
        )
        print(
            f"  Test accuracy: {test_acc:.4f} "
            f"(val-selected, best_val={best_val_acc:.4f})"
        )

        # Optionally save the selected checkpoint.
        if save_ckpt:
            state = best_state if best_state is not None else {
                k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save({
                "state_dict": state,
                "config": config_name,
                "seed": seed,
                "fold": fold["tag"],
                "best_val_acc": float(best_val_acc),
                "test_acc": float(test_acc),
                "selected": "val" if best_state is not None else "final",
                "fft_mode": fft_mode, "use_cnn": use_cnn, "use_dsp": use_dsp,
                "circular": circular, "circular_r": circular_r,
                "blurpool": blurpool, "blurpool_stem": blurpool_stem,
                "theta_roll_aug": theta_roll_aug, "fusion": fusion,
                "kernel_size": kernel_size,
                "aug_mode": aug_mode, "dsp_groups": dsp_groups,
            }, plot_dir / f"ckpt_{config_name}_seed{seed}_fold{fold['tag']}.pt")
            print(f"  saved checkpoint -> {plot_dir}/ckpt_{config_name}_seed{seed}_fold{fold['tag']}.pt")

        # Evaluate the selected model separately at each held-out scale.
        scale_acc = None
        if scale_mode:
            scale_acc = {}
            for s in sorted(set(int(x) for x in test_scales)):
                ds_s = KTHTIPS2Dataset(
                    root=data_root,
                    samples=list(SAMPLES),
                    fft_mode=fft_mode,
                    use_dsp=use_dsp,
                    fft_size=fft_size,
                    dsp_cache_path=dsp_cache_path,
                    color_mode=color_mode,
                    augment=False,
                    compute_spectrum=use_cnn,
                    window=window,
                    scales=[s],
                )
                if len(ds_s) == 0:
                    print(f"    held-out scale {s}: no images, skipped")
                    continue
                loader_s = DataLoader(
                    ds_s,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=(device != "cpu"),
                )
                _, acc_s, _, _ = evaluate(model, loader_s, criterion, device, tta=tta)
                scale_acc[int(s)] = float(acc_s)
                print(f"    held-out scale {s}: acc={acc_s:.4f} ({len(ds_s)} images)")
            plot_scale_curve(scale_acc, train_scales, config_name, plot_dir)

        # Fold plots
        plot_training_curves(history, config_name, fold["tag"], plot_dir)
        plot_confusion_matrix(
            preds, labels, class_names, config_name, fold["tag"], plot_dir
        )

        fold_results[fold["tag"]] = {
            "accuracy": test_acc,
            "preds": preds.tolist(),
            "labels": labels.tolist(),
        }
        if scale_acc is not None:
            fold_results[fold["tag"]]["scale_accuracy"] = scale_acc

    # Summary
    fold_tags = [f["tag"] for f in fold_plan]
    accs = [fold_results[t]["accuracy"] for t in fold_tags]
    mean_acc = np.mean(accs)
    std_acc = np.std(accs)
    print(f"\n{config_name} => Mean accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(
        f"  Per-fold: "
        + "  ".join(f"{t}={fold_results[t]['accuracy']:.3f}" for t in fold_tags)
    )

    summary = {
        "config": config_name,
        "fft_mode": fft_mode,
        "use_cnn": use_cnn,
        "use_dsp": use_dsp,
        "circular": eff_circular,
        "circular_r": eff_circular_r,
        "fusion": eff_fusion,
        "aug_mode": aug_mode,
        "dsp_groups": dsp_groups,
        "mean_accuracy": float(mean_acc),
        "std_accuracy": float(std_acc),
        "folds": {t: fold_results[t]["accuracy"] for t in fold_tags},
    }
    if scale_mode:
        summary["scale_split"] = {
            "train_scales": sorted(int(s) for s in train_scales),
            "test_scales": sorted(int(s) for s in test_scales),
        }
        summary["scale_accuracy"] = fold_results["scalesplit"].get(
            "scale_accuracy", {}
        )

    # Write the same summary schema for single and ablation runs.
    with open(plot_dir / "results.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


# Ablation study


def run_ablation(
    data_root,
    epochs,
    batch_size,
    lr,
    fft_size,
    device,
    num_workers,
    dsp_cache_path=None,
    color_mode="grayscale",
    with_circular=False,
    with_gated=False,
    blurpool=False,
    blurpool_stem=False,
    theta_roll_aug=False,
    window=False,
    tta=0,
    seed=0,
    kernel_size=3,
    train_scales=None,
    test_scales=None,
):
    """Run the full ablation: {cartesian, logpolar} × {dsp, nodsp}, plus DSP-only.

    Optional extra variants (appended to the base 5 configs so everything ends
    up in ONE summary plot / results.json):
        with_circular: log-polar configs with circular theta-padding
        with_gated:    dsp configs with gated (GMU) fusion instead of concat
    If both are set, the combined logpolar+circular+gated config is also run.
    """
    suffix = ("_circ" if with_circular else "") + ("_gated" if with_gated else "")
    plot_dir = Path("plots") / f"ablation_{color_mode}_{epochs}ep{suffix}"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # (fft_mode, use_cnn, use_dsp, circular, fusion)
    configs = [
        ("cartesian", True, False, False, "concat"),
        ("cartesian", True, True, False, "concat"),
        ("logpolar", True, False, False, "concat"),
        ("logpolar", True, True, False, "concat"),
        ("none", False, True, False, "concat"),  # DSP-only baseline
    ]
    if with_circular:
        configs += [
            ("logpolar", True, False, True, "concat"),
            ("logpolar", True, True, True, "concat"),
        ]
    if with_gated:
        configs += [
            ("cartesian", True, True, False, "gated"),
            ("logpolar", True, True, False, "gated"),
        ]
    if with_circular and with_gated:
        configs += [("logpolar", True, True, True, "gated")]

    all_results = []
    for fft_mode, use_cnn, use_dsp, circ, fusion in configs:
        result = run_cross_validation(
            data_root=data_root,
            fft_mode=fft_mode,
            use_cnn=use_cnn,
            use_dsp=use_dsp,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            fft_size=fft_size,
            device=device,
            num_workers=num_workers,
            plot_dir=plot_dir,
            dsp_cache_path=dsp_cache_path,
            color_mode=color_mode,
            circular=circ,
            fusion=fusion,
            blurpool=blurpool,
            blurpool_stem=blurpool_stem,
            theta_roll_aug=theta_roll_aug,
            window=window,
            tta=tta,
            seed=seed,
            kernel_size=kernel_size,
            train_scales=train_scales,
            test_scales=test_scales,
        )
        all_results.append(result)

    # Summary table
    print("\n" + "=" * 60)
    print("ABLATION RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Config':<25} {'Mean Acc':>10} {'Std':>10}")
    print("-" * 45)
    for r in all_results:
        print(
            f"{r['config']:<25} {r['mean_accuracy']:>10.4f} {r['std_accuracy']:>10.4f}"
        )

    print("\n2×2 Table (base concat, no circular):")
    print(f"{'':>15} {'No DSP':>12} {'+ DSP':>12}")
    base = [
        r
        for r in all_results
        if r.get("fusion", "concat") == "concat" and not r.get("circular", False)
    ]
    cart = {
        r["use_dsp"]: r["mean_accuracy"] for r in base if r["fft_mode"] == "cartesian"
    }
    lp = {
        r["use_dsp"]: r["mean_accuracy"] for r in base if r["fft_mode"] == "logpolar"
    }
    print(f"{'Cartesian':>15} {cart.get(False, 0):>12.4f} {cart.get(True, 0):>12.4f}")
    print(f"{'Log-Polar':>15} {lp.get(False, 0):>12.4f} {lp.get(True, 0):>12.4f}")

    dsponly = next((r["mean_accuracy"] for r in all_results if not r["use_cnn"]), None)
    if dsponly is not None:
        print(f"{'DSP-only':>15} {dsponly:>25.4f}")

    # Results and plots
    out_path = plot_dir / "results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    plot_ablation_summary(all_results, plot_dir)
    plot_fold_comparison(all_results, plot_dir)

    return all_results


# CLI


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


def main():
    parser = argparse.ArgumentParser(description="Log-Polar FFT Texture Classification")
    parser.add_argument(
        "--data_root", type=str, required=True, help="Path to KTH-TIPS2 root dir"
    )
    parser.add_argument(
        "--fft_mode", type=str, default="cartesian", choices=["cartesian", "logpolar"]
    )
    parser.add_argument(
        "--use_dsp", action="store_true", help="Include DSP features (46-dim grayscale / 144-dim RGB)"
    )
    parser.add_argument(
        "--dsp_only",
        action="store_true",
        help="Train DSP branch only (no CNN, no FFT)",
    )
    parser.add_argument(
        "--ablation", action="store_true", help="Run full ablation study (+ DSP-only)"
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--fft_size", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--dsp_cache",
        type=str,
        default=None,
        help="Path to precomputed dsp_features.json",
    )
    parser.add_argument(
        "--color_mode", type=str, default="grayscale", choices=["grayscale", "rgb"]
    )
    parser.add_argument("--circular", action="store_true",
                        help="Circular padding along theta (applied to log-polar only)")
    parser.add_argument("--circular_r", action="store_true",
                        help="Circular padding along log-r instead (exploratory; log-polar only)")
    parser.add_argument("--fusion", type=str, default="concat",
                        choices=["concat", "gated"],
                        help="Branch fusion for single runs: concat or gated (GMU)")
    parser.add_argument("--with_gated", action="store_true",
                        help="Ablation only: also run gated-fusion variants of the dsp configs")
    parser.add_argument("--with_circular", action="store_true",
                        help="Ablation only: also run circular-padding variants of the logpolar configs")
    parser.add_argument("--blurpool", action="store_true",
                        help="Anti-aliased downsampling (BlurPool Tri-3, circular-theta/reflect-r) "
                             "at stage transitions — protects rotation/scale equivariance")
    parser.add_argument("--blurpool_stem", action="store_true",
                        help="Also anti-alias the 5x5 stem (A/B this)")
    parser.add_argument("--theta_roll_aug", action="store_true",
                        help="Exact rotation augmentation via circular theta-rolls of the "
                             "log-polar spectrum (logpolar mode only)")
    parser.add_argument("--aug_mode", type=str, default="full",
                        choices=["full", "norot", "none"],
                        help="Train-time augmentation arm (rotation-aug ablation): "
                             "full = flips+rotation+brightness (+theta-roll if flagged, "
                             "original regime); norot = flips+brightness only "
                             "(no image rotation, no theta-roll); none = no augmentation.")
    parser.add_argument("--dsp_groups", type=str, default=None,
                        help="Comma-separated subset of radial,angular,global: select "
                             "feature groups from the 46-d spectral-stats vector "
                             "(Table I group ablation). Default None = all 46.")
    parser.add_argument("--save_ckpt", action="store_true",
                        help="Save the val-selected model weights of every fold/split "
                             "as ckpt_<config>_fold<X>.pt in the plot dir.")
    parser.add_argument("--window", action="store_true",
                        help="Hann window + mean removal before the FFT")
    parser.add_argument("--tta", type=int, default=0,
                        help="Theta-roll TTA: average softmax over N evenly spaced angular rolls")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    parser.add_argument("--kernel_size", type=int, default=3,
                        help="Conv kernel size for the CNN blocks (odd; stem stays 5x5, "
                             "BlurPool Tri-3 unchanged). !=3 appends _k<n> to the config.")
    parser.add_argument("--n_seeds", type=int, default=1,
                        help="Repeat the full evaluation protocol with this many base "
                             "seeds (seed, seed+1000, ...) and aggregate: guards against "
                             "seed-dependent conclusions. 1 = previous behavior.")
    parser.add_argument("--train_scales", type=str, default=None,
                        help="Scale-split mode (KTH-TIPS2 only): comma-separated "
                             "acquisition-scale indices to TRAIN on, e.g. '2,3,4,5'. "
                             "Requires --test_scales. Replaces the 4-fold sample CV "
                             "with a single scale split; test accuracy is reported "
                             "overall AND per held-out scale.")
    parser.add_argument("--test_scales", type=str, default=None,
                        help="Comma-separated acquisition-scale indices to TEST on "
                             "(held out from training), e.g. '6,7,8,9,10'.")
    args = parser.parse_args()

    train_scales = ([int(x) for x in args.train_scales.split(",")]
                    if args.train_scales else None)
    test_scales = ([int(x) for x in args.test_scales.split(",")]
                   if args.test_scales else None)
    if (train_scales is None) != (test_scales is None):
        parser.error("--train_scales and --test_scales must be given together")
    if train_scales and test_scales and set(train_scales) & set(test_scales):
        parser.error("--train_scales and --test_scales overlap")
    _init_run_info(args)

    mp.set_sharing_strategy("file_system")

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    if args.ablation:
        run_ablation(
            data_root=args.data_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            fft_size=args.fft_size,
            device=device,
            num_workers=args.num_workers,
            dsp_cache_path=args.dsp_cache,
            color_mode=args.color_mode,
            with_circular=args.with_circular or args.circular,
            with_gated=args.with_gated,
            blurpool=args.blurpool,
            blurpool_stem=args.blurpool_stem,
            theta_roll_aug=args.theta_roll_aug,
            window=args.window,
            tta=args.tta,
            seed=args.seed,
            kernel_size=args.kernel_size,
            train_scales=train_scales,
            test_scales=test_scales,
        )
    else:
        seed_summaries = []
        for seed_i in range(args.n_seeds):
            seed_summaries.append(run_cross_validation(
                data_root=args.data_root,
                fft_mode=args.fft_mode,
                use_cnn=not args.dsp_only,
                use_dsp=True if args.dsp_only else args.use_dsp,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                fft_size=args.fft_size,
                device=device,
                num_workers=args.num_workers,
                dsp_cache_path=args.dsp_cache,
                color_mode=args.color_mode,
                circular=args.circular,
                circular_r=args.circular_r,
                fusion=args.fusion,
                blurpool=args.blurpool,
                blurpool_stem=args.blurpool_stem,
                theta_roll_aug=args.theta_roll_aug,
                window=args.window,
                tta=args.tta,
                seed=args.seed + seed_i * 1000,
                kernel_size=args.kernel_size,
                train_scales=train_scales,
                test_scales=test_scales,
                aug_mode=args.aug_mode,
                dsp_groups=(args.dsp_groups.split(",") if args.dsp_groups else None),
                save_ckpt=args.save_ckpt,
            ))
            if args.n_seeds > 1:  # checkpoint after every seed
                rec = aggregate_seed_summaries(seed_summaries)
                ck_dir = Path("plots") / f"{rec['config']}_{args.color_mode}_{args.epochs}ep"
                ck_dir.mkdir(parents=True, exist_ok=True)
                with open(ck_dir / "results.json", "w") as f:
                    json.dump(rec, f, indent=2)
                print(f"  [checkpoint] seed {seed_i + 1}/{args.n_seeds} done -> results.json", flush=True)
        if args.n_seeds > 1:
            rec = aggregate_seed_summaries(seed_summaries)
            plot_dir = Path("plots") / f"{rec['config']}_{args.color_mode}_{args.epochs}ep"
            with open(plot_dir / "results.json", "w") as f:
                json.dump(rec, f, indent=2)
            print(f"\n{rec['config']} => {rec['mean_accuracy']:.4f} +/- {rec['std_accuracy']:.4f}"
                  f"  (grand: {args.n_seeds} seeds x {len(seed_summaries[0]['folds'])} folds)")
            print(f"  per-seed means: {[round(m, 4) for m in rec['per_seed_means']]}"
                  f"  (seed-mean std: {rec['seed_mean_std']:.4f})")


if __name__ == "__main__":
    main()
