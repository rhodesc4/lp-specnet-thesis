"""Train LP-SpecNet on DTD's predefined splits.

Usage:
    python experiments/train_dtd.py --data_root /path/to/dtd --ablation

    python experiments/train_dtd.py --data_root /path/to/dtd --ablation \
        --with_circular --with_gated

    python experiments/train_dtd.py --data_root /path/to/dtd \
        --fft_mode logpolar --use_dsp --circular --fusion gated
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lpspecnet.data.dtd import load_dtd_split, load_dtd_split_with_val
from lpspecnet.models.lpspecnet import TextureClassifier
from lpspecnet.training import (
    aggregate_seed_summaries,
    evaluate,
    plot_ablation_summary,
    plot_confusion_matrix,
    seed_all,
    train_one_epoch,
)
from lpspecnet.data.uiuc import UIUCDataset, precompute_dsp_cache
from lpspecnet.features.spectral_stats import group_index


def _config_name(fft_mode, use_cnn, use_dsp, eff_circular, eff_circular_r, eff_fusion,
                 blurpool, blurpool_stem, theta_roll_aug, window, tta, kernel_size=3):
    if not use_cnn:
        name = "dsponly"
    elif use_dsp:
        name = f"{fft_mode}_dsp"
    else:
        name = f"{fft_mode}_nodsp"
    if eff_circular:
        name += "_circ"
    if eff_circular_r:
        name += "_circr"
    if eff_fusion == "gated":
        name += "_gated"
    if blurpool:
        name += "_bp"
    if blurpool_stem:
        name += "_bpstem"
    if theta_roll_aug and fft_mode == "logpolar":
        name += "_roll"
    if window:
        name += "_win"
    if tta > 0 and fft_mode == "logpolar":
        name += f"_tta{tta}"
    if kernel_size != 3:
        name += f"_k{kernel_size}"
    return name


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


def run_config(
    root, class_names, fft_mode, use_cnn, use_dsp, dsp_cache, n_splits, epochs,
    batch_size, lr, fft_size, img_size, device, num_workers, augment, plot_dir,
    fold_val_into_train, circular=False, circular_r=False, fusion="concat",
    blurpool=False, blurpool_stem=False, theta_roll_aug=False, window=False,
    tta=0, seed=0, color_mode="grayscale",
    rgb_global_norm=False, grad_clip=0.0, kernel_size=3,
    aug_rotate=True, dsp_groups=None, save_ckpt=False,
):
    """Train one configuration across DTD's predefined splits.

    Validation selects the checkpoint unless ``fold_val_into_train`` is set,
    in which case the final epoch is evaluated.
    """
    eff_circular = (fft_mode == "logpolar") and circular
    eff_circular_r = (fft_mode == "logpolar") and circular_r
    eff_fusion = fusion if (use_cnn and use_dsp) else "concat"
    config_name = _config_name(fft_mode, use_cnn, use_dsp, eff_circular, eff_circular_r,
                               eff_fusion, blurpool, blurpool_stem,
                               theta_roll_aug and aug_rotate,
                               window, tta, kernel_size)
    if color_mode == "rgb":
        config_name += "_rgb"
    # Spatial rotation and theta-roll augmentation are controlled independently.
    if not augment:
        config_name += "_noaug"
    elif not aug_rotate and theta_roll_aug and fft_mode == "logpolar":
        config_name += "_rollonly"
    elif not aug_rotate:
        config_name += "_norot"
    if dsp_groups:
        config_name += "_feats-" + "+".join(dsp_groups)

    print(f"\n{'=' * 60}\nConfig: {config_name}\n{'=' * 60}")

    dsp_dim = 46
    if dsp_cache:
        dsp_dim = len(next(iter(dsp_cache.values())))
    if dsp_groups:
        dsp_dim = int(len(group_index(dsp_groups)))

    split_accs = []
    best_preds, best_labels, best_overall = None, None, 0.0

    for split in range(1, n_splits + 1):
        seed_all(seed + split)  # reproducible init/shuffle/aug per split
        _, train_items, val_items, test_items = load_dtd_split_with_val(root, split)
        if fold_val_into_train:
            fit_items = train_items + val_items
            val_items = None  # no selection possible — final-epoch eval
        else:
            fit_items = train_items

        train_ds = UIUCDataset(
            fit_items, fft_mode, use_dsp, dsp_cache, img_size=img_size,
            fft_size=fft_size, augment=augment, compute_spectrum=use_cnn,
            theta_roll_aug=theta_roll_aug, window=window, color_mode=color_mode,
            rgb_global_norm=rgb_global_norm, aug_rotate=aug_rotate,
            dsp_groups=dsp_groups,
        )
        test_ds = UIUCDataset(
            test_items, fft_mode, use_dsp, dsp_cache, img_size=img_size,
            fft_size=fft_size, augment=False, compute_spectrum=use_cnn,
            window=window, color_mode=color_mode,
            rgb_global_norm=rgb_global_norm, dsp_groups=dsp_groups,
        )

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
            num_workers=num_workers, pin_memory=(device == "cuda"),
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=(device == "cuda"),
        )
        if val_items is not None:
            val_ds = UIUCDataset(
                val_items, fft_mode, use_dsp, dsp_cache, img_size=img_size,
                fft_size=fft_size, augment=False, compute_spectrum=use_cnn,
                window=window, color_mode=color_mode,
                rgb_global_norm=rgb_global_norm, dsp_groups=dsp_groups,
            )
            val_loader = DataLoader(
                val_ds, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=(device == "cuda"),
            )
        else:
            val_loader = None

        model = TextureClassifier(
            num_classes=len(class_names),
            in_channels=3 if color_mode == "rgb" else 1,
            use_cnn=use_cnn,
            use_dsp=use_dsp,
            dsp_dim=dsp_dim,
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

        best_val_acc = 0.0
        best_state = None
        train_loss, train_acc = float("nan"), float("nan")
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device, grad_clip=grad_clip
            )
            scheduler.step()
            if epoch % 5 == 0 or epoch == epochs:
                msg = f"    ep {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f}"
                if val_loader is not None:
                    _, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
                    msg += f" val_acc={val_acc:.4f}"
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(msg, flush=True)

        # Report runs that remain near chance on the training set.
        chance = 1.0 / len(class_names)
        if train_acc < 2.5 * chance:
            print(f"    WARNING split {split}: final train acc {train_acc:.4f} is near "
                  f"chance ({chance:.4f}) — likely optimization collapse (dead network).",
                  flush=True)

        # Evaluate the selected checkpoint, or the final epoch without validation.
        if best_state is not None:
            model.load_state_dict(best_state)
        _, acc, preds, labels = evaluate(model, test_loader, criterion, device, tta=tta)
        if acc > best_overall:
            best_overall, best_preds, best_labels = acc, preds, labels

        split_accs.append(acc)

        # Optionally save the selected weights.
        if save_ckpt:
            state = best_state if best_state is not None else {
                k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save({
                "state_dict": state,
                "config": config_name,
                "seed": seed,
                "split": split,
                "best_val_acc": float(best_val_acc),
                "test_acc": float(acc),
                "selected": "val" if best_state is not None else "final",
                "fft_mode": fft_mode, "use_cnn": use_cnn, "use_dsp": use_dsp,
                "theta_roll_aug": theta_roll_aug,
                "color_mode": color_mode,
                "aug_mode": ("full" if (augment and aug_rotate)
                             else (("rollonly" if (theta_roll_aug and fft_mode == "logpolar")
                                    else "norot") if augment else "none")),
                "dsp_groups": dsp_groups,
            }, plot_dir / f"ckpt_{config_name}_seed{seed}_split{split}.pt")
            print(f"  saved checkpoint -> {plot_dir}/ckpt_{config_name}_seed{seed}_split{split}.pt")
        print(f"  split {split}: acc={acc:.4f}"
              + (f" (best_val={best_val_acc:.4f})" if val_loader is not None
                 else " (final epoch, no selection)"))

    mean_acc = float(np.mean(split_accs))
    std_acc = float(np.std(split_accs))
    print(f"{config_name} => {mean_acc:.4f} +/- {std_acc:.4f}  (over {n_splits} splits)")

    if best_preds is not None:
        plot_confusion_matrix(best_preds, best_labels, class_names, config_name, "dtd", plot_dir)

    return {
        "config": config_name,
        "fft_mode": fft_mode,
        "use_cnn": use_cnn,
        "use_dsp": use_dsp,
        "circular": eff_circular,
        "circular_r": eff_circular_r,
        "fusion": eff_fusion,
        "color_mode": color_mode,
        "rgb_global_norm": bool(rgb_global_norm),
        "grad_clip": float(grad_clip),
        "aug_mode": ("full" if (augment and aug_rotate)
                     else (("rollonly" if (theta_roll_aug and fft_mode == "logpolar")
                            else "norot") if augment else "none")),
        "dsp_groups": dsp_groups,
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "split_accuracies": [float(a) for a in split_accs],
    }


def main():
    ap = argparse.ArgumentParser(description="DTD Texture Classification")
    ap.add_argument("--data_root", type=str, required=True,
                    help="DTD root (contains images/ and labels/)")
    ap.add_argument("--fft_mode", type=str, default="cartesian",
                    choices=["cartesian", "logpolar"])
    ap.add_argument("--use_dsp", action="store_true", help="Include spectral-stats branch")
    ap.add_argument("--dsp_only", action="store_true", help="Spectral-stats branch only")
    ap.add_argument("--ablation", action="store_true", help="Run the ablation")
    ap.add_argument("--circular", action="store_true",
                    help="Circular padding along theta (log-polar only)")
    ap.add_argument("--circular_r", action="store_true",
                    help="Circular padding along log-r instead (exploratory; log-polar only)")
    ap.add_argument("--fusion", type=str, default="concat", choices=["concat", "gated"],
                    help="Branch fusion for single runs: concat or gated (GMU)")
    ap.add_argument("--with_gated", action="store_true",
                    help="Ablation only: also run gated-fusion variants of the dsp configs")
    ap.add_argument("--with_circular", action="store_true",
                    help="Ablation only: also run circular-padding variants of the logpolar configs")
    ap.add_argument("--n_splits", type=int, default=10,
                    help="How many of DTD's 10 official splits to run (default all 10)")
    ap.add_argument("--fold_val_into_train", action="store_true",
                    help="Merge val into train (more data, but then NO checkpoint "
                         "selection — final-epoch eval only). Default: fit on train, "
                         "select best epoch on the official val partition.")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--grad_clip", type=float, default=0.0,
                    help="Gradient-norm clipping (0 = off). Recommended 5.0 for rgb: "
                         "guards against the seed-dependent dead-network collapse "
                         "observed on DTD rgb runs.")
    ap.add_argument("--rgb_global_norm", action="store_true",
                    help="RGB only: normalize the 3 channel spectra with ONE shared "
                         "min/max instead of per-channel min/max — preserves color "
                         "ratios and avoids stretching a near-flat channel's noise "
                         "to full range.")
    ap.add_argument("--fft_size", type=int, default=200)
    ap.add_argument("--img_size", type=int, default=200)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--aug_mode", type=str, default="full",
                    choices=["full", "norot", "none"],
                    help="Training augmentation: full = flips, rotation, and brightness; "
                         "norot = flips and brightness; none = no augmentation.")
    ap.add_argument("--dsp_groups", type=str, default=None,
                    help="Comma-separated subset of radial,angular,global: select feature "
                         "groups from the 46-d spectral-stats vector (Table I group "
                         "ablation). Default None = all 46.")
    ap.add_argument("--save_ckpt", action="store_true",
                    help="Save the selected model weights of every split as "
                         "ckpt_<config>_split<X>.pt in the plot dir.")
    ap.add_argument("--out_tag", type=str, default="")
    ap.add_argument("--blurpool", action="store_true",
                    help="Anti-aliased downsampling (BlurPool Tri-3, circular-theta/reflect-r)")
    ap.add_argument("--blurpool_stem", action="store_true",
                    help="Also anti-alias the 5x5 stem (A/B this)")
    ap.add_argument("--theta_roll_aug", action="store_true",
                    help="Exact rotation augmentation via circular theta-rolls (logpolar only)")
    ap.add_argument("--window", action="store_true",
                    help="Hann window + mean removal before the FFT")
    ap.add_argument("--tta", type=int, default=0,
                    help="Theta-roll TTA: average softmax over N evenly spaced angular rolls")
    ap.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    ap.add_argument("--kernel_size", type=int, default=3,
                    help="Conv kernel size for the CNN blocks (odd; stem stays 5x5, "
                         "BlurPool Tri-3 unchanged). !=3 appends _k<n> to the config.")
    ap.add_argument("--n_seeds", type=int, default=1,
                    help="Repeat the full protocol (n_splits per seed) with this many "
                         "base seeds (seed, seed+1000, ...) and aggregate: guards "
                         "against seed-dependent conclusions. 1 = previous behavior.")
    ap.add_argument("--color_mode", choices=["grayscale", "rgb"], default="grayscale",
                    help="rgb = 3-channel spectra + 144-dim DSP features (DTD is a color dataset)")
    args = ap.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    if not 1 <= args.n_splits <= 10:
        raise SystemExit("--n_splits must be between 1 and 10 (DTD defines 10 splits).")

    fold_val = args.fold_val_into_train
    class_names, tr0, va0, te0 = load_dtd_split_with_val(args.data_root, 1)
    print(f"Loaded DTD: {len(class_names)} classes | split 1: "
          f"{len(tr0)} train, {len(va0)} val, {len(te0)} test "
          f"({'fold val into train (final-epoch eval)' if fold_val else 'select on val'})")

    # Preserve the legacy --no_augment alias.
    if args.no_augment and args.aug_mode == "full":
        args.aug_mode = "none"
    augment = args.aug_mode != "none"
    aug_rotate = args.aug_mode == "full"
    dsp_groups = args.dsp_groups.split(",") if args.dsp_groups else None
    with_circ = args.with_circular or args.circular

    # Splits reuse one statistics cache.
    need_dsp = args.ablation or args.use_dsp or args.dsp_only
    dsp_cache = None
    if need_dsp:
        pool = {}
        for s in range(1, args.n_splits + 1):
            _, tr, va, te = load_dtd_split_with_val(args.data_root, s)
            for p, l in tr + va + te:
                pool[str(p)] = (p, l)
        dsp_cache = precompute_dsp_cache(list(pool.values()), args.img_size,
                                         color_mode=args.color_mode)
        print(f"  Precomputed spectral stats for {len(dsp_cache)} images "
              f"({len(next(iter(dsp_cache.values())))}-dim)")

    if args.ablation:
        tag = "ablation"
        tag += ("_circ" if with_circ else "") + ("_gated" if args.with_gated else "")
    elif args.dsp_only:
        tag = "dsponly"
    else:
        tag = args.fft_mode
        # Include flags in output paths to avoid collisions between parallel runs.
        tag += ("_nodsp" if not args.use_dsp else "")
        tag += ("_circ" if args.circular else "")
        tag += ("_circr" if args.circular_r else "")
        tag += ("_gated" if args.fusion == "gated" else "")
        tag += ("_bp" if args.blurpool else "") + ("_bpstem" if args.blurpool_stem else "")
        tag += ("_roll" if (args.theta_roll_aug and args.aug_mode == "full") else "") + ("_win" if args.window else "")
        tag += (f"_tta{args.tta}" if args.tta > 0 else "")
        tag += ("_rgb" if args.color_mode == "rgb" else "")
        tag += ("_gn" if args.rgb_global_norm else "")
        tag += (f"_clip{args.grad_clip:g}" if args.grad_clip > 0 else "")
        tag += (f"_k{args.kernel_size}" if args.kernel_size != 3 else "")
        if args.aug_mode == "none":
            tag += "_noaug"
        elif args.aug_mode == "norot" and args.theta_roll_aug:
            tag += "_rollonly"
        elif args.aug_mode == "norot":
            tag += "_norot"
        tag += (f"_feats-{'+'.join(dsp_groups)}" if dsp_groups else "")
        tag += ("_foldval" if args.fold_val_into_train else "_valsel")
    suffix = f"_{args.out_tag}" if args.out_tag else ""
    plot_dir = Path("plots") / f"dtd_{tag}_{args.epochs}ep{suffix}"
    plot_dir.mkdir(parents=True, exist_ok=True)
    _init_run_info(args)
    _stamp_run_info(plot_dir)

    common = dict(
        root=args.data_root, class_names=class_names, dsp_cache=dsp_cache,
        n_splits=args.n_splits, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, fft_size=args.fft_size, img_size=args.img_size, device=device,
        num_workers=args.num_workers, augment=augment, plot_dir=plot_dir,
        fold_val_into_train=fold_val,
        blurpool=args.blurpool, blurpool_stem=args.blurpool_stem,
        theta_roll_aug=args.theta_roll_aug, window=args.window,
        tta=args.tta, seed=args.seed, color_mode=args.color_mode,
        kernel_size=args.kernel_size,
        rgb_global_norm=args.rgb_global_norm, grad_clip=args.grad_clip,
        aug_rotate=aug_rotate, dsp_groups=dsp_groups,
        save_ckpt=args.save_ckpt,
    )

    if args.ablation:
        # (fft_mode, use_cnn, use_dsp, circular, fusion)
        configs = [
            ("cartesian", True, False, False, "concat"),
            ("cartesian", True, True, False, "concat"),
            ("logpolar", True, False, False, "concat"),
            ("logpolar", True, True, False, "concat"),
            ("none", False, True, False, "concat"),  # spectral-stats only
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

        all_results = [
            run_config(fft_mode=fm, use_cnn=uc, use_dsp=ud, circular=circ,
                       fusion=fus, **common)
            for fm, uc, ud, circ, fus in configs
        ]

        print("\n" + "=" * 60 + "\nDTD ABLATION SUMMARY\n" + "=" * 60)
        print(f"{'Config':<28}{'Mean':>10}{'Std':>10}")
        for r in all_results:
            print(f"{r['config']:<28}{r['mean_accuracy']*100:>9.1f}%{r['std_accuracy']*100:>9.1f}%")

        with open(plot_dir / "results_dtd.json", "w") as f:
            json.dump(all_results, f, indent=2)
        plot_ablation_summary(all_results, plot_dir)
        print(f"\nSaved results + plots to {plot_dir}")
    else:
        use_cnn = not args.dsp_only
        use_dsp = True if args.dsp_only else args.use_dsp
        fft_mode = "none" if args.dsp_only else args.fft_mode
        seed_summaries = []
        for seed_i in range(args.n_seeds):
            seed_summaries.append(run_config(
                fft_mode=fft_mode, use_cnn=use_cnn, use_dsp=use_dsp,
                circular=args.circular, circular_r=args.circular_r, fusion=args.fusion,
                **{**common, "seed": args.seed + seed_i * 1000}))
            # Save progress after each seed.
            rec = aggregate_seed_summaries(seed_summaries) if len(seed_summaries) > 1 else seed_summaries[0]
            with open(plot_dir / "results_dtd.json", "w") as f:
                json.dump([rec], f, indent=2)
            print(f"  [checkpoint] seed {seed_i + 1}/{args.n_seeds} done -> results_dtd.json", flush=True)
        rec = aggregate_seed_summaries(seed_summaries) if args.n_seeds > 1 else seed_summaries[0]
        with open(plot_dir / "results_dtd.json", "w") as f:
            json.dump([rec], f, indent=2)
        if args.n_seeds > 1:
            print(f"\n{rec['config']} => {rec['mean_accuracy']:.4f} +/- {rec['std_accuracy']:.4f}"
                  f"  (grand: {args.n_seeds} seeds x {args.n_splits} splits)")
            print(f"  per-seed means: {[round(m, 4) for m in rec['per_seed_means']]}"
                  f"  (seed-mean std: {rec['seed_mean_std']:.4f})")
        print(f"\nSaved results to {plot_dir}")


if __name__ == "__main__":
    main()
