"""Train LP-SpecNet on repeated stratified UIUCTex splits.

Usage:
    python experiments/train_uiuc.py --data_root /path/to/UIUCTex --ablation

    python experiments/train_uiuc.py --data_root /path/to/UIUCTex \
        --fft_mode logpolar --use_dsp

    python experiments/train_uiuc.py --data_root /path/to/UIUCTex --dsp_only
"""

import argparse
import datetime
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from lpspecnet.models.lpspecnet import TextureClassifier
from torch.utils.data import DataLoader
from lpspecnet.training import (
    aggregate_seed_summaries,
    evaluate,
    plot_ablation_summary,
    plot_confusion_matrix,
    seed_all,
    train_one_epoch,
)
from lpspecnet.data.uiuc import (
    UIUCDataset,
    discover_uiuc,
    precompute_dsp_cache,
    stratified_split,
)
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
    items,
    class_names,
    fft_mode,
    use_cnn,
    use_dsp,
    dsp_cache,
    n_splits,
    n_train,
    epochs,
    batch_size,
    lr,
    fft_size,
    device,
    num_workers,
    augment,
    plot_dir,
    circular=False,
    circular_r=False,
    fusion="concat",
    blurpool=False,
    blurpool_stem=False,
    theta_roll_aug=False,
    window=False,
    tta=0,
    seed=0,
    n_val=5,
    kernel_size=3,
    aug_rotate=True,
    dsp_groups=None,
    save_ckpt=False,
):
    """Train one configuration across seeded splits with validation selection."""
    eff_circular = (fft_mode == "logpolar") and circular
    eff_circular_r = (fft_mode == "logpolar") and circular_r
    eff_fusion = fusion if (use_cnn and use_dsp) else "concat"
    config_name = _config_name(fft_mode, use_cnn, use_dsp, eff_circular, eff_circular_r,
                               eff_fusion, blurpool, blurpool_stem,
                               theta_roll_aug and aug_rotate,
                               window, tta, kernel_size)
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

    for split_seed in range(n_splits):
        seed_all(seed + split_seed)  # reproducible init/shuffle/aug per split
        train_items, test_items = stratified_split(items, n_train, split_seed)
        # Reserve validation images from the training pool.
        fit_items, val_items = stratified_split(train_items, n_train - n_val, split_seed + 1000)

        train_ds = UIUCDataset(
            fit_items,
            fft_mode,
            use_dsp,
            dsp_cache,
            fft_size=fft_size,
            augment=augment,
            compute_spectrum=use_cnn,
            theta_roll_aug=theta_roll_aug,
            window=window,
            aug_rotate=aug_rotate,
            dsp_groups=dsp_groups,
        )
        val_ds = UIUCDataset(
            val_items,
            fft_mode,
            use_dsp,
            dsp_cache,
            fft_size=fft_size,
            augment=False,
            compute_spectrum=use_cnn,
            window=window,
            dsp_groups=dsp_groups,
        )
        test_ds = UIUCDataset(
            test_items,
            fft_mode,
            use_dsp,
            dsp_cache,
            fft_size=fft_size,
            augment=False,
            compute_spectrum=use_cnn,
            window=window,
            dsp_groups=dsp_groups,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,  # a size-1 tail batch breaks BatchNorm in train mode
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
        )

        model = TextureClassifier(
                    num_classes=len(class_names),
                    in_channels=1,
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
        eval_interval = 5
        for epoch in range(1, epochs + 1):
            train_one_epoch(model, train_loader, criterion, optimizer, device)
            scheduler.step()
            if epoch % eval_interval == 0 or epoch == epochs:
                _, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Evaluate the validation-selected checkpoint.
        if best_state is not None:
            model.load_state_dict(best_state)
        _, test_acc, preds, labels = evaluate(model, test_loader, criterion, device, tta=tta)
        if test_acc > best_overall:
            best_overall = test_acc
            best_preds, best_labels = preds, labels

        split_accs.append(test_acc)
        print(f"  split {split_seed}: acc={test_acc:.4f} (best_val={best_val_acc:.4f})")

        # Optionally save the selected weights.
        if save_ckpt:
            state = best_state if best_state is not None else {
                k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save({
                "state_dict": state,
                "config": config_name,
                "seed": seed,
                "split": split_seed,
                "best_val_acc": float(best_val_acc),
                "test_acc": float(test_acc),
                "selected": "val" if best_state is not None else "final",
                "fft_mode": fft_mode, "use_cnn": use_cnn, "use_dsp": use_dsp,
                "theta_roll_aug": theta_roll_aug,
                "aug_mode": ("full" if (augment and aug_rotate)
                             else (("rollonly" if (theta_roll_aug and fft_mode == "logpolar")
                                    else "norot") if augment else "none")),
                "dsp_groups": dsp_groups,
            }, plot_dir / f"ckpt_{config_name}_seed{seed}_split{split_seed}.pt")
            print(f"  saved checkpoint -> {plot_dir}/ckpt_{config_name}_seed{seed}_split{split_seed}.pt")

    mean_acc = float(np.mean(split_accs))
    std_acc = float(np.std(split_accs))
    print(
        f"{config_name} => {mean_acc:.4f} +/- {std_acc:.4f}  (over {n_splits} splits)"
    )

    if best_preds is not None:
        plot_confusion_matrix(
            best_preds, best_labels, class_names, config_name, "uiuc", plot_dir
        )

    return {
        "config": config_name,
        "fft_mode": fft_mode,
        "use_cnn": use_cnn,
        "use_dsp": use_dsp,
        "circular": eff_circular,
        "circular_r": eff_circular_r,
        "fusion": eff_fusion,
        "aug_mode": ("full" if (augment and aug_rotate)
                     else (("rollonly" if (theta_roll_aug and fft_mode == "logpolar")
                            else "norot") if augment else "none")),
        "dsp_groups": dsp_groups,
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "split_accuracies": [float(a) for a in split_accs],
    }


def main():
    parser = argparse.ArgumentParser(description="UIUCTex Texture Classification")
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Merged UIUC root (25 class folders)",
    )
    parser.add_argument(
        "--fft_mode", type=str, default="cartesian", choices=["cartesian", "logpolar"]
    )
    parser.add_argument("--use_dsp", action="store_true", help="Include DSP features")
    parser.add_argument(
        "--dsp_only", action="store_true", help="DSP branch only (no CNN/FFT)"
    )
    parser.add_argument(
        "--ablation", action="store_true", help="Run the full 5-config ablation"
    )
    parser.add_argument(
        "--n_splits", type=int, default=10, help="Number of random splits to average"
    )
    parser.add_argument(
        "--n_train", type=int, default=20, help="Train images per class (rest are test)"
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--fft_size", type=int, default=200)
    parser.add_argument("--img_size", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--no_augment", action="store_true", help="Disable train-time augmentation"
    )
    parser.add_argument(
        "--aug_mode", type=str, default="full", choices=["full", "norot", "none"],
        help="Train-time augmentation arm (rotation-aug ablation): full = "
             "flips+rotation+brightness (+theta-roll if flagged); "
             "norot = flips+brightness only (no image rotation, no theta-roll); "
             "none = no augmentation (same as legacy --no_augment)."
    )
    parser.add_argument(
        "--dsp_groups", type=str, default=None,
        help="Comma-separated subset of radial,angular,global: select feature "
             "groups from the 46-d spectral-stats vector (Table I group ablation). "
             "Default None = all 46."
    )
    parser.add_argument(
        "--save_ckpt", action="store_true",
        help="Save the val-selected model weights of every split as "
             "ckpt_<config>_split<X>.pt in the plot dir."
    )
    parser.add_argument(
        "--circular",
        action="store_true",
        help="Circular padding along theta (applied to log-polar only)",
    )
    parser.add_argument(
        "--circular_r",
        action="store_true",
        help="Circular padding along log-r instead (exploratory; log-polar only)",
    )
    parser.add_argument(
        "--fusion", type=str, default="concat", choices=["concat", "gated"],
        help="Branch fusion for single runs: concat or gated (GMU)",
    )
    parser.add_argument(
        "--with_gated", action="store_true",
        help="Ablation only: also run gated-fusion variants of the dsp configs",
    )
    parser.add_argument(
        "--with_circular", action="store_true",
        help="Ablation only: also run circular-padding variants of the logpolar configs",
    )
    parser.add_argument("--blurpool", action="store_true",
                        help="Anti-aliased downsampling (BlurPool Tri-3, circular-theta/reflect-r)")
    parser.add_argument("--blurpool_stem", action="store_true",
                        help="Also anti-alias the 5x5 stem (A/B this)")
    parser.add_argument("--theta_roll_aug", action="store_true",
                        help="Exact rotation augmentation via circular theta-rolls (logpolar only)")
    parser.add_argument("--window", action="store_true",
                        help="Hann window + mean removal before the FFT")
    parser.add_argument("--tta", type=int, default=0,
                        help="Theta-roll TTA: average softmax over N evenly spaced angular rolls")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    parser.add_argument("--kernel_size", type=int, default=3,
                        help="Conv kernel size for the CNN blocks (odd; stem stays 5x5, "
                             "BlurPool Tri-3 unchanged). !=3 appends _k<n> to the config.")
    parser.add_argument("--n_seeds", type=int, default=1,
                        help="Repeat the full protocol (n_splits per seed) with this many "
                             "base seeds (seed, seed+1000, ...) and aggregate: guards "
                             "against seed-dependent conclusions. 1 = previous behavior.")
    parser.add_argument("--n_val", type=int, default=5,
                        help="Validation images per class held out from the train pool")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    class_names, items = discover_uiuc(args.data_root)
    per_class = Counter(l for _, l in items)
    print(
        f"Discovered {len(class_names)} classes, {len(items)} images "
        f"(per class: min={min(per_class.values())}, max={max(per_class.values())})"
    )

    if args.n_train >= min(per_class.values()):
        raise SystemExit(
            f"--n_train={args.n_train} leaves no test images for the smallest class "
            f"({min(per_class.values())} imgs). Lower --n_train."
        )
    if args.n_val >= args.n_train:
        raise SystemExit(
            f"--n_val={args.n_val} must be smaller than --n_train={args.n_train}."
        )

    # Preserve the legacy --no_augment alias.
    if args.no_augment and args.aug_mode == "full":
        args.aug_mode = "none"
    augment = args.aug_mode != "none"
    aug_rotate = args.aug_mode == "full"
    dsp_groups = args.dsp_groups.split(",") if args.dsp_groups else None

    # Build one statistics cache when needed.
    need_dsp = args.ablation or args.use_dsp or args.dsp_only
    dsp_cache = precompute_dsp_cache(items, args.img_size) if need_dsp else None
    if dsp_cache:
        print(
            f"  Precomputed DSP for {len(dsp_cache)} images "
            f"({len(next(iter(dsp_cache.values())))}-dim)"
        )

    tag = (
        "ablation" if args.ablation else ("dsponly" if args.dsp_only else args.fft_mode)
    )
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
        tag += ("_roll" if (args.theta_roll_aug and args.aug_mode == "full") else "") + ("_win" if args.window else "")
        tag += (f"_tta{args.tta}" if args.tta > 0 else "")
        tag += (f"_k{args.kernel_size}" if args.kernel_size != 3 else "")
        if args.aug_mode == "none":
            tag += "_noaug"
        elif args.aug_mode == "norot" and args.theta_roll_aug:
            tag += "_rollonly"
        elif args.aug_mode == "norot":
            tag += "_norot"
        tag += (f"_feats-{'+'.join(dsp_groups)}" if dsp_groups else "")
    plot_dir = Path("plots") / f"uiuc_{tag}_{args.epochs}ep"
    plot_dir.mkdir(parents=True, exist_ok=True)
    _init_run_info(args)
    _stamp_run_info(plot_dir)

    common = dict(
        items=items,
        class_names=class_names,
        dsp_cache=dsp_cache,
        n_splits=args.n_splits,
        n_train=args.n_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        fft_size=args.fft_size,
        device=device,
        num_workers=args.num_workers,
        augment=augment,
        plot_dir=plot_dir,
        blurpool=args.blurpool,
        blurpool_stem=args.blurpool_stem,
        theta_roll_aug=args.theta_roll_aug,
        window=args.window,
        tta=args.tta,
        seed=args.seed,
        n_val=args.n_val,
        kernel_size=args.kernel_size,
        aug_rotate=aug_rotate,
        dsp_groups=dsp_groups,
        save_ckpt=args.save_ckpt,
    )

    if args.ablation:
        # (fft_mode, use_cnn, use_dsp, circular, fusion)
        configs = [
            ("cartesian", True, False, False, "concat"),
            ("cartesian", True, True, False, "concat"),
            ("logpolar", True, False, False, "concat"),
            ("logpolar", True, True, False, "concat"),
            ("none", False, True, False, "concat"),  # DSP-only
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

        print("\n" + "=" * 60)
        print("UIUC ABLATION SUMMARY")
        print("=" * 60)
        print(f"{'Config':<20}{'Mean':>10}{'Std':>10}")
        for r in all_results:
            print(
                f"{r['config']:<20}{r['mean_accuracy'] * 100:>9.1f}%{r['std_accuracy'] * 100:>9.1f}%"
            )

        with open(plot_dir / "results_uiuc.json", "w") as f:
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
            rec = aggregate_seed_summaries(seed_summaries) if len(seed_summaries) > 1 else seed_summaries[0]
            with open(plot_dir / "results_uiuc.json", "w") as f:
                json.dump([rec], f, indent=2)
            print(f"  [checkpoint] seed {seed_i + 1}/{args.n_seeds} done -> results_uiuc.json", flush=True)
        rec = aggregate_seed_summaries(seed_summaries) if args.n_seeds > 1 else seed_summaries[0]
        with open(plot_dir / "results_uiuc.json", "w") as f:
            json.dump([rec], f, indent=2)
        if args.n_seeds > 1:
            print(f"\n{rec['config']} => {rec['mean_accuracy']:.4f} +/- {rec['std_accuracy']:.4f}"
                  f"  (grand: {args.n_seeds} seeds x {args.n_splits} splits)")
            print(f"  per-seed means: {[round(m, 4) for m in rec['per_seed_means']]}"
                  f"  (seed-mean std: {rec['seed_mean_std']:.4f})")
        print(f"\nSaved results to {plot_dir}")


if __name__ == "__main__":
    main()
