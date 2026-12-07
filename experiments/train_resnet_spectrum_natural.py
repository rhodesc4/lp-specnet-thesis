"""Train from-scratch image-model baselines on log-polar spectra.

The script follows the KTH-TIPS2, UIUCTex, and DTD split protocols and uses the
same preprocessing and augmentation paths as LP-SpecNet. It has no DSP branch.

Usage:
    python experiments/train_resnet_spectrum_natural.py --dataset kth \
        --data_root /path/to/KTH-TIPS2-b --model resnet18 --n_seeds 5

    python experiments/train_resnet_spectrum_natural.py --dataset uiuc \
        --data_root /path/to/UIUCTex --model blurpool_resnet18 --n_seeds 5
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lpspecnet.training import seed_all


# Model
def build_model(name, num_classes):
    """Build a from-scratch ResNet with a one-channel input stem."""
    if name == "resnet50":
        from torchvision.models import resnet50
        m = resnet50(weights=None)
        m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "resnet18":
        from torchvision.models import resnet18
        m = resnet18(weights=None)
        m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name.startswith("blurpool_"):
        try:
            import antialiased_cnns
        except ImportError as e:
            raise SystemExit(
                "antialiased_cnns not installed. On the LOGIN node:\n"
                "  conda activate texture_cnn && pip install antialiased-cnns"
            ) from e
        base = name.replace("blurpool_", "")
        m = getattr(antialiased_cnns, base)(pretrained=False, filter_size=3)
        m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "mobilenet_v2":
        from torchvision.models import mobilenet_v2
        m = mobilenet_v2(weights=None)
        m.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2,
                                     padding=1, bias=False)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == "shufflenet_v2":
        from torchvision.models import shufflenet_v2_x1_0
        m = shufflenet_v2_x1_0(weights=None)
        m.conv1[0] = nn.Conv2d(1, 24, kernel_size=3, stride=2,
                               padding=1, bias=False)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "squeezenet":
        from torchvision.models import squeezenet1_1
        m = squeezenet1_1(weights=None)
        m.features[0] = nn.Conv2d(1, 64, kernel_size=3, stride=2)
        m.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=1)
        m.num_classes = num_classes
    elif name == "efficientnet_b0":
        from torchvision.models import efficientnet_b0
        m = efficientnet_b0(weights=None)
        m.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2,
                                     padding=1, bias=False)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == "ghostnet":
        try:
            import timm
        except ImportError as e:
            raise SystemExit(
                "timm not installed (needed for ghostnet). On the LOGIN node:\n"
                "  conda activate texture_cnn && pip install timm"
            ) from e
        m = timm.create_model("ghostnet_100", pretrained=False, in_chans=1,
                              num_classes=num_classes)
    else:
        raise ValueError(name)
    return m


# Evaluation
@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    corr, tot = 0, 0
    for batch in loader:
        out = model(batch["spectrum"].to(device))
        corr += int((out.argmax(1).cpu() == batch["label"]).sum())
        tot += len(batch["label"])
    return corr / max(tot, 1)


# Training
def fit_one(args, seed, train_ds, val_ds, test_ds, n_classes, device, tag):
    seed_all(seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, num_workers=args.num_workers,
                              pin_memory=(device == "cuda"))
    val_loader = None if val_ds is None else DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers,
                             pin_memory=(device == "cuda"))

    model = build_model(args.model, n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=opt,
                                                       T_max=args.epochs)
    lossf = nn.CrossEntropyLoss()

    best_val, best_state = 0.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, corr, running = 0, 0, 0.0
        for batch in train_loader:
            xb = batch["spectrum"].to(device)
            yb = batch["label"].to(device)
            opt.zero_grad()
            out = model(xb)
            loss = lossf(out, yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(yb)
            corr += int((out.argmax(1) == yb).sum())
            tot += len(yb)
        sched.step()
        va = accuracy(model, val_loader, device) if val_loader is not None else 0.0
        if val_loader is not None and va > best_val:
            best_val = va
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"    [{tag}] epoch {epoch:3d}/{args.epochs}  "
                  f"loss {running/tot:.4f}  train_acc={corr/tot:.3f}  "
                  f"val_acc={va:.3f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    ta = corr / tot  # Final-epoch training accuracy.
    te = accuracy(model, test_loader, device)
    print(f"    [{tag}] test acc: {100*te:.2f}%  (best_val={100*best_val:.2f}%, "
          f"final train_acc={100*ta:.2f}%)", flush=True)
    if args.save_ckpt:
        cfg = f"{args.model}_spectrum" + ("_norot" if args.aug_mode != "full" else "")
        cpath = args.save_dir / f"ckpt_{cfg}_{tag.replace('/', '_')}.pt"
        torch.save({
            "state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
            "model": args.model,
            "dataset": args.dataset,
            "config": cfg,
            "seed": seed,
            "test_acc": float(te),
            "best_val_acc": float(best_val),
            "selected": "best_val" if val_loader is not None else "final",
            "aug_mode": args.aug_mode,
            "mode": "logpolar_spectrum",
            "from_scratch": True,
        }, cpath)
        print(f"    [{tag}] saved checkpoint -> {cpath}", flush=True)
    return {"seed": seed, "test_acc": te, "best_val": best_val,
            "train_acc_final": ta}


# Dataset drivers
def run_kth(args, device):
    from lpspecnet.data.kth import SAMPLES, KTHTIPS2Dataset, get_fold_splits

    all_runs, t0 = [], time.time()
    for seed_i in range(args.n_seeds):
        seed = args.seed + seed_i
        for fold_i, test_sample in enumerate(SAMPLES):
            train_samples, test_samples = get_fold_splits(test_sample)
            fit_samples, val_samples = train_samples[:-1], [train_samples[-1]]
            tag = f"seed{seed}/fold{test_sample}"
            print(f"\n--- KTH fold: test on sample {test_sample} "
                  f"(fit {fit_samples}, val {val_samples}) ---", flush=True)
            mk = lambda samples, aug: KTHTIPS2Dataset(
                root=args.data_root, samples=samples, fft_mode="logpolar",
                use_dsp=False, fft_size=args.fft_size, augment=aug,
                aug_rotate=args.aug_mode == "full",
                compute_spectrum=True, window=args.window)
            train_ds = mk(fit_samples, True)
            val_ds = mk(val_samples, False)
            test_ds = mk(test_samples, False)
            r = fit_one(args, seed + fold_i, train_ds, val_ds, test_ds,
                        train_ds.num_classes, device, tag)
            r["fold"] = test_sample
            all_runs.append(r)
        print(f"  [checkpoint] seed {seed_i + 1}/{args.n_seeds} done", flush=True)
    return all_runs, t0


def run_uiuc(args, device):
    from lpspecnet.data.uiuc import discover_uiuc, stratified_split, UIUCDataset

    class_names, items = discover_uiuc(args.data_root)
    print(f"UIUCTex (SPECTRUM mode, from-scratch {args.model}): "
          f"{len(items)} images, {len(class_names)} classes, "
          f"{args.n_splits} splits x {args.n_seeds} seeds", flush=True)

    all_runs, t0 = [], time.time()
    for seed_i in range(args.n_seeds):
        seed = args.seed + seed_i
        for split_seed in range(args.n_splits):
            tag = f"seed{seed}/split{split_seed}"
            train_items, test_items = stratified_split(items, args.n_train,
                                                       split_seed)
            fit_items, val_items = stratified_split(
                train_items, args.n_train - args.n_val, split_seed + 1000)
            mk = lambda it, aug: UIUCDataset(
                it, "logpolar", False, None, fft_size=args.fft_size,
                augment=aug, aug_rotate=args.aug_mode == "full",
                compute_spectrum=True, window=args.window)
            train_ds = mk(fit_items, True)
            val_ds = mk(val_items, False)
            test_ds = mk(test_items, False)
            r = fit_one(args, seed + split_seed, train_ds, val_ds, test_ds,
                        len(class_names), device, tag)
            r["split"] = split_seed
            all_runs.append(r)
        print(f"  [checkpoint] seed {seed_i + 1}/{args.n_seeds} done", flush=True)
    return all_runs, t0


def run_dtd(args, device):
    from lpspecnet.data.dtd import load_dtd_split
    from lpspecnet.data.uiuc import UIUCDataset

    all_runs, t0 = [], time.time()
    for split in range(1, args.n_splits + 1):
        class_names, train_items, test_items = load_dtd_split(
            args.data_root, split, use_val_in_train=True)
        tag = f"split{split}"
        print(f"\n--- DTD split {split}: train+val {len(train_items)}, "
              f"test {len(test_items)}, {len(class_names)} classes ---",
              flush=True)
        mk = lambda it, aug: UIUCDataset(
            it, "logpolar", False, None, fft_size=args.fft_size,
            augment=aug, aug_rotate=args.aug_mode == "full",
            compute_spectrum=True, window=args.window)
        train_ds = mk(train_items, True)
        test_ds = mk(test_items, False)
        r = fit_one(args, args.seed + split, train_ds, None, test_ds,
                    len(class_names), device, tag)
        r["split"] = split
        all_runs.append(r)
    return all_runs, t0


# CLI
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["kth", "uiuc", "dtd"])
    p.add_argument("--data_root", required=True)
    p.add_argument("--model", default="resnet18",
                   choices=["resnet18", "resnet50",
                            "blurpool_resnet18", "blurpool_resnet50",
                            "mobilenet_v2", "shufflenet_v2", "squeezenet",
                            "efficientnet_b0", "ghostnet"])
    p.add_argument("--n_seeds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_splits", type=int, default=10, help="UIUC only")
    p.add_argument("--n_train", type=int, default=20, help="UIUC only")
    p.add_argument("--n_val", type=int, default=5, help="UIUC only")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--fft_size", type=int, default=200)
    p.add_argument("--window", action="store_true")
    p.add_argument("--aug_mode", default="full", choices=["full", "norot"],
                   help="full = flips/rotation/brightness (original); "
                        "norot = flips/brightness only (new default regime)")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--save_ckpt", action="store_true",
                   help="Save one checkpoint per fit")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = f"{args.model}_spectrum" + ("_norot" if args.aug_mode != "full" else "")
    out_dir = Path(args.out_dir) if args.out_dir else \
        Path("plots") / f"{args.dataset}_{tag}_{args.epochs}ep"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.save_dir = out_dir

    print(f"{args.dataset.upper()} spectrum baseline: model={args.model} "
          f"seeds={args.n_seeds} epochs={args.epochs} device={device} "
          f"aug_mode={args.aug_mode}", flush=True)

    if args.dataset == "kth":
        all_runs, t0 = run_kth(args, device)
    elif args.dataset == "dtd":
        all_runs, t0 = run_dtd(args, device)
    else:
        all_runs, t0 = run_uiuc(args, device)

    accs = [r["test_acc"] for r in all_runs]
    tr_accs = [r["train_acc_final"] for r in all_runs]
    summary = {
        "dataset": args.dataset, "model": args.model,
        "mode": "logpolar_spectrum", "from_scratch": True,
        "protocol": ("kth 4-fold LOSO x seeds" if args.dataset == "kth"
                     else (f"dtd {args.n_splits} official splits, "
                           "train+val folded in" if args.dataset == "dtd"
                           else f"uiuc {args.n_splits} splits x seeds")),
        "n_fits": len(all_runs), "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.batch_size, "fft_size": args.fft_size,
        "window": args.window, "augment": True, "aug_mode": args.aug_mode,
        "selection": ("final-epoch (val folded into train)"
                      if args.dataset == "dtd" else "best-val checkpoint"),
        "test_acc_mean": float(np.mean(accs)),
        "test_acc_std": float(np.std(accs)),
        "train_acc_final_mean": float(np.mean(tr_accs)),
        "train_acc_final_std": float(np.std(tr_accs)),
        "runs": all_runs, "walltime_s": time.time() - t0,
    }
    if args.dataset == "kth":
        folds = {}
        for r in all_runs:
            folds.setdefault(r["fold"], []).append(r["test_acc"])
        summary["per_fold_mean"] = {k: float(np.mean(v))
                                    for k, v in sorted(folds.items())}

    jpath = out_dir / f"results_{tag}.json"
    jpath.write_text(json.dumps(summary, indent=2))
    print(f"Saved results: {jpath}", flush=True)

    # Per-fit accuracy plot
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.bar(range(len(accs)), [100 * a for a in accs], color="#4878a8")
    ax.axhline(100 * float(np.mean(accs)), color="#c0563c", ls="--", lw=1.2,
               label=f"mean {100*np.mean(accs):.1f}%")
    ax.set_ylabel("test accuracy (%)")
    ax.set_xlabel("fit index (seed x fold/split)")
    ax.set_title(f"{args.dataset.upper()} — {tag} (log-polar spectra, from scratch)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    ppath = out_dir / f"per_fit_accs_{tag}.png"
    fig.savefig(ppath, dpi=200)
    print(f"Saved bar chart: {ppath}", flush=True)

    print(f"\n== {args.dataset}/{tag}: test {100*np.mean(accs):.2f} +/- "
          f"{100*np.std(accs):.2f}% over {len(accs)} fits | "
          f"train(final) {100*np.mean(tr_accs):.2f}% | "
          f"walltime {time.time() - t0:.0f}s ==", flush=True)


if __name__ == "__main__":
    main()
