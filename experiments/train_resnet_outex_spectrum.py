"""Train from-scratch ResNet-50 baselines on Outex log-polar spectra.

Only the input stem is changed for one-channel spectra. The baseline uses no DSP
branch, circular padding, or rotation augmentation. The dense sweep recomputes
the spectrum after each image-space rotation.

Usage:
    python experiments/train_resnet_outex_spectrum.py \
        --data_root /path/to/Outex_TC_00010 \
        --model resnet50 --n_seeds 5 --epochs 50 --num_workers 8

    python experiments/train_resnet_outex_spectrum.py \
        --data_root /path/to/Outex_TC_00010 \
        --model blurpool_resnet50 --n_seeds 5 --epochs 50 --num_workers 8
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lpspecnet.data.outex import load_outex
from lpspecnet.data.uiuc import UIUCDataset, load_gray_square
from lpspecnet.features.logpolar import logpolar_fft
from lpspecnet.training import seed_all


# Model
def build_model(name, num_classes):
    """Build a from-scratch ResNet-50 with a one-channel input stem."""
    if name == "resnet50":
        from torchvision.models import resnet50
        m = resnet50(weights=None)
    elif name == "resnet18":
        from torchvision.models import resnet18
        m = resnet18(weights=None)
    elif name.startswith("blurpool_"):
        try:
            import antialiased_cnns
        except ImportError as e:
            raise SystemExit(
                "antialiased_cnns not installed. On the LOGIN node:\n"
                "  conda activate texture_cnn && pip install antialiased-cnns"
            ) from e
        base = name.replace("blurpool_", "")          # resnet50 / resnet18
        m = getattr(antialiased_cnns, base)(pretrained=False, filter_size=3)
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
    if name in ("resnet18", "resnet50") or name.startswith("blurpool_"):
        m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


# Evaluation
@torch.no_grad()
def evaluate_angles(model, loader, angles, device):
    """Overall accuracy + per-angle breakdown on the native test split.
    loader must have shuffle=False so predictions align with `angles`."""
    model.eval()
    preds, labels = [], []
    for batch in loader:
        out = model(batch["spectrum"].to(device))
        preds.append(out.argmax(1).cpu())
        labels.append(batch["label"])
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    overall = float((preds == labels).mean())
    per_angle = {}
    angles = np.asarray(angles)
    for a in sorted(set(angles.tolist())):
        m = angles == a
        per_angle[int(a)] = float((preds[m] == labels[m]).mean())
    return overall, per_angle


def image_sweep(model, items0, device, fft_size, img_size, window,
                max_deg=180, step=1, bs=64):
    """Rotate 0-degree images and recompute their log-polar spectra."""
    model.eval()
    imgs = [load_gray_square(p, img_size) for p, _ in items0]
    labels = np.array([l for _, l in items0], dtype=np.int64)
    n = len(imgs)
    center = (img_size / 2.0, img_size / 2.0)
    curve, degs = [], []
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
                                      radial_bins=fft_size, window=window)
                         for im in rotated]).astype(np.float32)[:, None]
        x = torch.from_numpy(spec)
        correct = 0
        for i in range(0, n, bs):
            pred = model(x[i:i + bs].to(device)).argmax(1).cpu().numpy()
            correct += int((pred == labels[i:i + bs]).sum())
        curve.append(correct / max(n, 1))
        degs.append(ang)
        if ang % 30 == 0:
            print(f"      sweep {ang:3d} deg: {100*curve[-1]:.2f}%", flush=True)
    return degs, curve


# Training
def run_one_seed(args, seed, train_items, test_items, test_angles, n_classes, device):
    seed_all(seed)
    train_ds = UIUCDataset(train_items, fft_mode="logpolar", use_dsp=False,
                           img_size=args.img_size, fft_size=args.fft_size,
                           augment=False, compute_spectrum=True,
                           window=args.window)
    test_ds = UIUCDataset(test_items, fft_mode="logpolar", use_dsp=False,
                          img_size=args.img_size, fft_size=args.fft_size,
                          augment=False, compute_spectrum=True,
                          window=args.window)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, num_workers=args.num_workers,
                              pin_memory=(device == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers,
                             pin_memory=(device == "cuda"))

    model = build_model(args.model, n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=opt, T_max=args.epochs)
    lossf = nn.CrossEntropyLoss()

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
        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"    epoch {epoch:3d}/{args.epochs}  loss {running/tot:.4f}  "
                  f"train acc {100*corr/tot:.2f}%", flush=True)

    overall, per_angle = evaluate_angles(model, test_loader, test_angles, device)
    print(f"    native test acc: {100*overall:.2f}%  "
          f"(per angle: " + " ".join(f"{a}d={100*v:.1f}" for a, v in per_angle.items())
          + ")", flush=True)

    if args.save_ckpt:
        cfg = f"{args.model}_spectrum"
        cpath = args.save_dir / f"ckpt_{cfg}_seed{seed}.pt"
        torch.save({
            "state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
            "model": args.model,
            "dataset": "outex",
            "config": cfg,
            "seed": seed,
            "test_acc": float(overall),
            "selected": "final",
            "mode": "logpolar_spectrum",
            "from_scratch": True,
        }, cpath)
        print(f"    saved checkpoint -> {cpath}", flush=True)

    items0 = list(train_items)  # official split has no 0-deg TEST images
    print("    [sweep] using 0-deg TRAIN images (in-sample at 0 deg -- "
          "levels optimistic, shape is the signal)", flush=True)
    degs, curve = image_sweep(model, items0, device, args.fft_size,
                              args.img_size, args.window,
                              max_deg=args.sweep_max_deg, step=args.sweep_step)
    print(f"    sweep: 0d={100*curve[0]:.2f}%  min={100*min(curve):.2f}% "
          f"@ {degs[int(np.argmin(curve))]}d  "
          f"90d={100*curve[degs.index(90)]:.2f}%  "
          f"180d={100*curve[-1]:.2f}%", flush=True)
    return {"seed": seed, "test_acc": overall, "per_angle": per_angle,
            "sweep_degs": degs, "sweep_curve": curve}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", required=True)
    p.add_argument("--model", default="resnet50",
                   choices=["resnet50", "resnet18",
                            "blurpool_resnet50", "blurpool_resnet18",
                            "mobilenet_v2", "shufflenet_v2", "squeezenet",
                            "efficientnet_b0", "ghostnet"])
    p.add_argument("--n_seeds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--fft_size", type=int, default=200)
    p.add_argument("--img_size", type=int, default=200)
    p.add_argument("--window", action="store_true",
                   help="Hann-window before FFT (must match your model's runs; "
                        "default off, same as train_outex.py)")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--sweep_max_deg", type=int, default=180)
    p.add_argument("--sweep_step", type=int, default=1)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--save_ckpt", action="store_true",
                   help="Save one final-epoch checkpoint per seed")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    class_names, train_items, test_items, test_angles = load_outex(args.data_root)
    n_classes = len(class_names)
    print(f"Outex TC10 (SPECTRUM mode, from-scratch {args.model}): "
          f"{len(train_items)} train (0 deg) / {len(test_items)} test "
          f"({len(set(test_angles))} angles), {n_classes} classes, "
          f"device={device}", flush=True)

    tag = args.model + "_spectrum"
    out_dir = Path(args.out_dir) if args.out_dir else \
        Path("plots") / f"outex_{tag}_{args.epochs}ep"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.save_dir = out_dir

    runs, t0 = [], time.time()
    for r in range(args.n_seeds):
        seed = args.seed + r
        print(f"  run {r + 1}/{args.n_seeds} (seed={seed})", flush=True)
        runs.append(run_one_seed(args, seed, train_items, test_items,
                                 test_angles, n_classes, device))

    accs = [r["test_acc"] for r in runs]
    degs = runs[0]["sweep_degs"]
    curves = np.stack([r["sweep_curve"] for r in runs])
    mean_c, std_c = curves.mean(0), curves.std(0)
    summary = {
        "model": args.model, "mode": "logpolar_spectrum", "from_scratch": True,
        "n_seeds": args.n_seeds, "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.batch_size, "fft_size": args.fft_size,
        "img_size": args.img_size, "window": args.window,
        "test_acc_mean": float(np.mean(accs)),
        "test_acc_std": float(np.std(accs)),
        "sweep_degs": degs,
        "sweep_mean": mean_c.tolist(), "sweep_std": std_c.tolist(),
        "sweep_min_mean": float(mean_c.min()),
        "sweep_min_deg": int(degs[int(mean_c.argmin())]),
        "sweep_90_mean": float(mean_c[degs.index(90)]),
        "runs": runs, "walltime_s": time.time() - t0,
    }
    jpath = out_dir / f"results_{tag}.json"
    jpath.write_text(json.dumps(summary, indent=2))
    print(f"Saved results: {jpath}", flush=True)

    cpath = out_dir / f"sweep_{tag}.csv"
    with open(cpath, "w") as f:
        f.write("deg,acc_mean,acc_std\n")
        for d, m, s in zip(degs, mean_c, std_c):
            f.write(f"{d},{m:.6f},{s:.6f}\n")

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(degs, mean_c * 100, color="#55A868", lw=1.6)
    ax.fill_between(degs, (mean_c - std_c) * 100, (mean_c + std_c) * 100,
                    color="#55A868", alpha=0.25, lw=0)
    ax.set_xlabel("rotation angle (deg)")
    ax.set_ylabel("accuracy (%)")
    ax.set_xlim(0, args.sweep_max_deg)
    ax.set_title(f"Outex TC10 — dense angular sweep: {tag} "
                 f"(log-polar spectra, from scratch)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    ppath = out_dir / f"angular_sweep_{tag}.png"
    fig.savefig(ppath, dpi=200)
    print(f"Saved sweep plot: {ppath}", flush=True)

    print(f"\n== {tag}: test acc {100*np.mean(accs):.2f} +/- "
          f"{100*np.std(accs):.2f}% | sweep min {100*mean_c.min():.2f}% "
          f"@ {degs[int(mean_c.argmin())]} deg | 90d "
          f"{100*mean_c[degs.index(90)]:.2f}% | "
          f"walltime {time.time() - t0:.0f}s ==", flush=True)


if __name__ == "__main__":
    main()
