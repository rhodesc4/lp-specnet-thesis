"""Evaluate raw-image ResNet-50 baselines on Outex TC10.

The official protocol trains on 0-degree images and evaluates the native test
angles plus a dense image-space rotation sweep. Rotation augmentation is off by
default. The sweep uses the 0-degree training images because the test split has
no 0-degree examples.

Usage:
    python experiments/train_resnet_outex.py --data_root /path/to/Outex_TC_00010 \
        --model resnet50 \
        --n_seeds 5 --epochs 30 --num_workers 8

    python experiments/train_resnet_outex.py --data_root /path/to/Outex_TC_00010 \
        --model blurpool_resnet50 \
        --n_seeds 5 --epochs 30 --num_workers 8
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lpspecnet.data.outex import load_outex
from lpspecnet.data.uiuc import load_gray_square
from lpspecnet.training import seed_all

IMG_NATIVE = 128   # Outex "-r" grayscale rasters are 128x128
IMG_NET = 224      # ResNet input
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# Data
class RawImageSet(Dataset):
    """Preloads Outex images as float32 (N, 128, 128) in [0, 1]; serves
    ImageNet-ready tensors (3, 224, 224). Raw images, no FFT anywhere."""

    def __init__(self, items, augment=False):
        self.imgs = np.stack(
            [load_gray_square(p, IMG_NATIVE) for p, _ in items]
        ).astype(np.float32) / 255.0
        self.labels = np.array([l for _, l in items], dtype=np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    @staticmethod
    def _to_net(arr):
        x = torch.from_numpy(arr)[None, None]                    # (1,1,128,128)
        x = F.interpolate(x, size=(IMG_NET, IMG_NET),
                          mode="bilinear", align_corners=False)
        x = x.repeat(1, 3, 1, 1)                                 # gray -> RGB
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x[0]

    def __getitem__(self, i):
        arr = self.imgs[i]
        if self.augment:
            # Mild geometric jitter without rotation.
            x = torch.from_numpy(arr)[None]
            top = np.random.randint(0, 33)                       # crop <= 25%
            left = np.random.randint(0, 33)
            size = 128 - np.random.randint(0, 33)
            x = x[:, top:top + size, left:left + size]
            if np.random.rand() < 0.5:
                x = torch.flip(x, dims=[2])
            arr = x.numpy()
        return self._to_net(arr), int(self.labels[i])


# Model
def build_model(name, num_classes, scratch=False):
    """Build an ImageNet-pretrained or from-scratch raw-image backbone."""
    if name.startswith("blurpool_"):
        try:
            import antialiased_cnns
        except ImportError as e:
            raise SystemExit(
                "antialiased_cnns not installed. On the LOGIN node:\n"
                "  conda activate texture_cnn\n"
                "  pip install antialiased-cnns   # PyPI; or:\n"
                "  pip install git+https://github.com/adobe/antialiased-cnns.git"
            ) from e
        base = name.replace("blurpool_", "")
        m = getattr(antialiased_cnns, base)(pretrained=not scratch, filter_size=3)
    else:
        import torchvision.models as tvm
        ctor = getattr(tvm, name)                     # resnet50 / resnet18
        if scratch:
            m = ctor(weights=None)
        else:
            try:  # modern torchvision API (enum weights)
                from torchvision.models import ResNet50_Weights, ResNet18_Weights
                wmap = {"resnet50": ResNet50_Weights.IMAGENET1K_V1,
                        "resnet18": ResNet18_Weights.IMAGENET1K_V1}
                m = ctor(weights=wmap[name])
            except Exception:  # older torchvision
                m = ctor(pretrained=True)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


# Evaluation
@torch.no_grad()
def predict(model, x, device, bs=128):
    model.eval()
    preds = []
    for i in range(0, len(x), bs):
        preds.append(model(x[i:i + bs].to(device)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def evaluate_angles(model, ds, angles, device):
    """Overall accuracy + per-angle breakdown on the native test split."""
    x = torch.stack([ds._to_net(ds.imgs[i]) for i in range(len(ds))])
    preds = predict(model, x, device)
    labels = ds.labels
    overall = float((preds == labels).mean())
    per_angle = {}
    angles = np.asarray(angles)
    for a in sorted(set(angles.tolist())):
        m = angles == a
        per_angle[int(a)] = float((preds[m] == labels[m]).mean())
    return overall, per_angle


def image_sweep(model, items0, device, max_deg=180, step=1, bs=128):
    """Run an image-space rotation sweep on the 0-degree images."""
    model.eval()
    imgs = [load_gray_square(p, IMG_NATIVE) / 255.0 for p, _ in items0]
    labels = np.array([l for _, l in items0], dtype=np.int64)
    center = (IMG_NATIVE / 2.0, IMG_NATIVE / 2.0)
    curve, degs = [], []
    for ang in range(0, max_deg + 1, step):
        if ang == 0:
            rotated = imgs
        else:
            M = cv2.getRotationMatrix2D(center, float(ang), 1.0)
            rotated = [cv2.warpAffine(im, M, (IMG_NATIVE, IMG_NATIVE),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REFLECT_101)
                       for im in imgs]
        x = torch.stack([RawImageSet._to_net(im.astype(np.float32))
                         for im in rotated])
        preds = predict(model, x, device, bs=bs)
        curve.append(float((preds == labels).mean()))
        degs.append(ang)
    return degs, curve


# Training
def run_one_seed(args, seed, train_items, test_items, test_angles, n_classes, device):
    seed_all(seed)
    train_ds = RawImageSet(train_items, augment=args.aug)
    test_ds = RawImageSet(test_items, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, num_workers=args.num_workers,
                              pin_memory=(device == "cuda"))
    model = build_model(args.model, n_classes, scratch=args.scratch).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                          weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=opt, T_max=args.epochs)
    lossf = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, corr, running = 0, 0, 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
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

    overall, per_angle = evaluate_angles(model, test_ds, test_angles, device)
    print(f"    native test acc: {100*overall:.2f}%  "
          f"(per angle: " + " ".join(f"{a}d={100*v:.1f}" for a, v in per_angle.items())
          + ")", flush=True)

    items0 = list(train_items)  # official split has no 0-deg TEST images
    print("    [sweep] using 0-deg TRAIN images (in-sample at 0 deg -- "
          "levels optimistic, shape is the signal)", flush=True)
    degs, curve = image_sweep(model, items0, device,
                              max_deg=args.sweep_max_deg, step=args.sweep_step)
    print(f"    sweep: 0d={100*curve[0]:.2f}%  min={100*min(curve):.2f}% "
          f"@ {degs[int(np.argmin(curve))]}d  "
          f"180d={100*curve[-1]:.2f}%", flush=True)
    return {"seed": seed, "test_acc": overall, "per_angle": per_angle,
            "sweep_degs": degs, "sweep_curve": curve}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", required=True)
    p.add_argument("--model", default="resnet50",
                   choices=["resnet50", "resnet18",
                            "blurpool_resnet50", "blurpool_resnet18"])
    p.add_argument("--scratch", action="store_true",
                   help="Train from random init instead of ImageNet weights "
                        "(for the from-scratch 2x2 grid vs the spectrum runs)")
    p.add_argument("--n_seeds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--aug", action="store_true",
                   help="Enable mild crop/flip jitter (OFF = protocol default; "
                        "never adds rotation)")
    p.add_argument("--sweep_max_deg", type=int, default=180)
    p.add_argument("--sweep_step", type=int, default=1)
    p.add_argument("--out_dir", default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    class_names, train_items, test_items, test_angles = load_outex(args.data_root)
    n_classes = len(class_names)
    print(f"Outex TC10: {len(train_items)} train (0 deg) / "
          f"{len(test_items)} test ({len(set(test_angles))} angles), "
          f"{n_classes} classes, device={device}", flush=True)

    tag = args.model + ("_scratch" if args.scratch else "") + ("_aug" if args.aug else "")
    out_dir = Path(args.out_dir) if args.out_dir else \
        Path("plots") / f"outex_{tag}_{args.epochs}ep"
    out_dir.mkdir(parents=True, exist_ok=True)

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
        "model": args.model, "from_scratch": args.scratch, "aug": args.aug,
        "n_seeds": args.n_seeds,
        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
        "test_acc_mean": float(np.mean(accs)),
        "test_acc_std": float(np.std(accs)),
        "sweep_degs": degs,
        "sweep_mean": mean_c.tolist(), "sweep_std": std_c.tolist(),
        "sweep_min_mean": float(mean_c.min()),
        "sweep_min_deg": int(degs[int(mean_c.argmin())]),
        "runs": runs, "walltime_s": time.time() - t0,
    }
    jpath = out_dir / f"results_{tag}.json"
    jpath.write_text(json.dumps(summary, indent=2))
    print(f"Saved results: {jpath}", flush=True)

    # Sweep data
    cpath = out_dir / f"sweep_{tag}.csv"
    with open(cpath, "w") as f:
        f.write("deg,acc_mean,acc_std\n")
        for d, m, s in zip(degs, mean_c, std_c):
            f.write(f"{d},{m:.6f},{s:.6f}\n")

    # Sweep plot
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(degs, mean_c * 100, color="#4C72B0", lw=1.6)
    ax.fill_between(degs, (mean_c - std_c) * 100, (mean_c + std_c) * 100,
                    color="#4C72B0", alpha=0.25, lw=0)
    ax.set_xlabel("rotation angle (deg)")
    ax.set_ylabel("accuracy (%)")
    ax.set_xlim(0, args.sweep_max_deg)
    ax.set_title(f"Outex TC10 — dense angular sweep: {tag} (raw images, no FFT)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    ppath = out_dir / f"angular_sweep_{tag}.png"
    fig.savefig(ppath, dpi=200)
    print(f"Saved sweep plot: {ppath}", flush=True)

    print(f"\n== {tag}: test acc {100*np.mean(accs):.2f} +/- "
          f"{100*np.std(accs):.2f}% | sweep min {100*mean_c.min():.2f}% "
          f"@ {degs[int(mean_c.argmin())]} deg | "
          f"walltime {time.time() - t0:.0f}s ==", flush=True)


if __name__ == "__main__":
    main()
