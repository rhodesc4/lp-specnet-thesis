"""Train rotation-aware baselines on natural grayscale images.

Models are an E(2)-steerable D8 CNN and RIC-ResNet-18. They operate on natural
images because their equivariance is defined in the spatial domain.

Setup:
    pip install escnn==1.0.11 --no-deps

The compatibility helpers below provide the unused SO(3) import surface and
adapt escnn 1.0.11 to current scikit-learn. Do not install lie_learn or py3nj
for the D8/C8 experiments.

Usage:
    python experiments/train_equivariant_natural.py --dataset outex \
        --data_root /path/to/Outex_TC_00010 --model ric_r18 --n_seeds 10

    python experiments/train_equivariant_natural.py --dataset kth \
        --data_root /path/to/KTH-TIPS2-b --model e2cnn_d8 --e2_width 18 \
        --n_seeds 5
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lpspecnet.training import seed_all


# Natural-image dataset wrappers
class KTHImageDataset:
    def __new__(cls, *a, **k):
        from lpspecnet.data.kth import KTHTIPS2Dataset

        class _KTHImg(KTHTIPS2Dataset):
            def __getitem__(self, idx):
                from lpspecnet.data.kth import augment_image
                path, label = self.items[idx]
                img = self._load_image(path)          # gray float32 0..255
                if self.augment:
                    img = augment_image(img, rotate=self.aug_rotate)
                x = torch.from_numpy(
                    (img / 255.0).astype(np.float32)).unsqueeze(0)
                return {"image": x,
                        "label": torch.tensor(label, dtype=torch.long)}

        k.update(use_dsp=False, compute_spectrum=False)
        return _KTHImg(*a, **k)


class PathImageDataset:
    def __new__(cls, items, *a, **k):
        from lpspecnet.data.uiuc import UIUCDataset, load_gray_square
        from lpspecnet.data.kth import augment_image

        class _PathImg(UIUCDataset):
            def __getitem__(self, idx):
                path, label = self.items[idx]
                img = load_gray_square(path, self.img_size)
                if self.augment:
                    img = augment_image(img, rotate=self.aug_rotate)
                x = torch.from_numpy(
                    (img / 255.0).astype(np.float32)).unsqueeze(0)
                return {"image": x,
                        "label": torch.tensor(label, dtype=torch.long)}

        k.update(use_dsp=False, compute_spectrum=False)
        return _PathImg(items, *a, **k)


# Models
def _ensure_escnn_importable():
    """Provide escnn's unused ``lie_learn`` SO(3) import surface for D8/C8."""
    import importlib.machinery
    import importlib.util
    import sys
    import types

    if "lie_learn" in sys.modules:
        return  # Real package or an earlier stub.
    try:
        if importlib.util.find_spec("lie_learn") is not None:
            return
    except (ValueError, ModuleNotFoundError):
        pass

    def _missing(*a, **k):
        raise RuntimeError(
            "lie_learn stub: an SO(3) function was called. Install lie_learn "
            "properly for SO(3) groups; the D8/C8 models never need it.")

    chain = ["lie_learn", "lie_learn.representations",
             "lie_learn.representations.SO3",
             "lie_learn.representations.SO3.wigner_d"]
    mods = {}
    for name in chain:
        m = types.ModuleType(name)
        m.__path__ = []
        m.__spec__ = importlib.machinery.ModuleSpec(name, loader=None,
                                                    is_package=True)
        mods[name] = m
        sys.modules[name] = m
    mods[chain[-1]].wigner_D_matrix = _missing
    mods[chain[-1]].wigner_d_matrix = _missing
    mods["lie_learn"].representations = mods["lie_learn.representations"]
    mods["lie_learn.representations"].SO3 = mods["lie_learn.representations.SO3"]
    mods["lie_learn.representations.SO3"].wigner_d = mods[chain[-1]]
    # This must run before any escnn import; failed imports leave partial modules.


def _patch_escnn_sklearn_compat():
    """Convert escnn 1.0.11 ``np.matrix`` inputs for current scikit-learn."""
    try:
        import numpy as _np
        import escnn.group._numerical as _num
    except Exception:
        return
    if getattr(_num, "_nlpatch_applied", False):
        return
    _orig_null = _num.null

    def _null_asarray(A, *a, **k):
        if isinstance(A, _np.matrix):
            A = _np.asarray(A)
        return _orig_null(A, *a, **k)

    _num.null = _null_asarray
    _num._nlpatch_applied = True


class E2SteerableCNN(nn.Module):
    """E(2)-steerable grayscale CNN with a group-pooled invariant readout."""

    def __init__(self, num_classes, width=64, N=8, reflections=True):
        super().__init__()
        _ensure_escnn_importable()
        from escnn import gspaces
        from escnn import nn as enn
        _patch_escnn_sklearn_compat()

        self._enn = enn
        self.r2 = (gspaces.flipRot2dOnR2(N) if reflections
                   else gspaces.rot2dOnR2(N))
        self.in_type = enn.FieldType(self.r2, [self.r2.trivial_repr])

        def ft(w):
            return enn.FieldType(self.r2, w * [self.r2.regular_repr])

        ws = [width, width, 2 * width, 2 * width, 4 * width, 4 * width]
        blocks = []
        prev = self.in_type
        for i, w in enumerate(ws):
            t = ft(w)
            blocks += [
                enn.R2Conv(prev, t, kernel_size=5 if i == 0 else 3,
                           padding=2 if i == 0 else 1),
                enn.InnerBatchNorm(t),
                enn.NormNonLinearity(t),
            ]
            if i in (1, 3, 5):
                blocks.append(enn.PointwiseAvgPoolAntialiased2D(
                    t, sigma=0.66, stride=2, padding=0))
            prev = t
        self.blocks = enn.SequentialModule(*blocks)
        self.gpool = enn.GroupPooling(prev)
        self.out_w = ws[-1]
        self.fc = nn.Linear(ws[-1], num_classes)

    def forward(self, x):
        gt = self._enn.GeometricTensor(x, self.in_type)
        out = self.blocks(gt)
        v = self.gpool(out).tensor                 # (B, w, H, W), invariant
        return self.fc(v.mean(dim=(2, 3)))


def build_model(name, num_classes, args):
    if name.startswith("e2cnn"):
        reflections = name != "e2cnn_c8"
        return E2SteerableCNN(num_classes, width=args.e2_width,
                              reflections=reflections)
    if name == "ric_r18":
        from lpspecnet.models.ric_resnet18 import RICResNet18
        return RICResNet18(num_classes=num_classes, in_channels=1,
                           img_size=args.img_size)
    raise ValueError(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# Evaluation
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    corr, tot = 0, 0
    preds_all, labels_all = [], []
    for batch in loader:
        out = model(batch["image"].to(device))
        preds = out.argmax(1).cpu()
        corr += int((preds == batch["label"]).sum())
        tot += len(batch["label"])
        preds_all.append(preds)
        labels_all.append(batch["label"])
    return corr / max(tot, 1), torch.cat(preds_all), torch.cat(labels_all)


# Checkpoint and summary helpers
def ckpt_path_for(args, tag):
    cfg = (f"{args.model}_imgnat"
           + ("_norot" if args.aug_mode != "full" and args.dataset != "outex"
              else ""))
    return args.save_dir / f"ckpt_{cfg}_{tag.replace('/', '_')}.pt"


def _load_ckpt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # older torch: no weights_only kwarg
        return torch.load(path, map_location="cpu")


def try_resume(args, tag):
    """Restore a completed fit from checkpoint metadata when requested."""
    if not (getattr(args, "resume", False) and getattr(args, "save_ckpt", False)):
        return None
    cpath = ckpt_path_for(args, tag)
    if not cpath.exists():
        return None
    ck = _load_ckpt(cpath)
    print(f"    [resume] {tag}: ckpt found (test {100*ck['test_acc']:.2f}%) "
          f"-- skipping fit", flush=True)
    r = {"seed": ck["seed"], "test_acc": ck["test_acc"],
         "best_val": ck.get("best_val_acc", 0.0),
         "train_acc_final": ck.get("train_acc_final"),
         "ckpt_path": str(cpath)}
    if "angle_accuracy" in ck:
        r["angle_accuracy"] = ck["angle_accuracy"]
    return r


def write_summary(args, runs, extra, walltime_s=None, partial=False):
    """Write an incremental or final experiment summary."""
    accs = np.array([r["test_acc"] for r in runs], dtype=np.float64)
    bases = sorted({r["base"] for r in runs})
    per_seed = [float(np.mean([r["test_acc"] for r in runs
                               if r["base"] == b])) for b in bases]
    n_params = args.n_params_printed
    if n_params is None:  # pure-resume run: pull from any checkpoint
        for r in runs:
            if r.get("ckpt_path"):
                n_params = _load_ckpt(r["ckpt_path"]).get("n_params")
                break
    summary = {
        "config": f"{args.model}_imgnat{args.aug_tag}",
        "dataset": args.dataset,
        "model": args.model,
        "mode": "natural_image",
        "from_scratch": True,
        "protocol": PROTO[args.dataset],
        "n_fits": len(runs),
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "img_size": args.img_size,
        "e2_width": args.e2_width if args.model.startswith("e2cnn") else None,
        "aug_mode": None if args.dataset == "outex" else args.aug_mode,
        "selection": "best_val" if args.dataset in ("kth", "uiuc") else "final",
        "test_acc_mean": float(accs.mean()),
        "test_acc_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "per_seed_means": per_seed,
        "seed_mean_std": (float(np.std(per_seed, ddof=1))
                          if len(per_seed) > 1 else 0.0),
        "n_seeds": args.n_seeds,
        "n_params": n_params,
        "runs": runs,
        "walltime_s": walltime_s,
    }
    summary.update(extra)
    out_dir = Path(args.out_dir)
    suffix = "_partial" if partial else ""
    out_path = out_dir / f"results_{args.dataset}_{args.model}_imgnat{args.aug_tag}{suffix}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    return summary, out_path


def fit_one(args, seed, train_ds, val_ds, test_ds, n_classes, device, tag):
    seed_all(seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, drop_last=True,
                              num_workers=args.num_workers,
                              pin_memory=(device == "cuda"))
    val_loader = None if val_ds is None else DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers,
                             pin_memory=(device == "cuda"))

    model = build_model(args.model, n_classes, args).to(device)
    if args.n_params_printed is None:
        args.n_params_printed = count_params(model)
        print(f"[params] {args.model}: {args.n_params_printed/1e6:.4f}M "
              f"({args.n_params_printed})", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.CrossEntropyLoss()

    best_val, best_state = 0.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, corr, running = 0, 0, 0.0
        for batch in train_loader:
            xb = batch["image"].to(device)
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
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"    [{tag}] epoch {epoch:3d}/{args.epochs}  "
                  f"loss {running/max(tot,1):.4f}", flush=True)
        if val_loader is not None:
            va, _, _ = evaluate(model, val_loader, device)
            if va > best_val:
                best_val = va
                best_state = {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    te, preds, labels = evaluate(model, test_loader, device)
    print(f"    [{tag}] test acc: {100*te:.2f}%  (best_val={100*best_val:.2f}%)",
          flush=True)

    train_acc_final = corr / max(tot, 1)
    cpath = None
    if getattr(args, "save_ckpt", False):
        cpath = ckpt_path_for(args, tag)
        torch.save({
            "state_dict": {k: v.cpu().clone()
                           for k, v in model.state_dict().items()},
            "model": args.model, "dataset": args.dataset,
            "config": f"{args.model}_imgnat{args.aug_tag}",
            "seed": seed, "test_acc": float(te), "best_val_acc": float(best_val),
            "selected": "best_val" if val_loader is not None else "final",
            "aug_mode": None if args.dataset == "outex" else args.aug_mode,
            "mode": "natural_image", "from_scratch": True,
            "n_params": int(count_params(model)),
            "train_acc_final": float(train_acc_final),
        }, cpath)
    return {"seed": seed, "test_acc": te, "best_val": best_val,
            "train_acc_final": train_acc_final,
            "ckpt_path": str(cpath) if cpath else None}, preds, labels


# Dataset drivers
def run_kth(args, device):
    from lpspecnet.data.kth import SAMPLES, get_fold_splits

    all_runs, preds_extra = [], {}
    for seed_i in range(args.n_seeds):
        base = args.seed + seed_i
        for fold_i, test_sample in enumerate(SAMPLES):
            train_samples, test_samples = get_fold_splits(test_sample)
            fit_samples, val_samples = train_samples[:-1], [train_samples[-1]]
            tag = f"seed{base}/fold{test_sample}"
            rr = try_resume(args, tag)
            if rr is not None:
                rr["fold"] = test_sample
                rr["base"] = base
                all_runs.append(rr)
                write_summary(args, all_runs, {}, partial=True)
                continue
            print(f"\n--- KTH fold: test on sample {test_sample} "
                  f"(fit {fit_samples}, val {val_samples}) ---", flush=True)
            mk = lambda samples, aug: KTHImageDataset(
                root=args.data_root, samples=samples, img_size=args.img_size,
                augment=aug, aug_rotate=args.aug_mode == "full")
            train_ds = mk(fit_samples, True)
            val_ds = mk(val_samples, False)
            test_ds = mk(test_samples, False)
            r, _, _ = fit_one(args, base + fold_i, train_ds, val_ds, test_ds,
                              train_ds.num_classes, device, tag)
            r["fold"] = test_sample
            r["base"] = base
            all_runs.append(r)
            write_summary(args, all_runs, {}, partial=True)
    return all_runs, preds_extra


def run_uiuc(args, device):
    from lpspecnet.data.uiuc import discover_uiuc, stratified_split

    class_names, items = discover_uiuc(args.data_root)
    print(f"UIUCTex (natural images, from-scratch {args.model}): "
          f"{len(items)} images, {len(class_names)} classes, "
          f"{args.n_splits} splits x {args.n_seeds} seeds", flush=True)
    all_runs, preds_extra = [], {}
    for seed_i in range(args.n_seeds):
        base = args.seed + seed_i
        for split_seed in range(args.n_splits):
            tag = f"seed{base}/split{split_seed}"
            rr = try_resume(args, tag)
            if rr is not None:
                rr["split"] = split_seed
                rr["base"] = base
                all_runs.append(rr)
                write_summary(args, all_runs, {}, partial=True)
                continue
            train_items, test_items = stratified_split(items, args.n_train,
                                                       split_seed)
            fit_items, val_items = stratified_split(
                train_items, args.n_train - args.n_val, split_seed + 1000)
            mk = lambda it, aug: PathImageDataset(
                it, img_size=args.img_size, augment=aug,
                aug_rotate=args.aug_mode == "full")
            r, _, _ = fit_one(args, base + split_seed, mk(fit_items, True),
                              mk(val_items, False), mk(test_items, False),
                              len(class_names), device, tag)
            r["split"] = split_seed
            r["base"] = base
            all_runs.append(r)
            write_summary(args, all_runs, {}, partial=True)
    return all_runs, preds_extra


def run_dtd(args, device):
    from lpspecnet.data.dtd import load_dtd_split

    all_runs, preds_extra = [], {}
    for seed_i in range(args.n_seeds):
        base = args.seed + seed_i * 100
        for split in range(1, args.n_splits + 1):
            class_names, train_items, test_items = load_dtd_split(
                args.data_root, split, use_val_in_train=True)
            tag = f"seed{base}/split{split}"
            rr = try_resume(args, tag)
            if rr is not None:
                rr["split"] = split
                rr["base"] = base
                all_runs.append(rr)
                write_summary(args, all_runs, {}, partial=True)
                continue
            print(f"\n--- DTD split {split} (seed {base}): train+val "
                  f"{len(train_items)}, test {len(test_items)} ---", flush=True)
            mk = lambda it, aug: PathImageDataset(
                it, img_size=args.img_size, augment=aug,
                aug_rotate=args.aug_mode == "full")
            r, _, _ = fit_one(args, base + split, mk(train_items, True), None,
                              mk(test_items, False), len(class_names), device,
                              tag)
            r["split"] = split
            r["base"] = base
            all_runs.append(r)
            write_summary(args, all_runs, {}, partial=True)
    return all_runs, preds_extra


def run_outex(args, device):
    from lpspecnet.data.outex import load_outex

    class_names, train_items, test_items, test_angles = load_outex(
        args.data_root)
    print(f"Outex TC10 (natural images, from-scratch {args.model}): "
          f"{len(train_items)} train (0 deg) / {len(test_items)} test "
          f"(8 angles), {len(class_names)} classes, {args.n_seeds} seeds, "
          f"NO augmentation, final-epoch eval", flush=True)
    all_runs = []
    angle_runs = []
    for run in range(args.n_seeds):
        seed = args.seed + run
        tag = f"seed{seed}"
        rr = try_resume(args, tag)
        if rr is not None:
            rr["base"] = seed
            all_runs.append(rr)
            if "angle_accuracy" in rr:
                angle_runs.append(rr["angle_accuracy"])
            write_summary(args, all_runs, {}, partial=True)
            continue
        mk = lambda it, aug: PathImageDataset(
            it, img_size=args.img_size, augment=False)
        r, preds, labels = fit_one(args, seed, mk(train_items, False), None,
                                   mk(test_items, False), len(class_names),
                                   device, tag)
        # Predictions retain test-item order for per-angle metrics.
        ang = torch.tensor(test_angles)
        acc_by_angle = {}
        for a in sorted(set(test_angles)):
            m = ang == a
            acc_by_angle[str(a)] = float(
                (preds[m] == labels[m]).float().mean())
        r["angle_accuracy"] = acc_by_angle
        r["base"] = seed
        if r.get("ckpt_path"):  # persist the breakdown in the ckpt too
            ck = _load_ckpt(r["ckpt_path"])
            ck["angle_accuracy"] = acc_by_angle
            torch.save(ck, r["ckpt_path"])
        angle_runs.append(acc_by_angle)
        print(f"  [seed {seed}] per-angle: " + "  ".join(
            f"{a}deg={acc_by_angle[a]*100:.0f}%" for a in acc_by_angle),
            flush=True)
        all_runs.append(r)
        write_summary(args, all_runs, {}, partial=True)
    extra = {}
    if angle_runs:
        extra["angle_accuracy_mean"] = {
            a: float(np.mean([ar[a] for ar in angle_runs]))
            for a in angle_runs[0]}
        if len(angle_runs) != len(all_runs):
            print(f"[warn] per-angle accuracy available for "
                  f"{len(angle_runs)}/{len(all_runs)} seeds", flush=True)
    return all_runs, extra

# Parameter scan
NUM_CLASSES = {"kth": 11, "uiuc": 25, "dtd": 47, "outex": 24}


def param_scan(args):
    nc = NUM_CLASSES[args.dataset]
    print(f"Parameter scan (num_classes={nc}, img_size={args.img_size}):")
    print(f"  {'model':<10} {'width':>6} {'params':>14}")
    # Wider scans are expensive and exceed the target parameter budget.
    try:
        for w in [16, 17, 18, 19, 20, 24, 32]:
            m = E2SteerableCNN(nc, width=w)
            print(f"  {'e2cnn_d8':<10} {w:>6} {count_params(m):>14,}")
    except Exception as e:
        print(f"  e2cnn_d8     (escnn unavailable here: {e})")
    try:
        m = build_model("ric_r18", nc, args)
        print(f"  {'ric_r18':<10} {'-':>6} {count_params(m):>14,}")
    except Exception as e:
        print(f"  ric_r18      (unavailable: {e})")


# CLI
PROTO = {
    "kth":   "4-fold LOSO x n_seeds; fit on 2 samples, val on 1; best-val selection",
    "uiuc":  "10 stratified splits x n_seeds; 20 train/class (15 fit / 5 val); best-val",
    "dtd":   "official splits 1..10 x n_seeds; train+val folded in; final-epoch eval",
    "outex": "official split; 480 0-deg train, 8-angle test; NO aug; final-epoch eval",
}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True,
                   choices=["kth", "uiuc", "dtd", "outex"])
    p.add_argument("--data_root", required=True)
    p.add_argument("--model", default="e2cnn_d8",
                   choices=["e2cnn_d8", "e2cnn_c8", "ric_r18"])
    p.add_argument("--n_seeds", type=int, default=None,
                   help="outer repetitions; default: outex=10, kth=5, uiuc=5, dtd=3")
    p.add_argument("--e2_width", type=int, default=64,
                   help="base width of the E(2) net (see --param_scan)")
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--aug_mode", default="norot", choices=["norot", "full"],
                   help="norot = flips+brightness only (the adopted regime); "
                        "ignored on Outex (never augmented)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n_splits", type=int, default=10, help="UIUC/DTD splits")
    p.add_argument("--n_train", type=int, default=20, help="UIUC train/class")
    p.add_argument("--n_val", type=int, default=5, help="UIUC val/class")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--out_dir", default="./results_equivariant")
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="skip fits whose checkpoint already exists in "
                        "save_dir (requires --save_ckpt); only missing fits "
                        "are trained, then the full summary is written")
    p.add_argument("--param_scan", action="store_true",
                   help="print parameter counts for width selection and exit")
    args = p.parse_args()

    if args.param_scan:
        param_scan(args)
        return

    if args.n_seeds is None:
        args.n_seeds = {"outex": 10, "kth": 5, "uiuc": 5, "dtd": 3}[args.dataset]
    args.n_params_printed = None

    aug_tag = ("_norot" if args.aug_mode != "full" and args.dataset != "outex"
               else "")
    args.aug_tag = aug_tag
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.save_dir = out_dir / f"{args.dataset}_{args.model}_imgnat{aug_tag}_{args.epochs}ep"
    if args.save_ckpt:
        args.save_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and not args.save_ckpt:
        print("[warn] --resume has no effect without --save_ckpt", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  model={args.model}  dataset={args.dataset}  "
          f"n_seeds={args.n_seeds}  aug_mode={args.aug_mode}  "
          f"img_size={args.img_size}", flush=True)

    t0 = time.time()
    driver = {"kth": run_kth, "uiuc": run_uiuc,
              "dtd": run_dtd, "outex": run_outex}[args.dataset]
    runs, extra = driver(args, device)
    walltime = time.time() - t0

    summary, out_path = write_summary(args, runs, extra, walltime_s=walltime)
    partial = out_dir / f"results_{args.dataset}_{args.model}_imgnat{aug_tag}_partial.json"
    if partial.exists():
        partial.unlink()  # final JSON supersedes the incremental dump

    print(f"\n=== {args.dataset} {args.model} imgnat{aug_tag}: "
          f"{100*summary['test_acc_mean']:.2f} ± "
          f"{100*summary['test_acc_std']:.2f}  "
          f"(seed-mean std {100*summary['seed_mean_std']:.2f}, "
          f"{len(runs)} fits / {args.n_seeds} seeds, "
          f"params {summary['n_params']/1e6:.4f}M) ===", flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
