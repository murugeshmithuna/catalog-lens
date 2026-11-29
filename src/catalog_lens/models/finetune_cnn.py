"""Fine-tune an ImageNet-pretrained CNN on product images.

Run: python -m catalog_lens.models.finetune_cnn --epochs 4 --lr 1e-3 --batch-size 128 --model resnet18
Stage 1 trains only the new head (backbone frozen) for 1 epoch; stage 2 unfreezes everything at a lower lr.
"""
import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from catalog_lens.config import ROOT, load_config
from catalog_lens.data.load import load_splits
from catalog_lens.eval.metrics import macro_f1, save_eval
from catalog_lens.utils import get_device, set_seed

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_transforms(size: int):
    train = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1, 0.1, 0.1),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    evalt = transforms.Compose([
        transforms.Resize(size), transforms.CenterCrop(size),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return train, evalt


class ProductImages(Dataset):
    def __init__(self, df, labels, tf, target):
        self.paths = df["image_path"].tolist()
        lab2id = {l: i for i, l in enumerate(labels)}
        self.y = df[target].map(lab2id).values
        self.tf = tf
        self.cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if i not in self.cache:  # images are tiny (60x80); keep decoded copies in RAM
            self.cache[i] = Image.open(ROOT / self.paths[i]).convert("RGB")
        return self.tf(self.cache[i]), int(self.y[i])


def class_weights(y: np.ndarray, n_classes: int, power: float = 1.0) -> torch.Tensor:
    """Inverse class frequency ** power, normalized so the weights sum to n_classes (mean weight 1).
    power=1 is fully balanced; power=0.5 is the softer inverse-sqrt weighting; power=0 is unweighted."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = 1.0 / np.maximum(counts, 1) ** power
    return torch.tensor(w / w.sum() * n_classes, dtype=torch.float32)


def build_model(name: str, n_classes: int, pretrained: bool = True) -> nn.Module:
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    else:
        raise ValueError(name)
    return m


def head_params(model):
    return list((model.fc if hasattr(model, "fc") else model.classifier).parameters())


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    losses, preds, ys = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(loss_fn(logits, y).item() * len(y))
        preds.append(logits.argmax(1).cpu())
        ys.append(y.cpu())
    preds, ys = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return sum(losses) / len(ys), preds, ys


def predict_proba(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
    return np.concatenate(out)


def plot_curves(log: list[dict], model_name: str, path) -> None:
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ep = [r["epoch"] for r in log]
    l1 = ax1.plot(ep, [r["train_loss"] for r in log], "o-", label="train loss")
    l2 = ax1.plot(ep, [r["val_loss"] for r in log], "o-", label="val loss")
    ax1.set_xlabel("epoch (1 = head only, frozen backbone)")
    ax1.set_ylabel("class-weighted CE loss")
    ax1.set_xticks(ep)
    ax2 = ax1.twinx()
    l3 = ax2.plot(ep, [r["val_macro_f1"] for r in log], "s--", color="green", label="val macro-F1")
    ax2.set_ylabel("val macro-F1")
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right")
    ax1.set_title(f"{model_name} fine-tuning")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3, help="stage-1 head lr; stage 2 uses lr/10")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    print("device:", device)
    t, res, art = cfg["target"], cfg["paths"]["results"], cfg["paths"]["artifacts"]
    art.mkdir(parents=True, exist_ok=True)
    splits, labels = load_splits(cfg)
    tr_tf, ev_tf = build_transforms(cfg["image_size"])
    ds_tr = ProductImages(splits["train"], labels, tr_tf, t)
    ds_va = ProductImages(splits["val"], labels, ev_tf, t)
    g = torch.Generator().manual_seed(cfg["seed"])
    dl_tr = DataLoader(ds_tr, a.batch_size, shuffle=True, num_workers=a.workers, generator=g)
    dl_va = DataLoader(ds_va, 256, shuffle=False, num_workers=a.workers)

    model = build_model(a.model, len(labels)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(ds_tr.y, len(labels)).to(device))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log, best_f1 = [], -1.0
    steps_per_epoch = len(dl_tr)
    for epoch in range(a.epochs):
        stage = 1 if epoch == 0 else 2
        if epoch == 0:  # stage 1: freeze backbone, train the head only
            for p in model.parameters():
                p.requires_grad = False
            for p in head_params(model):
                p.requires_grad = True
            opt = torch.optim.AdamW(head_params(model), lr=a.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_epoch)
        elif epoch == 1:  # stage 2: unfreeze all, lower lr, cosine over remaining epochs
            for p in model.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr / 10, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_epoch * (a.epochs - 1))

        model.train()
        t0, tot, n = time.perf_counter(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        secs = time.perf_counter() - t0
        val_loss, preds, ys = evaluate(model, dl_va, loss_fn, device)
        f1 = macro_f1(np.array(labels)[ys], np.array(labels)[preds], labels)
        row = {"epoch": epoch + 1, "stage": stage, "train_loss": tot / n, "val_loss": val_loss,
               "val_macro_f1": f1, "epoch_seconds": round(secs, 1)}
        log.append(row)
        print(row, flush=True)
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"state_dict": model.state_dict(), "labels": labels, "model": a.model,
                        "image_size": cfg["image_size"], "epoch": epoch + 1}, art / "cnn_best.pt")

    (res / "cnn_training_log.json").write_text(json.dumps(
        {"device": str(device), "model": a.model, "args": vars(a), "epochs": log}, indent=2))
    plot_curves(log, a.model, res / "cnn_curves.png")

    ck = torch.load(art / "cnn_best.pt", map_location=device)
    model.load_state_dict(ck["state_dict"])
    _, preds, ys = evaluate(model, dl_va, loss_fn, device)
    lab = np.array(labels)
    np.save(art / "cnn_val_proba.npy", predict_proba(model, dl_va, device))
    m = save_eval("cnn_val", lab[ys], lab[preds], labels, res,
                  {"model": a.model, "best_epoch": ck["epoch"], "device": str(device)})
    print(f"cnn best epoch {ck['epoch']}: acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
