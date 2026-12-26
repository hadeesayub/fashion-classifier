"""
Fashion-MNIST classifier: training, evaluation and failure analysis.

Run:  python train.py --epochs 5
Outputs (in --out, default runs/run1): config + metrics (results.json),
confusion matrix, most-confident mistakes, and the trained weights.
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def set_seed(seed):
    """Make runs reproducible (same seed -> same split, init and shuffling)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SmallCNN(nn.Module):
    """Two conv blocks + two fully connected layers."""

    def __init__(self, n_classes=10, dropout=0.0):
        """Create the layers. dropout is the drop probability after fc1."""
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        """Map images (N, 1, 28, 28) to class scores (N, n_classes)."""
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # 28x28 -> 14x14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 14x14 -> 7x7
        x = x.flatten(1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


def train_one_epoch(model, loader, optimizer, device, noise_std=0.0):
    """noise_std > 0 adds Gaussian noise to training images (noise augmentation)."""
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if noise_std > 0:
            x = (x + noise_std * torch.randn_like(x)).clamp(0, 1)
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += y.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, device, noise_std=0.0, seed=0):
    """Evaluate the model. noise_std > 0 adds Gaussian noise to the images
    (a simple stand-in for real-world sensor noise)."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    total_loss, n = 0.0, 0
    preds, labels, confs, imgs = [], [], [], []
    for x, y in loader:
        if noise_std > 0:
            x = (x + noise_std * torch.randn(x.shape, generator=gen)).clamp(0, 1)
        x_dev, y_dev = x.to(device), y.to(device)
        logits = model(x_dev)
        total_loss += F.cross_entropy(logits, y_dev, reduction="sum").item()
        conf, pred = logits.softmax(dim=1).max(dim=1)
        n += y.size(0)
        preds.append(pred.cpu())
        labels.append(y)
        confs.append(conf.cpu())
        imgs.append(x)
    preds, labels = torch.cat(preds), torch.cat(labels)
    return {
        "loss": total_loss / n,
        "acc": (preds == labels).float().mean().item(),
        "preds": preds,
        "labels": labels,
        "confs": torch.cat(confs),
        "imgs": torch.cat(imgs),
    }


def per_class_accuracy(res):
    """Return {class name: accuracy} from an evaluate() result."""
    out = {}
    for c, name in enumerate(CLASSES):
        mask = res["labels"] == c
        out[name] = (res["preds"][mask] == c).float().mean().item()
    return out


def plot_confusion(res, path, title):
    """Save the confusion matrix of an evaluate() result as an image."""
    k = len(CLASSES)
    idx = res["labels"] * k + res["preds"]
    cm = torch.bincount(idx, minlength=k * k).reshape(k, k).numpy()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(CLASSES, rotation=60, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(k):
        for j in range(k):
            if cm[i, j] > 0:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_failures(res, path, title, k=16):
    """Show the mistakes the model was MOST confident about."""
    wrong = (res["preds"] != res["labels"]).nonzero().squeeze(1)
    if len(wrong) == 0:
        return
    order = res["confs"][wrong].argsort(descending=True)
    wrong = wrong[order][:k]
    cols = 4
    rows = (len(wrong) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(8, 2.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, wrong):
        ax.imshow(res["imgs"][i, 0], cmap="gray")
        ax.set_title(f"true: {CLASSES[res['labels'][i]]}\n"
                     f"pred: {CLASSES[res['preds'][i]]} ({res['confs'][i]:.2f})",
                     fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Parse arguments, train, evaluate and save the results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-noise", type=float, default=0.0,
                        help="std of Gaussian noise added to training images")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="dropout probability after the first dense layer")
    parser.add_argument("--out", type=str, default="runs/run1")
    args = parser.parse_args()

    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tfm = transforms.ToTensor()
    full_train = datasets.FashionMNIST("data", train=True, download=True, transform=tfm)
    test_set = datasets.FashionMNIST("data", train=False, download=True, transform=tfm)
    split_gen = torch.Generator().manual_seed(args.seed)
    train_set, val_set = random_split(full_train, [50000, 10000], generator=split_gen)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_set, batch_size=512)
    test_loader = DataLoader(test_set, batch_size=512)

    model = SmallCNN(dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device,
                                                args.train_noise)
        val = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val["loss"], "val_acc": val["acc"]})
        print(f"epoch {epoch}: train_acc={train_acc:.3f} val_acc={val['acc']:.3f} "
              f"({time.time() - t0:.1f}s)")

    # Final evaluation on the test set, clean and with increasing noise.
    noise_levels = [0.0, 0.1, 0.2, 0.3]
    test_acc = {}
    results_by_noise = {}
    for s in noise_levels:
        res = evaluate(model, test_loader, device, noise_std=s)
        results_by_noise[s] = res
        test_acc[f"noise_{s}"] = res["acc"]
        print(f"test accuracy (noise std {s}): {res['acc']:.3f}")

    clean, noisy = results_by_noise[0.0], results_by_noise[noise_levels[-1]]
    plot_confusion(clean, out / "confusion_matrix.png", "Confusion matrix (clean test set)")
    plot_failures(clean, out / "failures_clean.png",
                  "Most confident mistakes (clean test set)")
    plot_failures(noisy, out / "failures_noisy.png",
                  f"Most confident mistakes (noise std {noise_levels[-1]})")

    with open(out / "results.json", "w") as f:
        json.dump({"config": vars(args), "history": history, "test_accuracy": test_acc,
                   "per_class_accuracy_clean": per_class_accuracy(clean)}, f, indent=2)
    torch.save(model.state_dict(), out / "model.pt")
    print(f"Saved results to {out}/")


if __name__ == "__main__":
    main()