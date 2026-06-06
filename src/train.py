import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import (
    CLASS_NAMES,
    ImageFolderSplitDataset,
    build_split,
    get_eval_transform,
    get_train_transform,
)
from model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total = 0
    correct = 0
    all_true = []
    all_pred = []

    for images, labels in tqdm(loader, leave=False, dynamic_ncols=True, file=sys.stdout):
        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)

        if training:
            loss.backward()
            optimizer.step()

        batch_size = labels.size(0)
        predictions = logits.argmax(1)
        total_loss += loss.item() * batch_size
        total += batch_size
        correct += (predictions == labels).sum().item()
        all_true.extend(labels.cpu().numpy())
        all_pred.extend(predictions.cpu().numpy())

    avg_loss = total_loss / max(total, 1)
    avg_acc = correct / max(total, 1)
    macro_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
    return avg_loss, avg_acc, macro_f1, all_true, all_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/mio_tcd_split")
    parser.add_argument("--output-dir", default="weights")
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_paths, train_labels = build_split(args.data_dir, "train")
    val_paths, val_labels = build_split(args.data_dir, "val")
    test_paths, test_labels = build_split(args.data_dir, "test")

    print(f"classes={CLASS_NAMES}")
    print(f"samples train={len(train_paths)} val={len(val_paths)} test={len(test_paths)}")

    train_loader = DataLoader(
        ImageFolderSplitDataset(train_paths, train_labels, get_train_transform()),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        ImageFolderSplitDataset(val_paths, val_labels, get_eval_transform()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        ImageFolderSplitDataset(test_paths, test_labels, get_eval_transform()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = build_model(args.backbone, num_classes=len(CLASS_NAMES), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_f1 = -1.0
    best_path = output_dir / f"best_{args.backbone}.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_f1, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc, val_f1, _, _ = run_epoch(model, val_loader, criterion, device)

        print(
            f"epoch={epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} train_f1={train_f1:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    _, test_acc, test_f1, all_true, all_pred = run_epoch(model, test_loader, criterion, device)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_true, all_pred, average="macro", zero_division=0
    )

    print(f"test_acc={test_acc:.4f}")
    print(f"test_macro_precision={precision:.4f}")
    print(f"test_macro_recall={recall:.4f}")
    print(f"test_macro_f1={f1:.4f}")
    print(best_path)


if __name__ == "__main__":
    main()
