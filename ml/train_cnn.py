"""Train the small CNN and export batch-normalization-folded FP32 weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class HardwareCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=2, bias=True)
        self.bn = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop = nn.Dropout(0.25)
        self.fc = nn.Linear(288, 2, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.bn(self.conv(x))))
        x = x.reshape(x.size(0), -1)
        return self.fc(self.drop(x))

    def export_folded_weights(self) -> tuple[np.ndarray, ...]:
        with torch.no_grad():
            std = torch.sqrt(self.bn.running_var + self.bn.eps)
            scale = self.bn.weight / std
            conv_w = self.conv.weight * scale.reshape(-1, 1, 1, 1)
            conv_b = (self.conv.bias - self.bn.running_mean) * scale + self.bn.bias
            return tuple(
                value.detach().cpu().numpy().copy()
                for value in (conv_w, conv_b, self.fc.weight, self.fc.bias)
            )


def augment_batch(batch: torch.Tensor) -> torch.Tensor:
    if np.random.rand() < 0.5:
        batch = torch.flip(batch, dims=[3])
    if np.random.rand() < 0.5:
        batch = torch.flip(batch, dims=[2])
    rotations = int(np.random.randint(0, 4))
    if rotations:
        batch = torch.rot90(batch, rotations, dims=[2, 3])
    return batch


def load_split(data_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    x_path, y_path = data_dir / f"X_{name}.npy", data_dir / f"y_{name}.npy"
    if not x_path.is_file() or not y_path.is_file():
        raise FileNotFoundError(
            f"Missing {x_path} or {y_path}; run ml/prepare_data.py first."
        )
    x, y = np.load(x_path), np.load(y_path)
    if x.ndim != 4 or x.shape[1:] != (3, 28, 28) or y.shape != (len(x),):
        raise ValueError(f"Unexpected {name} split shapes: X={x.shape}, y={y.shape}")
    return x.astype(np.float32) / 128.0, y.astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("fpga_artifacts"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    x_train, y_train = load_split(args.data_dir, "train")
    x_val, y_val = load_split(args.data_dir, "val")
    x_test, y_test = load_split(args.data_dir, "test")
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training data must contain both labels 0 (Clean) and 1 (Dusty).")
    counts = np.bincount(y_train, minlength=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=32, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=64,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test)),
        batch_size=64,
    )

    model = HardwareCNN().to(device)
    class_weights = torch.tensor(
        len(y_train) / (2.0 * counts), dtype=torch.float32, device=device
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    best_val_acc = -1.0
    best_weights: tuple[np.ndarray, ...] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch, labels in train_loader:
            batch = augment_batch(batch.to(device))
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_correct = 0
        with torch.no_grad():
            for batch, labels in val_loader:
                val_correct += (
                    model(batch.to(device)).argmax(1) == labels.to(device)
                ).sum().item()
        val_acc = 100.0 * val_correct / len(y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = model.export_folded_weights()
        if epoch % 20 == 0 or epoch == args.epochs:
            print(f"Epoch [{epoch:3d}/{args.epochs}] | Val Acc: {val_acc:.2f}%")

    if best_weights is None:
        raise RuntimeError("Training completed without saving a best model.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_dir / "folded_fp32.npz",
        conv_w=best_weights[0], conv_b=best_weights[1],
        fc_w=best_weights[2], fc_b=best_weights[3],
    )

    folded_model = HardwareCNN().to(device)
    with torch.no_grad():
        folded_model.conv.weight.copy_(torch.from_numpy(best_weights[0]).to(device))
        folded_model.conv.bias.copy_(torch.from_numpy(best_weights[1]).to(device))
        folded_model.bn = nn.Identity()
        folded_model.fc.weight.copy_(torch.from_numpy(best_weights[2]).to(device))
        folded_model.fc.bias.copy_(torch.from_numpy(best_weights[3]).to(device))
    folded_model.eval()
    test_correct = 0
    with torch.no_grad():
        for batch, labels in test_loader:
            test_correct += (
                folded_model(batch.to(device)).argmax(1) == labels.to(device)
            ).sum().item()
    test_acc = 100.0 * test_correct / len(y_test)

    metrics = {
        "best_validation_accuracy_percent": best_val_acc,
        "fp32_test_accuracy_percent": test_acc,
        "epochs": args.epochs,
        "seed": args.seed,
        "test_samples": len(y_test),
    }
    (args.output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"BEST VAL ACCURACY: {best_val_acc:.2f}%")
    print(f"FINAL FP32 TEST ACCURACY: {test_acc:.2f}%")


if __name__ == "__main__":
    main()
