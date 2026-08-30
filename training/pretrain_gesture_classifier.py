"""
Supervised gesture pretraining: learn class-discriminative sign motion features.

This is the second-stage pretraining task after masked reconstruction.  It trains
the same CNN + Transformer backbone with a temporary classification head, then
saves only the backbone weights so train.py can reuse them with --pretrained.

Expected feature layouts:
  1. Directory labels:
       feature_root/
         class_a/*.json
         class_b/*.json

  2. Flat directory + manifest:
       labels.json  -> {"0.json": "class_a", "1.json": "class_b"}
       labels.csv   -> filename,label

  3. Flat directory + filename prefix:
       class_a_001.json, class_a_002.json, class_b_001.json

  4. JSON metadata source title:
       {"metadata": {"source": ".../class_a.mp4"}}
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split

sys.path.insert(0, str(Path(__file__).parent))
import config
from dataset import FeatureAugmentation, load_feature_matrix
from model import SignLanguageModel, load_pretrained_backbone


class GestureClassDataset(Dataset):
    """Load feature JSON files for temporary gesture classification pretraining."""

    def __init__(self, samples, class_to_idx, seq_len=None, transform=None):
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.idx_to_class = {v: k for k, v in class_to_idx.items()}
        self.seq_len = seq_len or config.SEQ_LEN
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        json_path, label = self.samples[idx]
        features = load_feature_matrix(json_path, self.seq_len)
        if self.transform:
            features = self.transform(features)
        return torch.from_numpy(features), label


class TransformSubset(Dataset):
    """Apply a transform to a subset without changing the shared base dataset."""

    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        features, label = self.subset[idx]
        if self.transform:
            features_np = features.numpy()
            features_np = self.transform(features_np)
            features = torch.from_numpy(features_np)
        return features, label


def load_manifest(manifest_path):
    """Return {filename_or_stem: label} from a JSON or CSV manifest."""
    if manifest_path is None:
        return None

    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")

    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
        if isinstance(data, list):
            result = {}
            for item in data:
                filename = item.get("file") or item.get("filename") or item.get("path")
                label = item.get("label") or item.get("class") or item.get("word")
                if filename is not None and label is not None:
                    result[str(filename)] = str(label)
            return result
        raise ValueError("JSON manifest must be a dict or a list of records")

    if path.suffix.lower() == ".csv":
        result = {}
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = row.get("file") or row.get("filename") or row.get("path")
                label = row.get("label") or row.get("class") or row.get("word")
                if filename is not None and label is not None:
                    result[str(filename)] = str(label)
        return result

    raise ValueError("manifest must be .json or .csv")


def label_from_manifest(path, manifest):
    if manifest is None:
        return None
    keys = [
        path.name,
        path.stem,
        str(path),
        path.as_posix(),
    ]
    for key in keys:
        if key in manifest:
            return manifest[key]
    return None


def label_from_filename(path, separators):
    stem = path.stem
    cut = len(stem)
    for sep in separators:
        pos = stem.find(sep)
        if pos > 0:
            cut = min(cut, pos)
    return stem[:cut]


def label_from_source_title(path):
    """Use metadata.source video filename stem as the label."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    metadata = data.get("metadata", {})
    source = metadata.get("source") or metadata.get("original_name") or metadata.get("video")
    if not source:
        return None
    return Path(str(source)).stem


def discover_gesture_samples(feature_root, label_mode="parent", manifest_path=None):
    """
    Discover labeled feature files.

    label_mode:
      parent: use immediate parent folder name. Flat files at root are ignored.
      manifest: use --manifest mapping.
      filename_prefix: use filename before the first separator.
      source_title: use metadata.source filename stem.
      auto: manifest if present, else parent folders, else source_title, else filename_prefix.
    """
    root = Path(feature_root)
    if not root.exists():
        raise FileNotFoundError(f"feature root not found: {root}")

    manifest = load_manifest(manifest_path)
    json_files = sorted(root.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"no .json feature files found under: {root}")

    if label_mode == "auto":
        if manifest is not None:
            label_mode = "manifest"
        elif any(p.parent != root for p in json_files):
            label_mode = "parent"
        elif any(label_from_source_title(p) for p in json_files[: min(len(json_files), 10)]):
            label_mode = "source_title"
        else:
            label_mode = "filename_prefix"

    separators = ["_", "-", "."]
    labeled = []
    skipped = 0
    for path in json_files:
        label = None
        if label_mode == "manifest":
            label = label_from_manifest(path, manifest)
        elif label_mode == "parent":
            if path.parent != root:
                label = path.parent.name
        elif label_mode == "filename_prefix":
            label = label_from_filename(path, separators)
        elif label_mode == "source_title":
            label = label_from_source_title(path)
        else:
            raise ValueError(f"unknown label_mode: {label_mode}")

        if label is None or label == "":
            skipped += 1
            continue
        labeled.append((str(path), label))

    if not labeled:
        raise ValueError(
            "no labeled samples found. Use class subfolders, --manifest, or --label_mode filename_prefix."
        )

    class_names = sorted({label for _, label in labeled})
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    samples = [(path, class_to_idx[label]) for path, label in labeled]
    return class_to_idx, samples, skipped, label_mode


def make_dataloaders(samples, class_to_idx, batch_size, val_ratio, seed, use_augmentation):
    dataset = GestureClassDataset(samples, class_to_idx)
    n = len(dataset)
    n_val = max(1, int(n * val_ratio)) if n >= 3 and val_ratio > 0 else 0
    n_train = n - n_val
    generator = torch.Generator().manual_seed(seed)

    if n_val > 0:
        train_set, val_set = random_split(dataset, [n_train, n_val], generator=generator)
    else:
        train_set, val_set = dataset, None

    if use_augmentation:
        # Reuse the existing feature-space augmentation style from dataset.py.
        transform = FeatureAugmentation(
            noise_std=config.AUG_NOISE_STD,
            time_mask_len=config.AUG_TIME_MASK_LEN,
            magnitude_std=config.AUG_MAGNITUDE_STD,
            time_warp_ratio=config.AUG_TIME_WARP_RATIO,
        )
        train_set = TransformSubset(train_set, transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = None
    if val_set is not None:
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader


def run_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        correct += outputs.argmax(1).eq(targets).sum().item()
        total += inputs.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def evaluate(model, loader, criterion, device):
    if loader is None:
        return None, None
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)
            correct += outputs.argmax(1).eq(targets).sum().item()
            total += inputs.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def save_backbone(model, output_path, class_to_idx):
    backbone_state = {}
    for k, v in model.state_dict().items():
        if k.startswith("cnn_front.") or k.startswith("pos_encoder.") or k.startswith("transformer."):
            backbone_state[k] = v

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(backbone_state, output_path)

    map_path = os.path.splitext(output_path)[0] + "_classes.txt"
    with open(map_path, "w", encoding="utf-8") as f:
        for label, idx in sorted(class_to_idx.items(), key=lambda x: x[1]):
            f.write(f"{idx}\t{label}\n")
    return map_path


def train_gesture_classifier(args):
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    print(f"\n使用设备: {device}")

    class_to_idx, samples, skipped, label_mode = discover_gesture_samples(
        args.feature_root,
        label_mode=args.label_mode,
        manifest_path=args.manifest,
    )
    print("\n===== 加载手势分类预训练数据 =====")
    print(f"  特征目录: {args.feature_root}")
    print(f"  标签模式: {label_mode}")
    print(f"  样本数: {len(samples)}")
    print(f"  类别数: {len(class_to_idx)}")
    if skipped:
        print(f"  跳过无标签样本: {skipped}")
    print(f"  类别: {list(class_to_idx.keys())[:20]}{' ...' if len(class_to_idx) > 20 else ''}")

    if len(class_to_idx) < 2:
        raise ValueError("分类预训练至少需要 2 个类别")

    train_loader, val_loader = make_dataloaders(
        samples,
        class_to_idx,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        use_augmentation=not args.no_augmentation,
    )

    model = SignLanguageModel(
        num_classes=len(class_to_idx),
        input_dim=config.FEATURE_DIM,
        seq_len=config.SEQ_LEN,
        d_model=config.D_MODEL,
        nhead=config.NHEAD,
        num_layers=config.NUM_ENCODER_LAYERS,
        dim_feedforward=config.DIM_FEEDFORWARD,
        dropout=config.DROPOUT,
    ).to(device)

    if args.pretrained and os.path.exists(args.pretrained):
        load_pretrained_backbone(model, args.pretrained, device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)
    criterion = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_loss = float("inf")
    patience_counter = 0

    print("\n===== 开始手势分类预训练 =====")
    print(f"  最大 epoch: {args.epochs}  |  patience: {args.patience}")
    print(f"  学习率: {args.lr}  |  权重衰减: {args.weight_decay}")

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        score_acc = train_acc if val_acc is None else val_acc
        score_loss = train_loss if val_loss is None else val_loss
        improved = score_acc > best_acc or (score_acc == best_acc and score_loss < best_loss)

        if improved:
            best_acc = score_acc
            best_loss = score_loss
            patience_counter = 0
            class_map_path = save_backbone(model, args.output, class_to_idx)
            saved = "  [saved]"
        else:
            patience_counter += 1
            saved = ""

        if epoch == 1 or epoch % 5 == 0 or saved:
            val_part = ""
            if val_acc is not None:
                val_part = f"  |  Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}"
            print(
                f"Epoch {epoch:4d}/{args.epochs}  "
                f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}"
                f"{val_part}  "
                f"lr: {optimizer.param_groups[0]['lr']:.2e}  "
                f"{time.time() - start:.1f}s"
                f"{saved}"
            )

        if args.patience > 0 and patience_counter >= args.patience:
            print(f"\n早停触发：连续 {args.patience} 个 epoch 无提升。")
            break

    print("\n===== 手势分类预训练完成 =====")
    print(f"最佳准确率: {best_acc:.4f}")
    print(f"骨干权重: {os.path.abspath(args.output)}")
    print(f"类别映射: {os.path.abspath(class_map_path)}")
    print("\n下一步可运行:")
    print(f"  python training/train.py --pretrained \"{os.path.abspath(args.output)}\"")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="手势分类式预训练：学习手势之间的可区分变化")
    parser.add_argument("--feature_root", default=config.FEATURE_ROOT, help="带标签的特征 JSON 目录")
    parser.add_argument("--manifest", default=None, help="可选标签清单，支持 JSON/CSV")
    parser.add_argument(
        "--label_mode",
        default="auto",
        choices=["auto", "parent", "manifest", "filename_prefix", "source_title"],
        help="标签来源：子文件夹、清单文件或文件名前缀",
    )
    parser.add_argument("--output", default=os.path.join(
        os.path.dirname(__file__), "..", "checkpoints", "pretrained_gesture_classifier.pth"
    ), help="输出骨干权重路径")
    parser.add_argument("--pretrained", default=None, help="可选：先加载遮挡重建预训练骨干")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--lr_step", type=int, default=config.LR_STEP)
    parser.add_argument("--lr_gamma", type=float, default=config.LR_GAMMA)
    parser.add_argument("--patience", type=int, default=config.PATIENCE)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=config.DEVICE, choices=["cuda", "cpu", "auto"])
    parser.add_argument("--no_augmentation", action="store_true", help="关闭特征空间数据增强")

    args = parser.parse_args()
    args.feature_root = os.path.normpath(args.feature_root)
    args.output = os.path.normpath(args.output)
    if args.manifest:
        args.manifest = os.path.normpath(args.manifest)
    if args.pretrained:
        args.pretrained = os.path.normpath(args.pretrained)

    train_gesture_classifier(args)
