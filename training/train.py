"""
模型训练入口（支持单任务 / 多任务）

用法：
    python train.py                                          # 使用默认配置
    python train.py --epochs 50 --batch_size 8               # 自定义参数
    python train.py --lr 0.0005 --no_early_stop              # 调参
    python train.py --no_multitask                           # 强制单任务
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).parent))
import config
from dataset import get_dataloaders, get_cv_dataloaders
from model import build_model


def train_epoch(model, loader, criterion_vocab, optimizer, device,
                criterion_area=None, criterion_emotion=None,
                alpha_area=0.0, beta_emotion=0.0):
    """
    训练一个 epoch。

    支持单任务和多任务。多任务时返回各任务的 loss 和 accuracy。
    """
    model.train()
    total_loss = 0.0
    correct_vocab = 0
    correct_area = 0
    correct_emotion = 0
    total = 0
    total_area = 0
    total_emotion = 0

    is_multitask = hasattr(model, 'area_head')

    for batch in loader:
        inputs, v_targets, a_targets, e_targets = batch
        inputs = inputs.to(device)
        v_targets = v_targets.to(device)

        optimizer.zero_grad()

        if is_multitask:
            v_out, a_out, e_out = model(inputs)

            # 词类主损失（始终计算）
            loss = criterion_vocab(v_out, v_targets)

            # 地区辅助损失（有条件）
            if a_out is not None and criterion_area is not None and alpha_area > 0:
                a_targets = a_targets.to(device)
                # 只计算有实际标签的样本（标签 > 0 或根据 mask）
                mask_a = a_targets < a_out.size(1)  # 确保标签有效
                if mask_a.sum() > 0:
                    loss_a = criterion_area(a_out[mask_a], a_targets[mask_a])
                    loss = loss + alpha_area * loss_a
                _, a_preds = a_out.max(1)
                correct_area += (a_preds == a_targets).sum().item()
                total_area += inputs.size(0)

            # 情绪辅助损失（有条件）
            if e_out is not None and criterion_emotion is not None and beta_emotion > 0:
                e_targets = e_targets.to(device)
                mask_e = e_targets < e_out.size(1)
                if mask_e.sum() > 0:
                    loss_e = criterion_emotion(e_out[mask_e], e_targets[mask_e])
                    loss = loss + beta_emotion * loss_e
                _, e_preds = e_out.max(1)
                correct_emotion += (e_preds == e_targets).sum().item()
                total_emotion += inputs.size(0)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, v_preds = v_out.max(1)
            correct_vocab += v_preds.eq(v_targets).sum().item()
            total += inputs.size(0)

        else:
            # 单任务模式
            outputs = model(inputs)
            loss = criterion_vocab(outputs, v_targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, v_preds = outputs.max(1)
            correct_vocab += v_preds.eq(v_targets).sum().item()
            total += inputs.size(0)

    metrics = {
        "loss": total_loss / max(total, 1),
        "vocab_acc": correct_vocab / max(total, 1),
    }
    if is_multitask:
        metrics["area_acc"] = correct_area / max(total_area, 1)
        metrics["emotion_acc"] = correct_emotion / max(total_emotion, 1)

    return metrics


def validate(model, loader, criterion_vocab, device,
             criterion_area=None, criterion_emotion=None,
             alpha_area=0.0, beta_emotion=0.0):
    """验证（与 train_epoch 结构相同，不计算梯度）"""
    model.eval()
    total_loss = 0.0
    correct_vocab = 0
    correct_area = 0
    correct_emotion = 0
    total = 0
    total_area = 0
    total_emotion = 0

    is_multitask = hasattr(model, 'area_head')

    with torch.no_grad():
        for batch in loader:
            inputs, v_targets, a_targets, e_targets = batch
            inputs = inputs.to(device)
            v_targets = v_targets.to(device)

            if is_multitask:
                v_out, a_out, e_out = model(inputs)
                loss = criterion_vocab(v_out, v_targets)

                if a_out is not None and criterion_area is not None and alpha_area > 0:
                    a_targets = a_targets.to(device)
                    mask_a = a_targets < a_out.size(1)
                    if mask_a.sum() > 0:
                        loss_a = criterion_area(a_out[mask_a], a_targets[mask_a])
                        loss = loss + alpha_area * loss_a
                    _, a_preds = a_out.max(1)
                    correct_area += (a_preds == a_targets).sum().item()
                    total_area += inputs.size(0)

                if e_out is not None and criterion_emotion is not None and beta_emotion > 0:
                    e_targets = e_targets.to(device)
                    mask_e = e_targets < e_out.size(1)
                    if mask_e.sum() > 0:
                        loss_e = criterion_emotion(e_out[mask_e], e_targets[mask_e])
                        loss = loss + beta_emotion * loss_e
                    _, e_preds = e_out.max(1)
                    correct_emotion += (e_preds == e_targets).sum().item()
                    total_emotion += inputs.size(0)

                total_loss += loss.item() * inputs.size(0)
                _, v_preds = v_out.max(1)
                correct_vocab += v_preds.eq(v_targets).sum().item()
                total += inputs.size(0)

            else:
                outputs = model(inputs)
                loss = criterion_vocab(outputs, v_targets)

                total_loss += loss.item() * inputs.size(0)
                _, v_preds = outputs.max(1)
                correct_vocab += v_preds.eq(v_targets).sum().item()
                total += inputs.size(0)

    metrics = {
        "loss": total_loss / max(total, 1),
        "vocab_acc": correct_vocab / max(total, 1),
    }
    if is_multitask:
        metrics["area_acc"] = correct_area / max(total_area, 1)
        metrics["emotion_acc"] = correct_emotion / max(total_emotion, 1)

    return metrics


def format_metrics(prefix, metrics, is_multitask):
    """格式化输出指标"""
    parts = [
        f"{prefix} Loss: {metrics['loss']:.4f}",
        f"VocabAcc: {metrics['vocab_acc']:.4f}",
    ]
    if is_multitask:
        parts.append(f"AreaAcc: {metrics.get('area_acc', 0):.4f}")
        parts.append(f"EmoAcc: {metrics.get('emotion_acc', 0):.4f}")
    return "  |  ".join(parts)


def main(args):
    # ── 设备 ──
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    print(f"\n使用设备: {device}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ══════════════════════════════════════════════
    # 交叉验证模式（可选）
    # ══════════════════════════════════════════════
    if args.cv > 1:
        print(f"\n===== {args.cv}-折交叉验证 =====")
        print(f"每轮训练 {args.epochs} 个 epoch，早停 patience={args.patience}")
        fold_accs = []

        from dataset import get_cv_dataloaders as _get_cv
        for train_loader, val_loader, fold_idx in _get_cv(
            feature_root=args.feature_root,
            batch_size=args.batch_size,
            num_folds=args.cv,
            seed=args.seed,
            augment_copies=args.augment_copies,
        ):
            # 为每个 fold 创建新模型
            fold_model, _ = build_model(
                len(train_loader.dataset.dataset.class_to_idx),
                device=device,
                pretrained_path=args.pretrained,
            )
            fold_optimizer = optim.AdamW(
                fold_model.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay,
            )
            fold_scheduler = optim.lr_scheduler.StepLR(
                fold_optimizer, step_size=args.lr_step, gamma=args.lr_gamma,
            )
            fold_criterion = nn.CrossEntropyLoss()

            best_fold_acc = 0.0
            fold_patience = 0
            for epoch in range(1, args.epochs + 1):
                train_metrics = train_epoch(
                    fold_model, train_loader, fold_criterion, fold_optimizer, device,
                )
                val_metrics = validate(
                    fold_model, val_loader, fold_criterion, device,
                )
                fold_scheduler.step()

                val_acc = val_metrics["vocab_acc"]
                if val_acc > best_fold_acc:
                    best_fold_acc = val_acc
                    fold_patience = 0
                else:
                    fold_patience += 1
                    if args.early_stop and fold_patience >= args.patience:
                        break

            fold_accs.append(best_fold_acc)
            print(f"  Fold {fold_idx + 1}/{args.cv} 最佳验证准确率: {best_fold_acc:.4f}")

        # CV 汇总报告
        mean_acc = np.mean(fold_accs)
        std_acc = np.std(fold_accs)
        print(f"\n{'=' * 40}")
        print(f"交叉验证结果 ({args.cv}-折):")
        print(f"  各折准确率: {[f'{a:.4f}' for a in fold_accs]}")
        print(f"  平均: {mean_acc:.4f}  ±{std_acc:.4f}")
        print(f"{'=' * 40}")

        # CV 完成后继续训练最终模型（使用全部数据）
        print(f"\n===== CV 评估完成，训练最终模型（使用全部数据）=====")

    # ══════════════════════════════════════════════
    # 正式训练（使用标准 70/15/15 拆分）
    # ══════════════════════════════════════════════
    print("\n===== 加载数据集 =====")
    result = get_dataloaders(
        feature_root=args.feature_root,
        batch_size=args.batch_size,
        seed=args.seed,
        augment_copies=args.augment_copies,
    )
    (
        train_loader,
        val_loader,
        test_loader,
        class_to_idx,
        area_to_idx,
        emotion_to_idx,
        metadata_index,
    ) = result

    num_vocab = len(class_to_idx)
    num_areas = len(area_to_idx)
    num_emotions = len(emotion_to_idx)
    config.NUM_CLASSES = num_vocab  # 同步到 config

    # ── 决定是否启用多任务 ──
    has_metadata = metadata_index is not None
    use_multitask = (
        has_metadata
        and config.USE_MULTITASK
        and not args.no_multitask
        and (num_areas >= 2 or num_emotions >= 2)
    )

    # ── 模型 ──
    model, _ = build_model(
        num_vocab,
        device=device,
        num_areas=num_areas,
        num_emotions=num_emotions,
        force_multitask=use_multitask,
        pretrained_path=args.pretrained,
    )

    # ── 损失函数与优化器 ──
    criterion_vocab = nn.CrossEntropyLoss()
    criterion_area = nn.CrossEntropyLoss() if use_multitask and num_areas >= 2 else None
    criterion_emotion = nn.CrossEntropyLoss() if use_multitask and num_emotions >= 2 else None

    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.lr_step,
        gamma=args.lr_gamma,
    )

    # ── 训练 ──
    print("\n===== 开始训练 =====")
    best_val_acc = 0.0
    best_epoch = -1
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        train_metrics = train_epoch(
            model, train_loader, criterion_vocab, optimizer, device,
            criterion_area=criterion_area,
            criterion_emotion=criterion_emotion,
            alpha_area=args.alpha_area,
            beta_emotion=args.beta_emotion,
        )
        val_metrics = validate(
            model, val_loader, criterion_vocab, device,
            criterion_area=criterion_area,
            criterion_emotion=criterion_emotion,
            alpha_area=args.alpha_area,
            beta_emotion=args.beta_emotion,
        )

        scheduler.step()

        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["vocab_acc"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["vocab_acc"])

        epoch_time = time.time() - epoch_start

        train_str = format_metrics("Train", train_metrics, use_multitask)
        val_str = format_metrics("Val", val_metrics, use_multitask)

        print(
            f"Epoch {epoch:3d}/{args.epochs}  ({epoch_time:.1f}s)  "
            f"{train_str}  |  {val_str}  "
            f"(lr: {optimizer.param_groups[0]['lr']:.2e})"
        )

        # ── 早停 & 保存最佳模型 ──
        val_acc = val_metrics["vocab_acc"]
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "class_to_idx": class_to_idx,
                    "area_to_idx": area_to_idx if use_multitask else None,
                    "emotion_to_idx": emotion_to_idx if use_multitask else None,
                    "config": {
                        "feature_dim": config.FEATURE_DIM,
                        "seq_len": config.SEQ_LEN,
                        "d_model": config.D_MODEL,
                        "nhead": config.NHEAD,
                        "num_layers": config.NUM_ENCODER_LAYERS,
                        "use_multitask": use_multitask,
                        "num_vocab": num_vocab,
                        "num_areas": num_areas if use_multitask else 0,
                        "num_emotions": num_emotions if use_multitask else 0,
                    },
                },
                checkpoint_path,
            )
            print(f"  → 最佳模型已保存 (val_vocab_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if args.early_stop and patience_counter >= args.patience:
                print(f"\n早停触发！{args.patience} 个 epoch 验证集无提升。")
                break

    # ── 测试集评估 ──
    print("\n===== 测试集评估 =====")
    best_path = os.path.join(args.checkpoint_dir, "best_model.pth")
    if os.path.exists(best_path):
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        print(f"已加载最佳模型 (Epoch {checkpoint['epoch']})")

    test_metrics = validate(
        model, test_loader, criterion_vocab, device,
        criterion_area=criterion_area,
        criterion_emotion=criterion_emotion,
        alpha_area=args.alpha_area,
        beta_emotion=args.beta_emotion,
    )
    print(f"\n测试集结果: {format_metrics('', test_metrics, use_multitask)}")

    # ── 保存词类映射 ──
    class_map_path = os.path.join(args.checkpoint_dir, "class_to_idx.txt")
    with open(class_map_path, "w", encoding="utf-8") as f:
        for word, idx in sorted(class_to_idx.items(), key=lambda x: x[1]):
            f.write(f"{idx}\t{word}\n")
    print(f"词类映射已保存: {class_map_path}")

    # ── 保存地区/情绪映射（多任务时） ──
    if use_multitask:
        for name, mapping in [("area", area_to_idx), ("emotion", emotion_to_idx)]:
            path = os.path.join(args.checkpoint_dir, f"{name}_to_idx.txt")
            with open(path, "w", encoding="utf-8") as f:
                for label, idx in sorted(mapping.items(), key=lambda x: x[1]):
                    f.write(f"{idx}\t{label}\n")
            print(f"{name}映射已保存: {path}")

    print(f"\n===== 训练完成 =====")
    print(f"最佳 epoch: {best_epoch} (val_vocab_acc={best_val_acc:.4f})")
    print(f"测试词类准确率: {test_metrics['vocab_acc']:.4f}")
    if use_multitask:
        print(f"测试地区准确率: {test_metrics.get('area_acc', 0):.4f}")
        print(f"测试情绪准确率: {test_metrics.get('emotion_acc', 0):.4f}")
    print(f"模型文件: {best_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练手语识别模型")
    parser.add_argument("--feature_root", default=None, help="特征目录")
    parser.add_argument("--checkpoint_dir", default=None, help="模型保存目录")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--augment_copies", type=int, default=config.AUGMENT_COPIES,
                        help="训练集每个样本额外生成多少个增强视图（验证/测试不变）")
    parser.add_argument("--lr_step", type=int, default=config.LR_STEP)
    parser.add_argument("--lr_gamma", type=float, default=config.LR_GAMMA)
    parser.add_argument("--patience", type=int, default=config.PATIENCE)
    parser.add_argument("--no_early_stop", action="store_true", help="禁用早停")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=config.DEVICE, choices=["cuda", "cpu", "auto"])
    parser.add_argument("--alpha_area", type=float, default=config.ALPHA_AREA,
                        help="地区辅助损失权重（0=不参与训练）")
    parser.add_argument("--beta_emotion", type=float, default=config.BETA_EMOTION,
                        help="情绪辅助损失权重（0=不参与训练）")
    parser.add_argument("--no_multitask", action="store_true", help="强制单任务（不使用地区/情绪信息）")
    parser.add_argument("--cv", type=int, default=config.CV_FOLDS,
                        help="K 折交叉验证（>0 时启用，例如 --cv 5 或 --cv 6）")
    parser.add_argument("--pretrained", default=None,
                        help="预训练骨干权重路径（如 checkpoints/pretrained_backbone.pth）")
    args = parser.parse_args()

    if args.checkpoint_dir is None:
        args.checkpoint_dir = config.CHECKPOINT_DIR
    args.early_stop = not args.no_early_stop

    main(args)
