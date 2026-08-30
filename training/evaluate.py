"""
模型评估 — 测试集准确率、混淆矩阵、分类报告

支持单任务和多任务模型。

用法：
    python evaluate.py                                          # 使用最佳模型
    python evaluate.py --checkpoint ../checkpoints/best_model.pth
    python evaluate.py --normalize                              # 归一化混淆矩阵
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import config
from dataset import get_dataloaders
from model import build_model


def plot_confusion_matrix(cm, class_names, normalize=False, save_path=None, title="混淆矩阵"):
    """绘制混淆矩阵（文本或 matplotlib）"""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        if normalize:
            cm = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-8)

        plt.figure(figsize=(max(6, len(class_names) * 1.2), max(5, len(class_names) * 1.0)))
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f" if normalize else "d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
        )
        plt.xlabel("预测")
        plt.ylabel("真实")
        plt.title(title + (" (归一化)" if normalize else ""))
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"图片已保存: {save_path}")
        plt.show()
    except ImportError:
        print(f"\n{title} (行=真实, 列=预测):")
        header = "      " + "  ".join(f"{n:>6}" for n in class_names)
        print(header)
        for i, row in enumerate(cm):
            vals = "  ".join(f"{v:6d}" for v in row)
            print(f"{class_names[i]:>6} {vals}")


def evaluate_task(model, loader, device, task_name, label_mapping):
    """评估单个任务的准确率，返回 (accuracy, cm, (all_preds, all_targets))"""
    model.eval()
    all_preds = []
    all_targets = []

    is_multitask = hasattr(model, 'area_head')

    with torch.no_grad():
        for inputs, v_targets, a_targets, e_targets in loader:
            inputs = inputs.to(device)

            if is_multitask:
                v_out, a_out, e_out = model(inputs)

                if task_name == "vocab":
                    _, preds = v_out.max(1)
                    targets = v_targets
                elif task_name == "area":
                    if a_out is None:
                        continue
                    _, preds = a_out.max(1)
                    targets = a_targets
                elif task_name == "emotion":
                    if e_out is None:
                        continue
                    _, preds = e_out.max(1)
                    targets = e_targets
                else:
                    continue
            else:
                if task_name != "vocab":
                    continue
                outputs = model(inputs)
                _, preds = outputs.max(1)
                targets = v_targets

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.tolist())

    if not all_preds:
        return None, None, None

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    accuracy = (all_preds == all_targets).mean()

    num_classes = len(label_mapping)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_targets, all_preds):
        if t < num_classes and p < num_classes:
            cm[t, p] += 1

    return accuracy, cm, (all_preds, all_targets)


def print_class_accuracy(class_names, all_preds, all_targets, title="每类准确率"):
    """打印每类准确率"""
    print(f"\n{title}:")
    for i, name in enumerate(class_names):
        total = (all_targets == i).sum()
        correct = ((all_preds == i) & (all_targets == i)).sum()
        pct = correct / total if total > 0 else 0
        bar = "#" * int(pct * 20) + "-" * (20 - int(pct * 20))
        print(f"  {name:>8}: {correct:3d}/{total:<3d} ({pct:.2f}) {bar}")


def main(args):
    # ── 设备 ──
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"使用设备: {device}")

    # ── 加载数据 ──
    result = get_dataloaders(
        feature_root=args.feature_root,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    (
        _,
        _,
        test_loader,
        class_to_idx,
        area_to_idx,
        emotion_to_idx,
        _,
    ) = result

    class_names = [name for _, name in sorted(
        [(v, k) for k, v in class_to_idx.items()], key=lambda x: x[0]
    )]
    area_names = [name for _, name in sorted(
        [(v, k) for k, v in area_to_idx.items()], key=lambda x: x[0]
    )] if area_to_idx else []
    emotion_names = [name for _, name in sorted(
        [(v, k) for k, v in emotion_to_idx.items()], key=lambda x: x[0]
    )] if emotion_to_idx else []

    num_vocab = len(class_to_idx)
    num_areas = len(area_to_idx)
    num_emotions = len(emotion_to_idx)

    # ── 加载模型 ──
    checkpoint_path = args.checkpoint or str(
        Path(args.checkpoint_dir) / "best_model.pth"
    )

    if not Path(checkpoint_path).exists():
        print(f"错误：模型文件不存在 → {checkpoint_path}")
        print("请先运行 train.py 训练模型")
        return

    checkpoint = torch.load(checkpoint_path, map_location=device)
    ckpt_config = checkpoint.get("config", {})
    ckpt_use_multitask = ckpt_config.get("use_multitask", False)
    ckpt_num_areas = ckpt_config.get("num_areas", 0)
    ckpt_num_emotions = ckpt_config.get("num_emotions", 0)

    model, _ = build_model(
        num_vocab,
        device=device,
        num_areas=ckpt_num_areas or num_areas,
        num_emotions=ckpt_num_emotions or num_emotions,
        force_multitask=ckpt_use_multitask,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    print(f"已加载模型: {checkpoint_path}")
    print(f"  训练 epoch: {checkpoint['epoch']}")
    print(f"  验证集词类准确率: {checkpoint['val_acc']:.4f}")

    is_multitask = hasattr(model, 'area_head')

    # ── 评估各任务 ──
    print("\n===== 评估结果 =====")

    # 1) 词类
    vocab_acc, vocab_cm, vocab_details = evaluate_task(
        model, test_loader, device, "vocab", class_to_idx
    )
    if vocab_acc is not None:
        print(f"\n词类准确率: {vocab_acc:.4f}  ({int(vocab_details[0].shape[0])} 样本)")
        if vocab_cm is not None:
            plot_confusion_matrix(
                vocab_cm, class_names,
                normalize=args.normalize,
                save_path=str(Path(args.checkpoint_dir) / "confusion_matrix_vocab.png")
                if args.save_plot else None,
                title="混淆矩阵 - 词类",
            )
        print_class_accuracy(class_names, vocab_details[0], vocab_details[1], "每类准确率 (词类)")

    # 2) 地区（多任务时）
    if is_multitask and area_names:
        area_acc, area_cm, area_details = evaluate_task(
            model, test_loader, device, "area", area_to_idx
        )
        if area_acc is not None:
            print(f"\n地区准确率: {area_acc:.4f}")
            if area_cm is not None:
                plot_confusion_matrix(
                    area_cm, area_names,
                    normalize=args.normalize,
                    save_path=str(Path(args.checkpoint_dir) / "confusion_matrix_area.png")
                    if args.save_plot else None,
                    title="混淆矩阵 - 地区",
                )
            print_class_accuracy(area_names, area_details[0], area_details[1], "每类准确率 (地区)")

    # 3) 情绪（多任务时）
    if is_multitask and emotion_names:
        emo_acc, emo_cm, emo_details = evaluate_task(
            model, test_loader, device, "emotion", emotion_to_idx
        )
        if emo_acc is not None:
            print(f"\n情绪准确率: {emo_acc:.4f}")
            if emo_cm is not None:
                plot_confusion_matrix(
                    emo_cm, emotion_names,
                    normalize=args.normalize,
                    save_path=str(Path(args.checkpoint_dir) / "confusion_matrix_emotion.png")
                    if args.save_plot else None,
                    title="混淆矩阵 - 情绪",
                )
            print_class_accuracy(emotion_names, emo_details[0], emo_details[1], "每类准确率 (情绪)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="模型评估（多任务）")
    parser.add_argument("--feature_root", default=None, help="特征目录")
    parser.add_argument("--checkpoint_dir", default=None, help="模型目录")
    parser.add_argument("--checkpoint", default=None, help="指定模型文件路径")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--device", default="auto", choices=["cuda", "cpu", "auto"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_plot", action="store_true", help="保存混淆矩阵图片")
    parser.add_argument("--normalize", action="store_true", help="归一化混淆矩阵")
    args = parser.parse_args()

    if args.checkpoint_dir is None:
        args.checkpoint_dir = config.CHECKPOINT_DIR

    main(args)
