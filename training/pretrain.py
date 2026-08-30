"""
pretrain.py — 自监督预训练：遮罩帧重建 (Masked Reconstruction)

在无标签视频（如 CSY 手语库）上预训练 CNN + Transformer 骨干，
让模型学会从上下文推断被遮罩帧的特征，从而掌握"手语动作的时空规律"。

预训练完成后，骨干权重可直接迁移到下游分类任务做微调。

用法:
    # Step 1: 用 CSY 数据库（或其他视频集合）预训练
    python pretrain.py \\
        --video_dir "../training database/CSY/front" \\
        --feature_dir "../csy_features" \\
        --epochs 200

    # Step 2: 用预训练骨干初始化分类模型，再微调
    python train.py --pretrained "../checkpoints/pretrained_backbone.pth"

原理:
    随机遮罩 30% 的连续帧 → 模型通过上下文还原被遮帧 → 学到时序依赖
    该过程不依赖任何标签（不关心视频是什么词），因此可以在大量
    无标签数据上充分训练骨干网络。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent))
import config
from dataset import load_feature_matrix
from model import PretrainModel, apply_masking


class PretrainFeatureDataset(Dataset):
    """预训练数据集：加载特征 JSON，不依赖任何标签"""

    def __init__(self, feature_dir, seq_len=None):
        self.seq_len = seq_len or config.SEQ_LEN
        feature_dir = Path(feature_dir)
        self.feature_paths = sorted(feature_dir.glob("*.json"))
        if not self.feature_paths:
            # 也尝试递归搜索子目录
            self.feature_paths = sorted(feature_dir.rglob("*.json"))
        if not self.feature_paths:
            raise FileNotFoundError(
                f"{feature_dir} 下没有 .json 特征文件。\n"
                f"请先运行: python pretrain.py --video_dir <视频路径> --feature_dir {feature_dir}\n"
                f"或者先用 extract_features.py 提取特征"
            )
        print(f"  找到 {len(self.feature_paths)} 个特征文件")

    def __len__(self):
        return len(self.feature_paths)

    def __getitem__(self, idx):
        features = load_feature_matrix(str(self.feature_paths[idx]), self.seq_len)
        return torch.from_numpy(features)  # [seq_len, feature_dim]


def extract_video_features(video_dir, feature_dir, video_exts=None):
    """
    批量提取视频的 MediaPipe 骨架特征。

    复用 extract_features.py 中的 process_video 函数。
    对每个视频提取 [num_frames, 34] 的特征矩阵并缓存为 JSON。

    Args:
        video_dir: 视频目录（扁平结构，所有视频直接放在此目录下）
        feature_dir: 特征 JSON 输出目录
        video_exts: 支持的视频扩展名集合
    Returns:
        成功提取的视频数量
    """
    if video_exts is None:
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".webm", ".MP4"}

    video_dir = Path(video_dir)
    feature_dir = Path(feature_dir)
    feature_dir.mkdir(parents=True, exist_ok=True)

    video_paths = sorted([
        p for p in video_dir.iterdir()
        if p.suffix in video_exts and p.is_file()
    ])

    if not video_paths:
        print(f"  ⚠ {video_dir} 中没有找到视频文件")
        return 0

    print(f"\n===== 提取 MediaPipe 特征: {len(video_paths)} 个视频 =====")
    print(f"  来源: {video_dir}")
    print(f"  缓存: {feature_dir}")

    # 延迟导入（只在需要提取时加载 MediaPipe）
    from extract_features import process_video

    success = 0
    skipped = 0
    for i, vp in enumerate(video_paths):
        out_path = feature_dir / f"{vp.stem}.json"
        if out_path.exists():
            success += 1  # 已缓存，算成功
            continue

        try:
            result = process_video(str(vp))
            if result is None:
                skipped += 1
                continue

            features_matrix, metadata, _ = result
            if features_matrix.shape[0] < config.SEQ_LEN // 2:
                # 帧数太少，无法提取有意义的时序信息
                skipped += 1
                continue

            # 序列化保存（与 extract_features.py 格式一致）
            data = {
                "metadata": metadata,
                "feature_dim": features_matrix.shape[1],
                "num_frames": features_matrix.shape[0],
                "frames": [
                    {
                        "frame_idx": j,
                        "feature_vector": features_matrix[j].tolist(),
                        "has_face": True,
                        "has_hands": True,
                        "has_pose": True,
                    }
                    for j in range(features_matrix.shape[0])
                ],
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            success += 1

        except Exception as e:
            print(f"  ⚠ 跳过 {vp.name}: {e}")
            skipped += 1

        # 进度报告
        if (i + 1) % 5 == 0 or i == len(video_paths) - 1:
            print(f"  进度: {i + 1:3d}/{len(video_paths)}  |  成功: {success}  |  跳过: {skipped}")

    print(f"特征提取完成: {success}/{len(video_paths)} 个视频成功\n")
    return success


def train_pretrain(args):
    """自监督预训练主循环"""
    # ── 设备 ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ── Step 1: 特征提取（如果提供了视频目录且特征尚未提取）──
    if args.video_dir and os.path.isdir(args.video_dir):
        extract_video_features(args.video_dir, args.feature_dir)
    elif not os.path.isdir(args.feature_dir) or not list(Path(args.feature_dir).glob("*.json")):
        print(f"\n⚠ 特征目录 {args.feature_dir} 为空或不存在。")
        print(f"  请先提取特征: python pretrain.py --video_dir <视频路径> --feature_dir {args.feature_dir}")
        return

    # ── Step 2: 加载特征 ──
    print(f"\n===== 加载预训练特征 =====")
    print(f"  特征目录: {args.feature_dir}")
    dataset = PretrainFeatureDataset(args.feature_dir, seq_len=config.SEQ_LEN)

    if len(dataset) < 2:
        print(f"⚠ 有效特征文件不足 ({len(dataset)})，跳过预训练")
        return

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=(len(dataset) >= args.batch_size * 2),
    )
    print(f"  数据集大小: {len(dataset)} 个样本")
    print(f"  每批: {args.batch_size}  |  批次: {len(loader)}")

    # ── Step 3: 构建模型 ──
    model = PretrainModel(
        input_dim=config.FEATURE_DIM,
        seq_len=config.SEQ_LEN,
        d_model=config.D_MODEL,
        nhead=config.NHEAD,
        num_layers=config.NUM_ENCODER_LAYERS,
        dim_feedforward=config.DIM_FEEDFORWARD,
        dropout=config.DROPOUT,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n预训练模型: {total_params:,} 总参数 ({trainable_params:,} 可训练)")

    # ── Step 4: 优化器与损失 ──
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_step, gamma=args.lr_gamma,
    )
    criterion = nn.MSELoss()

    best_loss = float("inf")
    patience_counter = 0

    # ── Step 5: 训练循环 ──
    print(f"\n===== 自监督预训练（遮罩重建）=====")
    print(f"  遮罩比例: {args.mask_ratio * 100:.0f}% 连续帧")
    print(f"  最大 epoch: {args.epochs}  |  早停 patience: {args.patience}")
    print(f"  学习率: {args.lr}  |  权重衰减: {args.weight_decay}")
    print("-" * 60)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        epoch_start_time = time.time()

        for batch in loader:
            features = batch.to(device)  # [B, seq_len, feature_dim]

            # 随机遮罩
            masked, mask = apply_masking(features, mask_ratio=args.mask_ratio)

            # 前向：重建被遮帧
            reconstructed = model(masked)  # [B, seq_len, feature_dim]

            # 只在被遮罩位置计算损失
            loss = criterion(reconstructed[mask], features[mask])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)

        # 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0

            # 只保存骨干权重（不保存解码器）
            backbone_state = {}
            for k, v in model.state_dict().items():
                if k.startswith("cnn_front.") or k.startswith("pos_encoder.") or k.startswith("transformer."):
                    backbone_state[k] = v

            os.makedirs(os.path.dirname(args.output), exist_ok=True)
            torch.save(backbone_state, args.output)
            saved_mark = "  [saved]"
        else:
            patience_counter += 1
            saved_mark = ""

        # 进度输出
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs or saved_mark:
            elapsed = time.time() - epoch_start_time
            print(
                f"Epoch {epoch:4d}/{args.epochs}  "
                f"Loss: {avg_loss:.6f}  "
                f"(best: {best_loss:.6f})  "
                f"lr: {optimizer.param_groups[0]['lr']:.2e}  "
                f"{elapsed:.1f}s"
                f"{saved_mark}"
            )

        # 早停
        if args.patience > 0 and patience_counter >= args.patience:
            print(f"\n早停触发！连续 {args.patience} 个 epoch 无改善。")
            break

    # ── 完成 ──
    output_path = os.path.abspath(args.output)
    print(f"\n{'=' * 60}")
    print(f"预训练完成！")
    print(f"  最佳重建损失: {best_loss:.6f}")
    print(f"  骨干权重已保存: {output_path}")
    print(f"\n接下来微调分类模型:")
    print(f"  python train.py --pretrained \"{output_path}\"")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="自监督预训练：遮罩帧重建 (Masked Reconstruction)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  # 用 CSY 数据库预训练（50 个手语视频）:\n"
            '  python pretrain.py --video_dir "../training database/CSY/front" \\\n'
            '      --feature_dir "../csy_features" --epochs 200\n\n'
            "  # 如果特征已提取好，跳过 --video_dir:\n"
            "  python pretrain.py --feature_dir ../csy_features --epochs 200\n\n"
            "  # 用你自己的视频集合预训练:\n"
            "  python pretrain.py --video_dir <你的视频目录> --feature_dir <缓存目录>\n\n"
            "  # 微调（pretrain.py 完成后执行）:\n"
            '  python train.py --pretrained "../checkpoints/pretrained_backbone.pth"'
        ),
    )

    # 路径参数
    parser.add_argument("--video_dir", default=None,
                        help="原始视频目录（如 CSY 手语库路径），为空则跳过特征提取")
    parser.add_argument("--feature_dir", default=os.path.join(
        os.path.dirname(__file__), "..", "csy_features"
    ), help="特征 JSON 缓存目录（自动提取并缓存）")
    parser.add_argument("--output", default=os.path.join(
        os.path.dirname(__file__), "..", "checkpoints", "pretrained_backbone.pth"
    ), help="预训练骨干权重保存路径")

    # 训练参数
    parser.add_argument("--epochs", type=int, default=config.PRETRAIN_EPOCHS,
                        help=f"预训练轮数（默认 {config.PRETRAIN_EPOCHS}）")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lr_step", type=int, default=50)
    parser.add_argument("--lr_gamma", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=15,
                        help="早停耐心值（0=不早停）")

    # 遮罩参数
    parser.add_argument("--mask_ratio", type=float, default=config.PRETRAIN_MASK_RATIO,
                        help=f"遮罩比例（默认 {config.PRETRAIN_MASK_RATIO} = 遮罩 30%% 的帧）")

    # 其他
    parser.add_argument("--num_workers", type=int, default=0)

    args = parser.parse_args()

    # 统一路径格式
    for attr in ["video_dir", "feature_dir", "output"]:
        val = getattr(args, attr)
        if val is not None:
            setattr(args, attr, os.path.normpath(val))

    train_pretrain(args)
