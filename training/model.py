"""
CNN + Transformer 时序分类模型（支持单任务 / 多任务）

架构：
  ┌─ CNN 前端：Conv1D × 2，沿时间维度提取局部模式
  ├─ PositionalEncoding：注入帧位置信息
  ├─ TransformerEncoder：多头自注意力建模帧间依赖
  ├─ 词类分类头（主任务）
  ├─ 地区分类头（辅助任务，可选）
  └─ 情绪分类头（辅助任务，可选）

单任务模式: 输出 [batch, num_vocab]
多任务模式: 输出 (vocab_logits, area_logits, emotion_logits)
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class PositionalEncoding(nn.Module):
    """位置编码（正弦+余弦），为 Transformer 提供帧序信息"""

    def __init__(self, d_model, max_len=128, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class CNNFrontend(nn.Module):
    """
    Conv1D × 2 + 线性投影 → d_model

    沿时间维度做卷积，提取局部时序模式。
    使用 same padding 保持序列长度不变。
    """

    def __init__(self, input_dim, d_model=32):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(input_dim, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Linear(32, d_model)

    def forward(self, x):
        # x: [batch, seq_len, input_dim] → [batch, seq_len, d_model]
        x = x.permute(0, 2, 1)  # [batch, input_dim, seq_len]
        x = self.conv1(x)       # [batch, 32, seq_len]
        x = self.conv2(x)       # [batch, 64, seq_len]
        x = x.permute(0, 2, 1)  # [batch, seq_len, 64]
        x = self.proj(x)        # [batch, seq_len, d_model]
        return x


class SignLanguageModel(nn.Module):
    """
    多模态手语识别模型：CNN + Transformer

    单任务版本：仅预测词类。
    参数可通过 config 或构造函数参数覆盖。
    """

    def __init__(
        self,
        num_classes=None,
        input_dim=None,
        seq_len=None,
        d_model=None,
        nhead=None,
        num_layers=None,
        dim_feedforward=None,
        dropout=None,
    ):
        super().__init__()
        num_classes = num_classes or config.NUM_CLASSES
        input_dim = input_dim or config.FEATURE_DIM
        seq_len = seq_len or config.SEQ_LEN
        d_model = d_model or config.D_MODEL
        nhead = nhead or config.NHEAD
        num_layers = num_layers or config.NUM_ENCODER_LAYERS
        dim_feedforward = dim_feedforward or config.DIM_FEEDFORWARD
        dropout = dropout or config.DROPOUT

        self.input_dim = input_dim
        self.d_model = d_model
        self.seq_len = seq_len

        # 共享骨干
        self.cnn_front = CNNFrontend(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len + 4, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, input_dim]
        Returns:
            logits: [batch, num_classes]
        """
        x = self.cnn_front(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = x.mean(dim=1)  # 全局平均池化
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits


class MultiTaskModel(nn.Module):
    """
    多任务手语识别模型：共享骨干 + 三个分类头

    架构:
        Input → CNN → Transformer → VocabHead (主任务)
                                   → AreaHead (辅助)
                                   → EmotionHead (辅助)

    若 num_areas < 2，area_head 返回 None；
    若 num_emotions < 2，emotion_head 返回 None。
    """

    def __init__(
        self,
        num_vocab=None,
        num_areas=0,
        num_emotions=0,
        input_dim=None,
        seq_len=None,
        d_model=None,
        nhead=None,
        num_layers=None,
        dim_feedforward=None,
        dropout=None,
    ):
        super().__init__()
        num_vocab = num_vocab or config.NUM_CLASSES
        input_dim = input_dim or config.FEATURE_DIM
        seq_len = seq_len or config.SEQ_LEN
        d_model = d_model or config.D_MODEL
        nhead = nhead or config.NHEAD
        num_layers = num_layers or config.NUM_ENCODER_LAYERS
        dim_feedforward = dim_feedforward or config.DIM_FEEDFORWARD
        dropout = dropout or config.DROPOUT

        self.num_vocab = num_vocab
        self.num_areas = num_areas
        self.num_emotions = num_emotions
        self.d_model = d_model

        # ── 共享骨干 ──
        self.cnn_front = CNNFrontend(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len + 4, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)

        # ── 三个分类头 ──
        self.vocab_head = nn.Linear(d_model, num_vocab)
        if num_areas >= 2:
            self.area_head = nn.Linear(d_model, num_areas)
        else:
            self.area_head = None
        if num_emotions >= 2:
            self.emotion_head = nn.Linear(d_model, num_emotions)
        else:
            self.emotion_head = None

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, input_dim]
        Returns:
            vocab_logits: [batch, num_vocab]
            area_logits:  [batch, num_areas] 或 None
            emotion_logits: [batch, num_emotions] 或 None
        """
        x = self.cnn_front(x)      # [batch, seq_len, d_model]
        x = self.pos_encoder(x)
        x = self.transformer(x)    # [batch, seq_len, d_model]
        x = x.mean(dim=1)          # [batch, d_model]
        x = self.dropout(x)

        vocab_out = self.vocab_head(x)
        area_out = self.area_head(x) if self.area_head is not None else None
        emotion_out = self.emotion_head(x) if self.emotion_head is not None else None

        return vocab_out, area_out, emotion_out


class PretrainModel(nn.Module):
    """自监督预训练模型：遮罩帧重建任务

    共享 CNN + Transformer 骨干，用解码器将隐向量映射回原始特征空间。
    预训练完成后只保留骨干权重，迁移到 SignLanguageModel 做微调。
    """

    def __init__(self, input_dim=34, seq_len=64, d_model=32, nhead=2,
                 num_layers=1, dim_feedforward=64, dropout=0.5):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len

        # 共享骨干（与 SignLanguageModel 完全一致）
        self.cnn_front = CNNFrontend(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len + 4, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 解码器：隐向量 → 原始特征
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(inplace=True),
            nn.Linear(d_model * 2, input_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, input_dim]
        Returns:
            reconstructed: [batch, seq_len, input_dim]
        """
        x = self.cnn_front(x)       # [B, L, d_model]
        x = self.pos_encoder(x)
        x = self.transformer(x)     # [B, L, d_model]
        x = self.decoder(x)         # [B, L, input_dim]
        return x


def apply_masking(features, mask_ratio=0.3):
    """
    对批量特征施加随机连续帧遮罩。

    Args:
        features: [B, L, D] 张量
        mask_ratio: 遮罩比例（默认遮罩 30% 的连续帧）
    Returns:
        masked: [B, L, D] 遮罩后的特征（遮罩位置置零）
        mask: [B, L] bool 张量，True=被遮罩的位置
    """
    B, L, D = features.shape
    device = features.device
    mask = torch.zeros(B, L, dtype=torch.bool, device=device)
    mask_len = max(1, int(L * mask_ratio))

    for i in range(B):
        start = torch.randint(0, max(1, L - mask_len + 1), (1,)).item()
        mask[i, start:start + mask_len] = True

    masked = features.clone()
    masked[mask] = 0.0
    return masked, mask


def load_pretrained_backbone(model, pretrained_path, device):
    """
    加载预训练骨干权重到任务模型。

    只加载 cnn_front、pos_encoder、transformer 三个模块的权重，
    不加载分类头（避免形状不匹配）。
    """
    print(f"\n加载预训练骨干: {pretrained_path}")
    pretrained_dict = torch.load(pretrained_path, map_location=device, weights_only=False)

    backbone_keys = {}
    for k, v in pretrained_dict.items():
        if k.startswith("cnn_front.") or k.startswith("pos_encoder.") or k.startswith("transformer."):
            backbone_keys[k] = v

    missing, unexpected = model.load_state_dict(backbone_keys, strict=False)
    print(f"  加载了 {len(backbone_keys)} 个骨干权重")
    print(f"  跳过: {len(unexpected)} 个不匹配的键（分类头等）")


def build_model(num_classes, device=None, num_areas=0, num_emotions=0, force_multitask=False, pretrained_path=None):
    """
    便捷工厂函数：根据配置自动选择单任务或多任务模型。

    Args:
        num_classes: 词类数量
        num_areas: 地区类别数（≥2 才启用地区头）
        num_emotions: 情绪类别数（≥2 才启用情绪头）
        force_multitask: 强制使用多任务架构（即使 aux 头只有 1 类）
        pretrained_path: 预训练骨干权重路径（可选）

    如果 num_areas < 2 且 num_emotions < 2，使用 SignLanguageModel（纯单任务）。
    否则使用 MultiTaskModel。
    """
    device = device or config.DEVICE
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    use_multitask = (
        (config.USE_MULTITASK and (num_areas >= 2 or num_emotions >= 2))
        or force_multitask
    )

    if use_multitask:
        model = MultiTaskModel(
            num_vocab=num_classes,
            num_areas=num_areas,
            num_emotions=num_emotions,
        )
        model_type = "多任务"
    else:
        model = SignLanguageModel(num_classes=num_classes)
        model_type = "单任务"

    model = model.to(device)

    # 可选：加载预训练骨干权重
    if pretrained_path is not None and os.path.exists(pretrained_path):
        load_pretrained_backbone(model, pretrained_path, device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n模型构建完成 [{model_type}]")
    print(f"  设备: {device}")
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")

    if use_multitask:
        print(
            f"  架构: CNN({config.FEATURE_DIM}→32) + Transformer"
            f"(d_model={config.D_MODEL}, nhead={config.NHEAD})"
            f"\n         ├─ VocabHead({num_classes}类)"
        )
        if num_areas >= 2:
            print(f"         ├─ AreaHead({num_areas}地区)")
        if num_emotions >= 2:
            print(f"         └─ EmotionHead({num_emotions}情绪)")
    else:
        print(
            f"  架构: CNN({config.FEATURE_DIM}→32) + Transformer"
            f"(d_model={config.D_MODEL}, nhead={config.NHEAD})"
            f" → {num_classes}类"
        )

    return model, device


if __name__ == "__main__":
    # 测试单任务前向
    print("--- 单任务测试 ---")
    model, _ = build_model(5, device="cpu")
    dummy = torch.randn(2, config.SEQ_LEN, config.FEATURE_DIM)
    out = model(dummy)
    print(f"输入 {tuple(dummy.shape)} → 输出 {tuple(out.shape)}")

    # 测试多任务前向
    print("\n--- 多任务测试 ---")
    mt_model, _ = build_model(5, device="cpu", num_areas=3, num_emotions=4, force_multitask=True)
    v_out, a_out, e_out = mt_model(dummy)
    print(f"输入 {tuple(dummy.shape)} →")
    print(f"  vocab:   {tuple(v_out.shape)}")
    print(f"  area:    {tuple(a_out.shape) if a_out is not None else 'None'}")
    print(f"  emotion: {tuple(e_out.shape) if e_out is not None else 'None'}")
