"""
训练配置 — 所有可调参数集中管理
"""
import os

# ─── 路径配置 ───────────────────────────────────
# 原始视频目录：每个词一个子文件夹，里面放 .mp4/.avi/.mov 等
VIDEO_ROOT = os.path.join(os.path.dirname(__file__), "..", "training_videos")
VIDEO_ROOT = os.path.normpath(VIDEO_ROOT)

# 特征 JSON 输出目录（自动创建）
FEATURE_ROOT = os.path.join(os.path.dirname(__file__), "..", "training_data")
FEATURE_ROOT = os.path.normpath(FEATURE_ROOT)

# 模型保存目录（自动创建）
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
CHECKPOINT_DIR = os.path.normpath(CHECKPOINT_DIR)

# ─── Collector 采集器输出路径（供 prepare_training_data.py 使用）───
COLLECTOR_UPLOAD_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "uploads")
)
COLLECTOR_DATA_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "data")
)

# 元数据索引文件（由 prepare_training_data.py 生成）
METADATA_INDEX_PATH = os.path.join(VIDEO_ROOT, "metadata_index.json")

# 支持的视频扩展名
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".webm"}

# ─── 序列处理 ───────────────────────────────────
SEQ_LEN = 64               # 统一序列长度（帧数）
FEATURE_DIM = 34           # 每帧特征维度（由 frame_to_vector 决定）

# ─── 模型架构（CNN + Transformer）────────────────
D_MODEL = 32               # Transformer 输入/输出维度（缩小防过拟合）
NHEAD = 2                  # 多头注意力头数
NUM_ENCODER_LAYERS = 1     # TransformerEncoder 层数（1层足够小数据）
DIM_FEEDFORWARD = 64       # FFN 隐藏层维度
DROPOUT = 0.5              # Dropout 比率（加大正则化）

# ─── 数据增强 ──────────────────────────────────
USE_AUGMENTATION = True    # 是否启用特征空间数据增强
AUGMENT_COPIES = 0         # 训练集额外增强视图数；0=不扩增样本数
AUG_NOISE_STD = 0.02       # 高斯噪声标准差（模拟MediaPipe抖动）
AUG_TIME_MASK_LEN = 8      # 时间遮蔽长度（帧数）
AUG_MAGNITUDE_STD = 0.1    # 幅度扰动标准差（模拟动作幅度变化）
AUG_TIME_WARP_RATIO = 0.0  # 时间缩放比例；>0 需要 scipy

# ─── 交叉验证 ──────────────────────────────────
CV_FOLDS = 0               # 0=普通拆分, >0=K折交叉验证
                            # 交叉验证能更诚实地评估小样本性能

# ─── 自监督预训练（可选）────────────────────────
PRETRAIN_MASK_RATIO = 0.3  # 遮罩比例（用于遮罩重建任务）
PRETRAIN_EPOCHS = 200      # 预训练轮数

# ─── 多任务学习 ─────────────────────────────────
USE_MULTITASK = False       # 是否启用多任务（地区+情绪辅助头）
ALPHA_AREA = 0.3           # 地区辅助损失权重（0 表示不参与训练）
BETA_EMOTION = 0.2         # 情绪辅助损失权重（0 表示不参与训练）

# ─── 训练参数 ───────────────────────────────────
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3        # AdamW 权重衰减（增大L2正则化）
LR_STEP = 20               # 学习率衰减步长（epoch）
LR_GAMMA = 0.1             # 学习率衰减系数
PATIENCE = 20              # 早停耐心值（模型小了，多给点时间收敛）

# ─── 数据拆分 ───────────────────────────────────
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
STRATIFIED_SPLIT = True    # 分层拆分（保证各类在训练/验证/测试集中比例一致）
                             # 小样本情况下启用此选项更可靠

# ─── 设备 ──────────────────────────────────────
DEVICE = "cuda"  # "cuda" / "cpu" / "auto"
