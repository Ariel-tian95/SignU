"""
PyTorch Dataset / DataLoader — 加载 JSON 特征文件构建序列化数据集

支持单任务（纯词类）和多任务（词类 + 地区 + 情绪）。

数据流：
  1. 扫描 feature_root 下子目录 → 发现词类
  2. 若存在 metadata_index.json，同时加载地区/情绪标签
  3. 加载每个 JSON 的 feature_vector → 拼成 [seq_len, feature_dim] 矩阵
  4. 统一序列长度（padding / 截断）
  5. 返回 (features, vocab_label, area_label, emotion_label)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

sys.path.insert(0, str(Path(__file__).parent))
import config


class FeatureAugmentation:
    """
    特征空间数据增强（Online，在 CPU 上对 numpy 数组操作）

    针对 34 维 MediaPipe 骨架特征的物理意义设计：
      - 噪声模拟检测抖动
      - 幅度扰动模拟动作强弱
      - 时间遮蔽提高鲁棒性
      - 时间缩放模拟动作快慢

    用法: 作为 Dataset 的 transform 参数传入，仅在训练集启用。
    """

    def __init__(self, noise_std=0.02, time_mask_len=8, magnitude_std=0.1, time_warp_ratio=0.1):
        self.noise_std = noise_std
        self.time_mask_len = time_mask_len
        self.magnitude_std = magnitude_std
        self.time_warp_ratio = time_warp_ratio

    def __call__(self, features):
        """
        Args:
            features: np.ndarray [seq_len, dim] float32
        Returns:
            np.ndarray [seq_len, dim] float32
        """
        L, D = features.shape

        # 1. 高斯噪声（模拟 MediaPipe 关键点检测的抖动）
        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std, features.shape).astype(np.float32)
            features = features + noise

        # 2. 幅度扰动（模拟动作幅度大小变化）
        if self.magnitude_std > 0:
            scale = np.random.normal(1.0, self.magnitude_std, (1, D)).astype(np.float32)
            scale = np.clip(scale, 0.5, 1.5)  # 限制幅度范围
            features = features * scale

        # 3. 时间遮蔽（随机遮罩连续帧——类似 Cutout 的时序版本）
        if self.time_mask_len > 0 and L > self.time_mask_len * 2:
            mask_len = min(self.time_mask_len, L // 4)  # 不超过 1/4 长度
            start = np.random.randint(0, L - mask_len)
            features[start:start + mask_len] = 0.0

        # 4. 时间缩放（通过插值模拟动作快慢）
        if self.time_warp_ratio > 0 and L > 10:
            import scipy.interpolate  # lazy import
            old_len = L
            scale_factor = 1.0 + np.random.uniform(-self.time_warp_ratio, self.time_warp_ratio)
            new_len = max(10, int(L * scale_factor))
            x_old = np.linspace(0, 1, old_len)
            x_new = np.linspace(0, 1, new_len)
            warped = np.zeros((new_len, D), dtype=np.float32)
            for d in range(D):
                f = scipy.interpolate.interp1d(x_old, features[:, d], kind='linear',
                                                bounds_error=False, fill_value=(features[0, d], features[-1, d]))
                warped[:, d] = f(x_new)
            # 再缩回到原始长度
            x_warp = np.linspace(0, 1, new_len)
            x_target = np.linspace(0, 1, old_len)
            features = np.zeros((old_len, D), dtype=np.float32)
            for d in range(D):
                f = scipy.interpolate.interp1d(x_warp, warped[:, d], kind='linear',
                                                bounds_error=False, fill_value=(warped[0, d], warped[-1, d]))
                features[:, d] = f(x_target)

        return features.astype(np.float32)


def load_feature_matrix(json_path, seq_len=None):
    """
    从单个 JSON 加载特征矩阵，统一到固定长度。

    返回:
        features: np.ndarray [seq_len, FEATURE_DIM]
    """
    seq_len = seq_len or config.SEQ_LEN
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data["frames"]
    n = len(frames)

    mat = np.array([f["feature_vector"] for f in frames], dtype=np.float32)
    dim = mat.shape[1]

    if n >= seq_len:
        # 从中间截取（手势一般在视频中间）
        start = (n - seq_len) // 2
        return mat[start : start + seq_len]
    else:
        # 不足 → 前补零（末尾对齐）
        padded = np.zeros((seq_len, dim), dtype=np.float32)
        padded[seq_len - n :] = mat
        return padded


def load_metadata_index(metadata_path=None):
    """
    加载 metadata_index.json，返回 dict 或 None。

    键格式: "<vocab>/<video_stem>"  →  {"area": "...", "emotion": "..."}
    """
    if metadata_path is None:
        metadata_path = config.METADATA_INDEX_PATH

    path = Path(metadata_path)
    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def discover_classes(feature_root=None):
    """
    扫描目录，自动发现词类和样本路径。

    返回:
        class_to_idx: dict {词: id}
        samples: list of (json_path, vocab_label_id)
    """
    feature_root = Path(feature_root or config.FEATURE_ROOT)
    if not feature_root.exists():
        raise FileNotFoundError(f"特征目录不存在: {feature_root}\n请先运行 extract_features.py")

    class_dirs = sorted(
        [d for d in feature_root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    )
    if not class_dirs:
        raise FileNotFoundError(
            f"{feature_root} 下没有子目录，请先运行 extract_features.py"
        )

    class_to_idx = {}
    samples = []
    for cls_dir in class_dirs:
        word = cls_dir.name
        if word not in class_to_idx:
            class_to_idx[word] = len(class_to_idx)
        label = class_to_idx[word]

        json_files = sorted(cls_dir.glob("*.json"))
        for jf in json_files:
            samples.append((str(jf), label))

    return class_to_idx, samples


class SignLanguageDataset(Dataset):
    """PyTorch Dataset：加载特征 JSON，返回多任务标签"""

    def __init__(
        self,
        samples,
        class_to_idx,
        seq_len=None,
        transform=None,
        metadata_index=None,
        area_to_idx=None,
        emotion_to_idx=None,
    ):
        """
        Args:
            samples: list of (json_path, vocab_label_id)
            class_to_idx: dict {词: id}
            seq_len: 统一序列长度
            transform: 可选的数据增强函数
            metadata_index: dict 或 None
            area_to_idx: dict {地区: id}
            emotion_to_idx: dict {情绪: id}
        """
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.idx_to_class = {v: k for k, v in class_to_idx.items()}
        self.seq_len = seq_len or config.SEQ_LEN
        self.transform = transform

        self.metadata_index = metadata_index
        self.area_to_idx = area_to_idx or {}
        self.emotion_to_idx = emotion_to_idx or {}

    def __len__(self):
        return len(self.samples)

    def _lookup_metadata(self, json_path):
        """
        从 metadata_index 查找 (area_label, emotion_label)。

        键 = <词类>/<视频主名>（不带扩展名）
        metadata_index 不存在或找不到 → 返回 (0, 0)
        """
        if self.metadata_index is None:
            return 0, 0

        path = Path(json_path)
        vocab = path.parent.name
        stem = path.stem
        key = f"{vocab}/{stem}"

        entry = self.metadata_index.get(key)
        if entry is None:
            # 模糊匹配：只按 stem 搜索（兼容旧数据或手动整理的数据）
            for k, v in self.metadata_index.items():
                if k.endswith(f"/{stem}"):
                    entry = v
                    break

        if entry is None:
            return 0, 0

        area = entry.get("area", "")
        emotion = entry.get("emotion", "")

        area_label = self.area_to_idx.get(area, 0)
        emotion_label = self.emotion_to_idx.get(emotion, 0)
        return area_label, emotion_label

    def __getitem__(self, idx):
        json_path, vocab_label = self.samples[idx]
        features = load_feature_matrix(json_path, self.seq_len)  # [seq_len, dim]

        if self.transform:
            features = self.transform(features)

        tensor = torch.from_numpy(features)  # [seq_len, feature_dim]

        # 多任务标签
        area_label, emotion_label = self._lookup_metadata(json_path)

        return tensor, vocab_label, area_label, emotion_label

    @property
    def num_classes(self):
        return len(self.class_to_idx)


class AugmentedSubset(torch.utils.data.Subset):
    """
    训练集子集包装器：只对训练集施加数据增强，验证/测试集不变。

    配合 random_split 使用——将训练集索引包装为 AugmentedSubset，
    其他子集保持为普通 Subset（无增强）。
    """

    def __init__(self, dataset, indices, transform=None):
        super().__init__(dataset, indices)
        self.transform = transform

    def __getitem__(self, idx):
        features, vocab_label, area_label, emotion_label = super().__getitem__(idx)
        if self.transform:
            features_np = features.numpy()  # [seq_len, dim]
            features_np = self.transform(features_np)
            features = torch.from_numpy(features_np)
        return features, vocab_label, area_label, emotion_label

    def __getitems__(self, indices):
        """PyTorch 要求 Subclass 重写 __getitem__ 时必须也覆盖 __getitems__"""
        return [self.__getitem__(idx) for idx in indices]


class RepeatedAugmentedSubset(torch.utils.data.Subset):
    """
    训练集增强视图包装器。

    不写入新的 JSON 文件，只在 Dataset 层把训练样本扩展为：
      原样本 + augment_copies 个随机增强视图。
    验证集和测试集不使用这个包装器，避免数据泄漏。
    """

    def __init__(self, dataset, indices, transform=None, augment_copies=0):
        super().__init__(dataset, indices)
        self.transform = transform
        self.augment_copies = max(0, int(augment_copies))
        self.repeat = 1 + self.augment_copies

    def __len__(self):
        return len(self.indices) * self.repeat

    def __getitem__(self, idx):
        base_pos = idx // self.repeat
        view_id = idx % self.repeat
        dataset_idx = self.indices[base_pos]
        features, vocab_label, area_label, emotion_label = self.dataset[dataset_idx]
        if self.transform and view_id > 0:
            features_np = features.numpy()
            features_np = self.transform(features_np)
            features = torch.from_numpy(features_np)
        return features, vocab_label, area_label, emotion_label

    def __getitems__(self, indices):
        return [self.__getitem__(idx) for idx in indices]


def get_dataloaders(
    feature_root=None,
    batch_size=None,
    train_ratio=None,
    val_ratio=None,
    test_ratio=None,
    shuffle=True,
    num_workers=0,
    seed=42,
    metadata_index=None,
    augment_copies=None,
):
    """
    创建训练/验证/测试 DataLoader。

    若 metadata_index 存在，自动启用多任务标签。

    返回:
        train_loader, val_loader, test_loader,
        class_to_idx, area_to_idx, emotion_to_idx, metadata_index
    """
    batch_size = batch_size or config.BATCH_SIZE
    augment_copies = config.AUGMENT_COPIES if augment_copies is None else augment_copies
    train_ratio = train_ratio or config.TRAIN_RATIO
    val_ratio = val_ratio or config.VAL_RATIO
    test_ratio = test_ratio or config.TEST_RATIO

    class_to_idx, samples = discover_classes(feature_root)

    # ── 加载 metadata_index ──
    if metadata_index is None:
        metadata_index = load_metadata_index()

    area_to_idx = {}
    emotion_to_idx = {}

    if metadata_index is not None:
        all_areas = set()
        all_emotions = set()
        for entry in metadata_index.values():
            if "area" in entry and entry["area"]:
                all_areas.add(entry["area"])
            if "emotion" in entry and entry["emotion"]:
                all_emotions.add(entry["emotion"])

        area_to_idx = {a: i for i, a in enumerate(sorted(all_areas))} if all_areas else {"unknown": 0}
        emotion_to_idx = {e: i for i, e in enumerate(sorted(all_emotions))} if all_emotions else {"none": 0}

    dataset = SignLanguageDataset(
        samples,
        class_to_idx,
        metadata_index=metadata_index,
        area_to_idx=area_to_idx,
        emotion_to_idx=emotion_to_idx,
    )

    n = len(dataset)
    if n < 3:
        raise ValueError(
            f"样本数太少 ({n})，至少需要 3 个样本才能拆分训练/验证/测试集。"
        )

    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    n_train = n - n_val - n_test
    if n_train < 1:
        n_train = 1
        if n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1

    multitask_info = ""
    if metadata_index is not None:
        multitask_info = (
            f"  地区({len(area_to_idx)}): {list(area_to_idx.keys())}"
            f"\n  情绪({len(emotion_to_idx)}): {list(emotion_to_idx.keys())}"
        )

    split_mode = "分层拆分" if config.STRATIFIED_SPLIT else "随机拆分"
    print(f"\n数据集拆分 ({split_mode}): 共 {n} 样本")
    print(f"词类 ({len(class_to_idx)}): {list(class_to_idx.keys())}")
    if multitask_info:
        print(multitask_info)

    # ── 拆分：支持分层拆分和随机拆分两种模式 ──
    if config.STRATIFIED_SPLIT:
        # 分层拆分：按类别比例分配，保证每个集合中各类别比例一致
        all_indices = list(range(n))
        # 按类别分组
        class_buckets = {}
        for idx in all_indices:
            _, label = samples[idx]
            class_buckets.setdefault(label, []).append(idx)

        train_idx, val_idx, test_idx = [], [], []
        for label, indices in class_buckets.items():
            n_class = len(indices)
            n_test_c = max(1, int(n_class * test_ratio))
            n_val_c = max(1, int(n_class * val_ratio))
            n_train_c = n_class - n_val_c - n_test_c

            # 保证至少有 1 个训练样本
            if n_train_c < 1:
                n_train_c = 1
                if n_test_c > 1:
                    n_test_c -= 1
                elif n_val_c > 1:
                    n_val_c -= 1

            rng = np.random.RandomState(seed + hash(label) % 10000)
            shuffled = indices.copy()
            rng.shuffle(shuffled)

            train_idx.extend(shuffled[:n_train_c])
            val_idx.extend(shuffled[n_train_c:n_train_c + n_val_c])
            test_idx.extend(shuffled[n_train_c + n_val_c:])

        # 每类内部打散后再整体打乱训练集（防止同类样本连续出现）
        rng_train = np.random.RandomState(seed + 9999)
        rng_train.shuffle(train_idx)
        assert len(train_idx) + len(val_idx) + len(test_idx) == n, \
            f"分层拆分总数不匹配: {len(train_idx)} + {len(val_idx)} + {len(test_idx)} != {n}"

        print(f"  分层拆分: 训练 {len(train_idx)} / 验证 {len(val_idx)} / 测试 {len(test_idx)}")
    else:
        # 普通随机拆分（备选）
        generator = torch.Generator().manual_seed(seed)
        _, val_subset, test_subset = random_split(
            dataset, [n_train, n_val, n_test], generator=generator
        )
        train_idx = list(range(len(dataset)))
        val_idx = val_subset.indices
        test_idx = test_subset.indices

    # ── 只对训练集施加数据增强（验证/测试集保持原始数据）──
    if config.USE_AUGMENTATION:
        aug = FeatureAugmentation(
            noise_std=config.AUG_NOISE_STD,
            time_mask_len=config.AUG_TIME_MASK_LEN,
            magnitude_std=config.AUG_MAGNITUDE_STD,
            time_warp_ratio=config.AUG_TIME_WARP_RATIO,
        )
        train_subset = RepeatedAugmentedSubset(
            dataset, train_idx, transform=aug, augment_copies=augment_copies
        )
    else:
        train_subset = RepeatedAugmentedSubset(
            dataset, train_idx, transform=None, augment_copies=0
        )
    val_subset = AugmentedSubset(dataset, val_idx, transform=None)
    test_subset = AugmentedSubset(dataset, test_idx, transform=None)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        class_to_idx,
        area_to_idx,
        emotion_to_idx,
        metadata_index,
    )


def get_cv_dataloaders(
    feature_root=None,
    batch_size=None,
    num_folds=5,
    shuffle=True,
    num_workers=0,
    seed=42,
    metadata_index=None,
    augment_copies=None,
):
    """
    K 折交叉验证 DataLoader 生成器。

    对每个 fold，yield (train_loader, val_loader, fold_idx)。

    K 折交叉验证能更诚实地评估小样本性能：
      - 每个样本都被用作验证集恰好一次
      - 最终报告的准确率是 K 个 fold 的平均值
      - 避免因单次随机拆分带来的运气成分

    对于每类 6 个样本，建议:
      - 3-fold: 每类 4 训练 / 2 验证
      - 6-fold (Leave-One-Out): 每类 5 训练 / 1 验证
    """
    batch_size = batch_size or config.BATCH_SIZE
    augment_copies = config.AUGMENT_COPIES if augment_copies is None else augment_copies

    class_to_idx, samples = discover_classes(feature_root)

    if metadata_index is None:
        metadata_index = load_metadata_index()

    # ── 按类别分层：将每个类的样本索引分组 ──
    class_indices = {}
    for i, (_, label) in enumerate(samples):
        class_indices.setdefault(label, []).append(i)

    n_classes = len(class_indices)
    min_samples = min(len(indices) for indices in class_indices.values())

    if num_folds > min_samples:
        print(f"\n⚠ 折数({num_folds})超过最小类样本数({min_samples})，自动调整为 {min_samples}-fold")
        num_folds = min_samples

    # ── 为每个类生成 fold 分配 ──
    rng = np.random.RandomState(seed)
    fold_assignments = {}  # sample_idx → fold_id
    for label, indices in class_indices.items():
        rng.shuffle(indices)
        for fold_id, sample_idx in enumerate(indices):
            # 轮询分配，保证每个 fold 中各类样本数均衡
            assigned_fold = sample_idx % num_folds
            fold_assignments[sample_idx] = assigned_fold

    # ── 逐 fold 生成 DataLoader ──
    for fold in range(num_folds):
        train_idx = [i for i in range(len(samples)) if fold_assignments[i] != fold]
        val_idx = [i for i in range(len(samples)) if fold_assignments[i] == fold]

        if len(train_idx) < 1 or len(val_idx) < 1:
            continue

        # 创建增强后的训练集
        dataset = SignLanguageDataset(
            samples,
            class_to_idx,
            metadata_index=metadata_index,
        )

        if config.USE_AUGMENTATION:
            aug = FeatureAugmentation(
                noise_std=config.AUG_NOISE_STD,
                time_mask_len=config.AUG_TIME_MASK_LEN,
                magnitude_std=config.AUG_MAGNITUDE_STD,
                time_warp_ratio=config.AUG_TIME_WARP_RATIO,
            )
            train_ds = RepeatedAugmentedSubset(
                dataset, train_idx, transform=aug, augment_copies=augment_copies
            )
        else:
            train_ds = RepeatedAugmentedSubset(
                dataset, train_idx, transform=None, augment_copies=0
            )

        val_ds = AugmentedSubset(dataset, val_idx, transform=None)

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )

        class_dist = {}
        for _, label in [samples[i] for i in train_idx]:
            class_dist[label] = class_dist.get(label, 0) + 1

        print(f"\n  Fold {fold + 1}/{num_folds}: 训练 {len(train_idx)} / 验证 {len(val_idx)}"
              f"  |  各类训练分布: {list(class_dist.values())}")

        yield train_loader, val_loader, fold


if __name__ == "__main__":
    # 测试
    try:
        result = get_dataloaders()
        (
            train_loader,
            val_loader,
            test_loader,
            c2i,
            a2i,
            e2i,
            meta_idx,
        ) = result

        print("\n训练集批次数量:", len(train_loader))
        print("验证集批次数量:", len(val_loader))
        print("测试集批次数量:", len(test_loader))

        for batch in train_loader:
            feats, v_labels, a_labels, e_labels = batch
            print(f"\n批次特征形状: {feats.shape}")
            print(f"词类标签形状: {v_labels.shape}")
            print(f"地区标签形状:  {a_labels.shape}")
            print(f"情绪标签形状:  {e_labels.shape}")
            print(f"词类范围: {v_labels.min().item()} ~ {v_labels.max().item()}")
            if a2i:
                print(f"地区范围: {a_labels.min().item()} ~ {a_labels.max().item()}")
            if e2i:
                print(f"情绪范围: {e_labels.min().item()} ~ {e_labels.max().item()}")
            break
    except Exception as e:
        print(f"错误: {e}")
        print("\n提示：请先运行 extract_features.py 生成特征文件")
