"""
单视频预测 — 加载训练好的模型，对单个视频文件做推理

支持单任务和多任务模型。

用法：
    python predict.py ../demo_videos/test_ni_hao.mp4
    python predict.py video.mp4 --json result.json
    python predict.py video.mp4 --all_tasks               # 同时预测地区/情绪
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import config
from extract_features import process_video
from model import SignLanguageModel, MultiTaskModel


def load_model(checkpoint_path, device="cpu"):
    """加载训练好的模型和标签映射"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = checkpoint.get("config", {})
    class_to_idx = checkpoint.get("class_to_idx", {})
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    # 多任务信息
    use_multitask = model_cfg.get("use_multitask", False)
    area_to_idx = checkpoint.get("area_to_idx", {}) or {}
    emotion_to_idx = checkpoint.get("emotion_to_idx", {}) or {}
    idx_to_area = {v: k for k, v in area_to_idx.items()}
    idx_to_emotion = {v: k for k, v in emotion_to_idx.items()}

    num_vocab = len(class_to_idx)
    num_areas = len(area_to_idx)
    num_emotions = len(emotion_to_idx)

    if use_multitask:
        model = MultiTaskModel(
            num_vocab=num_vocab,
            num_areas=num_areas,
            num_emotions=num_emotions,
            input_dim=model_cfg.get("feature_dim", config.FEATURE_DIM),
            seq_len=model_cfg.get("seq_len", config.SEQ_LEN),
            d_model=model_cfg.get("d_model", config.D_MODEL),
            nhead=model_cfg.get("nhead", config.NHEAD),
            num_layers=model_cfg.get("num_layers", config.NUM_ENCODER_LAYERS),
        )
    else:
        model = SignLanguageModel(
            num_classes=num_vocab,
            input_dim=model_cfg.get("feature_dim", config.FEATURE_DIM),
            seq_len=model_cfg.get("seq_len", config.SEQ_LEN),
            d_model=model_cfg.get("d_model", config.D_MODEL),
            nhead=model_cfg.get("nhead", config.NHEAD),
            num_layers=model_cfg.get("num_layers", config.NUM_ENCODER_LAYERS),
        )

    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model = model.to(device)
    model.eval()

    info = {
        "idx_to_class": idx_to_class,
        "idx_to_area": idx_to_area,
        "idx_to_emotion": idx_to_emotion,
        "is_multitask": use_multitask,
    }
    return model, info


def predict_video(model, model_info, video_path, device="cpu", all_tasks=False):
    """
    对单个视频进行端到端预测。

    Returns:
        dict 包含预测结果
    """
    features, meta, _ = process_video(str(video_path))

    seq_len = config.SEQ_LEN
    n = features.shape[0]
    if n >= seq_len:
        start = (n - seq_len) // 2
        input_tensor = torch.from_numpy(features[start : start + seq_len]).float()
    else:
        padded = np.zeros((seq_len, features.shape[1]), dtype=np.float32)
        padded[seq_len - n :] = features
        input_tensor = torch.from_numpy(padded).float()

    input_tensor = input_tensor.unsqueeze(0).to(device)

    result = {"video": str(video_path), "fps": meta["fps"]}

    with torch.no_grad():
        if model_info["is_multitask"]:
            v_out, a_out, e_out = model(input_tensor)

            # 词类
            v_probs = F.softmax(v_out, dim=1).squeeze(0)
            v_pred_id = v_probs.argmax().item()
            result["vocab"] = {
                "prediction": model_info["idx_to_class"].get(v_pred_id, f"未知({v_pred_id})"),
                "confidence": float(v_probs[v_pred_id].item()),
                "all_probabilities": {
                    model_info["idx_to_class"].get(i, f"未知({i})"): float(p)
                    for i, p in enumerate(v_probs.cpu().numpy())
                },
            }

            # 地区
            if all_tasks and a_out is not None and model_info["idx_to_area"]:
                a_probs = F.softmax(a_out, dim=1).squeeze(0)
                a_pred_id = a_probs.argmax().item()
                result["area"] = {
                    "prediction": model_info["idx_to_area"].get(a_pred_id, f"未知({a_pred_id})"),
                    "confidence": float(a_probs[a_pred_id].item()),
                }

            # 情绪
            if all_tasks and e_out is not None and model_info["idx_to_emotion"]:
                e_probs = F.softmax(e_out, dim=1).squeeze(0)
                e_pred_id = e_probs.argmax().item()
                result["emotion"] = {
                    "prediction": model_info["idx_to_emotion"].get(e_pred_id, f"未知({e_pred_id})"),
                    "confidence": float(e_probs[e_pred_id].item()),
                }
        else:
            logits = model(input_tensor)
            probs = F.softmax(logits, dim=1).squeeze(0)
            pred_id = probs.argmax().item()
            result["vocab"] = {
                "prediction": model_info["idx_to_class"].get(pred_id, f"未知({pred_id})"),
                "confidence": float(probs[pred_id].item()),
                "all_probabilities": {
                    model_info["idx_to_class"].get(i, f"未知({i})"): float(p)
                    for i, p in enumerate(probs.cpu().numpy())
                },
            }

    return result


def main(args):
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"错误：视频文件不存在 → {video_path}")
        return

    device = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    print(f"使用设备: {device}")

    checkpoint_path = args.checkpoint or str(
        Path(args.checkpoint_dir) / "best_model.pth"
    )
    if not Path(checkpoint_path).exists():
        print(f"错误：模型文件不存在 → {checkpoint_path}")
        print("请先运行 train.py 训练模型")
        return

    print(f"加载模型: {checkpoint_path}")
    model, model_info = load_model(checkpoint_path, device)

    print(f"预测视频: {video_path}")
    result = predict_video(
        model, model_info, str(video_path), device,
        all_tasks=args.all_tasks,
    )

    # 打印结果
    vocab = result.get("vocab", {})
    print(f"\n===== 预测结果 =====")
    print(f"  预测词: {vocab.get('prediction', 'N/A')}")
    print(f"  置信度: {vocab.get('confidence', 0):.4f} ({vocab.get('confidence', 0)*100:.1f}%)")
    print(f"\n所有类别概率 (降序):")
    all_probs = vocab.get("all_probabilities", {})
    for cls_name, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
        bar = "#" * int(prob * 30) + "-" * (30 - int(prob * 30))
        print(f"  {cls_name:>10}: {prob:.4f} {bar}")

    if args.all_tasks:
        area = result.get("area")
        emotion = result.get("emotion")
        if area:
            print(f"\n  预测地区: {area['prediction']} (置信度: {area['confidence']:.4f})")
        if emotion:
            print(f"  预测情绪: {emotion['prediction']} (置信度: {emotion['confidence']:.4f})")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存: {args.json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="单视频预测（多任务）")
    parser.add_argument("video", type=str, help="视频文件路径")
    parser.add_argument("--checkpoint_dir", default=None, help="模型目录")
    parser.add_argument("--checkpoint", default=None, help="指定模型文件路径")
    parser.add_argument("--device", default="auto", choices=["cuda", "cpu", "auto"])
    parser.add_argument("--json", type=str, default=None, help="结果保存为 JSON 文件路径")
    parser.add_argument("--all_tasks", action="store_true",
                        help="同时预测地区/情绪（默认只预测词类）")
    args = parser.parse_args()

    if args.checkpoint_dir is None:
        args.checkpoint_dir = config.CHECKPOINT_DIR

    main(args)
