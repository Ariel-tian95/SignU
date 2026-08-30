"""
批量视频 → JSON 特征提取
遍历 training_videos/ 下每个词的视频，用 MediaPipe 提取特征，
保存为 training_data/<词>/<视频名>.json

用法：
    python extract_features.py
    python extract_features.py --video_root ../my_videos --feature_root ../my_features
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".matplotlib"))

# 加入父目录以便 import config
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

# ─── MediaPipe ─────────────────────────────────────
try:
    import mediapipe as mp

    MEDIAPIPE_AVAILABLE = True
    MEDIAPIPE_SOLUTIONS_AVAILABLE = hasattr(mp, "solutions")
    print("MediaPipe 导入成功")
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    MEDIAPIPE_SOLUTIONS_AVAILABLE = False
    print("错误：请安装 mediapipe (pip install mediapipe)")


TASK_MODEL_ROOT = Path(__file__).resolve().parent.parent / "SignU-test"
HAND_TASK_MODEL = TASK_MODEL_ROOT / "hand_landmarker.task"
FACE_TASK_MODEL = TASK_MODEL_ROOT / "face_landmarker.task"
_TASK_MODEL_CACHE = {}


def _ascii_task_model_path(model_path):
    """MediaPipe Tasks may fail when a model path contains non-ASCII text."""
    model_path = Path(model_path)
    if not model_path.exists():
        return model_path

    cache_key = str(model_path.resolve())
    cached_path = _TASK_MODEL_CACHE.get(cache_key)
    if cached_path and cached_path.exists() and cached_path.stat().st_size == model_path.stat().st_size:
        return cached_path

    cache_dir = Path(tempfile.gettempdir()) / "SignU1_mediapipe_tasks"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_path = cache_dir / model_path.name
    if not target_path.exists() or target_path.stat().st_size != model_path.stat().st_size:
        shutil.copy2(model_path, target_path)

    _TASK_MODEL_CACHE[cache_key] = target_path
    return target_path


def _get_landmark_list(landmarks):
    if not landmarks:
        return None
    return landmarks.landmark if hasattr(landmarks, "landmark") else landmarks


# ═══════════════════════════════════════════════════
# 特征提取函数（与 SignU_camera_recognition.py 一致）
# ═══════════════════════════════════════════════════

def extract_facial_features(face_landmarks):
    """面部特征：眉毛高度、眼EAR、嘴开度、头部姿态"""
    landmarks = _get_landmark_list(face_landmarks)
    if not landmarks:
        return None

    left_eyebrow = [landmarks[107], landmarks[108], landmarks[109],
                    landmarks[156], landmarks[157], landmarks[158]]
    right_eyebrow = [landmarks[336], landmarks[337], landmarks[338],
                     landmarks[296], landmarks[297], landmarks[298]]
    left_eye = [landmarks[33], landmarks[160], landmarks[158],
                landmarks[133], landmarks[153], landmarks[144]]
    right_eye = [landmarks[362], landmarks[385], landmarks[387],
                 landmarks[263], landmarks[373], landmarks[380]]
    upper_lip = [landmarks[0], landmarks[13], landmarks[14], landmarks[17],
                 landmarks[37], landmarks[39], landmarks[40]]
    lower_lip = [landmarks[8], landmarks[19], landmarks[20], landmarks[21],
                 landmarks[43], landmarks[45], landmarks[46]]
    forehead = landmarks[10]
    chin = landmarks[152]

    left_eyebrow_height = np.mean([p.y for p in left_eyebrow])
    right_eyebrow_height = np.mean([p.y for p in right_eyebrow])
    eyebrow_distance = np.abs(landmarks[156].x - landmarks[296].x)

    def eye_aspect_ratio(eye):
        A = np.linalg.norm(np.array([eye[1].x, eye[1].y]) - np.array([eye[5].x, eye[5].y]))
        B = np.linalg.norm(np.array([eye[2].x, eye[2].y]) - np.array([eye[4].x, eye[4].y]))
        C = np.linalg.norm(np.array([eye[0].x, eye[0].y]) - np.array([eye[3].x, eye[3].y]))
        return (A + B) / (2.0 * C)

    left_eye_ear = eye_aspect_ratio(left_eye)
    right_eye_ear = eye_aspect_ratio(right_eye)

    mouth_openness = np.linalg.norm(
        np.array([upper_lip[3].x, upper_lip[3].y]) - np.array([lower_lip[3].x, lower_lip[3].y])
    )
    mouth_corner_diff = landmarks[291].y - landmarks[61].y

    head_pitch = forehead.y - chin.y
    head_yaw = landmarks[234].x - landmarks[454].x
    head_roll = landmarks[10].x - landmarks[152].x

    return {
        "eyebrows": {
            "left_height": left_eyebrow_height,
            "right_height": right_eyebrow_height,
            "distance": eyebrow_distance,
        },
        "eyes": {"left_openness": left_eye_ear, "right_openness": right_eye_ear},
        "mouth": {"openness": mouth_openness, "corner_diff": mouth_corner_diff},
        "head": {"pitch": head_pitch, "yaw": head_yaw, "roll": head_roll},
    }


def extract_hand_features(hand_landmarks):
    """手部特征：各指关节角度（弧度）"""
    landmarks = _get_landmark_list(hand_landmarks)
    if not landmarks:
        return None

    fingers = {
        "thumb": [1, 2, 3, 4],
        "index": [5, 6, 7, 8],
        "middle": [9, 10, 11, 12],
        "ring": [13, 14, 15, 16],
        "pinky": [17, 18, 19, 20],
    }

    def calc_angle(a, b, c):
        ba = a - b
        bc = c - b
        cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        return np.arccos(np.clip(cos, -1.0, 1.0))

    finger_flexion = {}
    for name, idx in fingers.items():
        p = [np.array([landmarks[i].x, landmarks[i].y, landmarks[i].z]) for i in idx]
        finger_flexion[name] = {
            "joint1_angle": float(calc_angle(p[0], p[1], p[2])),
            "joint2_angle": float(calc_angle(p[1], p[2], p[3])),
        }

    # 手掌方向
    palm = np.array([landmarks[0].x, landmarks[0].y, landmarks[0].z])
    mid_mcp = np.array([landmarks[9].x, landmarks[9].y, landmarks[9].z])
    palm_dir = mid_mcp - palm
    norm = np.linalg.norm(palm_dir)
    palm_dir = (palm_dir / norm).tolist() if norm > 0 else [0.0, 0.0, 0.0]

    # 指尖距离
    tips = [landmarks[i] for i in (4, 8, 12, 16, 20)]
    tip_dists = {}
    for i in range(5):
        for j in range(i + 1, 5):
            d = np.linalg.norm(
                np.array([tips[i].x, tips[i].y, tips[i].z])
                - np.array([tips[j].x, tips[j].y, tips[j].z])
            )
            tip_dists[f"{i}_{j}"] = float(d)

    return {
        "finger_flexion": finger_flexion,
        "palm_direction": palm_dir,
        "fingertip_distances": tip_dists,
    }


def extract_pose_features(pose_landmarks):
    """姿态特征：臂高、肩关节角度"""
    lm = _get_landmark_list(pose_landmarks)
    if not lm:
        return None

    def vec(i):
        return np.array([lm[i].x, lm[i].y, lm[i].z])

    sL, sR = vec(11), vec(12)
    eL, eR = vec(13), vec(14)
    wL, wR = vec(15), vec(16)
    hL, hR = vec(23), vec(24)

    def angle(a, b, c):
        ba = a - b
        bc = c - b
        cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        return float(np.arccos(np.clip(cos, -1.0, 1.0)))

    return {
        "arm_height": {"left": float(sL[1] - wL[1]), "right": float(sR[1] - wR[1])},
        "shoulder_angle": {
            "left": angle(hL, sL, eL),
            "right": angle(hR, sR, eR),
        },
        "body_direction": ((sL + sR) / 2 - (hL + hR) / 2).tolist(),
    }


# ═══════════════════════════════════════════════════
# 单帧 → 固定长度特征向量（34维）
# ═══════════════════════════════════════════════════

def frame_to_vector(face_features, left_hand, right_hand, pose_features):
    """
    将各模态特征拼接为固定长度的 numpy 数组，用于模型输入。
    缺失的手部特征补 0。

    维度构成：
      - 面部：10 维（左眼EAR, 右眼EAR, 左眉高, 右眉高, 眉距,
                        嘴开度, 嘴角差, 俯仰, 偏转, 侧倾）
      - 左手：10 维（5指 × 2关节角）
      - 右手：10 维（同上）
      - 姿态： 4 维（左臂高, 右臂高, 左肩角, 右肩角）
      ──────────────────
      合计：34 维
    """
    vec = []

    # ── 面部 10 维 ──
    if face_features:
        vec += [
            face_features["eyes"]["left_openness"],
            face_features["eyes"]["right_openness"],
            face_features["eyebrows"]["left_height"],
            face_features["eyebrows"]["right_height"],
            face_features["eyebrows"]["distance"],
            face_features["mouth"]["openness"],
            face_features["mouth"]["corner_diff"],
            face_features["head"]["pitch"],
            face_features["head"]["yaw"],
            face_features["head"]["roll"],
        ]
    else:
        vec += [0.0] * 10

    # ── 左手 10 维 ──
    if left_hand:
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            f = left_hand["finger_flexion"].get(finger, {})
            vec += [f.get("joint1_angle", 0.0), f.get("joint2_angle", 0.0)]
    else:
        vec += [0.0] * 10

    # ── 右手 10 维 ──
    if right_hand:
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            f = right_hand["finger_flexion"].get(finger, {})
            vec += [f.get("joint1_angle", 0.0), f.get("joint2_angle", 0.0)]
    else:
        vec += [0.0] * 10

    # ── 姿态 4 维 ──
    if pose_features:
        vec += [
            pose_features["arm_height"]["left"],
            pose_features["arm_height"]["right"],
            pose_features["shoulder_angle"]["left"],
            pose_features["shoulder_angle"]["right"],
        ]
    else:
        vec += [0.0] * 4

    return np.array(vec, dtype=np.float32)


def process_video_with_tasks(video_path):
    """
    使用 MediaPipe Tasks API 处理单个视频。

    当前仓库只有 hand_landmarker.task 和 face_landmarker.task，缺少 pose_landmarker.task。
    因此姿态 4 维特征按原训练代码的缺失模态策略补 0，保持模型输入仍为 34 维。
    """
    if not HAND_TASK_MODEL.exists():
        raise RuntimeError(f"缺少手部 Tasks 模型文件：{HAND_TASK_MODEL}")
    if not FACE_TASK_MODEL.exists():
        raise RuntimeError(f"缺少面部 Tasks 模型文件：{FACE_TASK_MODEL}")
    hand_task_model = _ascii_task_model_path(HAND_TASK_MODEL)
    face_task_model = _ascii_task_model_path(FACE_TASK_MODEL)

    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    hand_model = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_task_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )
    face_model = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_task_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        hand_model.close()
        face_model.close()
        raise IOError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total = total_raw if total_raw > 0 else None

    frames_data = []
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            timestamp_ms = int(frame_idx * 1000 / max(fps, 1))

            face_res = face_model.detect_for_video(mp_image, timestamp_ms)
            hand_res = hand_model.detect_for_video(mp_image, timestamp_ms)

            face_landmarks = face_res.face_landmarks[0] if face_res.face_landmarks else None
            face_feat = extract_facial_features(face_landmarks)

            left_hand = right_hand = None
            if hand_res.hand_landmarks and hand_res.handedness:
                for idx, hand_landmarks in enumerate(hand_res.hand_landmarks):
                    handedness = hand_res.handedness[idx][0].category_name
                    # Tasks 的 handedness 与旧 solutions/训练数据通道相反，需对调后再送入模型。
                    if handedness == "Left":
                        right_hand = extract_hand_features(hand_landmarks)
                    else:
                        left_hand = extract_hand_features(hand_landmarks)

            pose_feat = None
            feature_vec = frame_to_vector(face_feat, left_hand, right_hand, pose_feat)

            frames_data.append({
                "frame": frame_idx,
                "feature_vector": feature_vec.tolist(),
                "has_face": bool(face_res.face_landmarks),
                "has_hands": bool(hand_res.hand_landmarks),
                "has_pose": False,
            })
            frame_idx += 1
    finally:
        cap.release()
        hand_model.close()
        face_model.close()

    if not frames_data:
        raise RuntimeError(f"视频没有可处理帧: {video_path}")

    features = np.array([d["feature_vector"] for d in frames_data], dtype=np.float32)
    metadata = {
        "source": str(video_path),
        "fps": fps,
        "total_frames": total if total is not None else len(frames_data),
        "processed_frames": len(frames_data),
        "frames_with_face": sum(1 for d in frames_data if d["has_face"]),
        "frames_with_hands": sum(1 for d in frames_data if d["has_hands"]),
        "frames_with_pose": 0,
        "mediapipe_backend": "tasks",
    }
    return features, metadata, frames_data


# ═══════════════════════════════════════════════════
# 单视频 → 特征矩阵 + 元数据
# ═══════════════════════════════════════════════════

def process_video(video_path):
    """
    用 MediaPipe 处理单个视频，返回：
      - features: numpy array [帧数, 34]
      - fps: 视频原始 fps
      - frame_count: 总帧数
      - has_face / has_hands / has_pose: 每帧的检测标志
    若关键模型未检测到任何内容，对应特征列全为 0。
    """
    if not MEDIAPIPE_AVAILABLE:
        raise RuntimeError("MediaPipe 不可用")
    if not MEDIAPIPE_SOLUTIONS_AVAILABLE:
        return process_video_with_tasks(video_path)

    mp_face_mesh = mp.solutions.face_mesh
    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose

    face_model = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    hand_model = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    pose_model = mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # webm 格式有时返回负值，用 None 标记让 batch_process 补上实际值
    total = total_raw if total_raw > 0 else None

    frames_data = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        face_res = face_model.process(image)
        hand_res = hand_model.process(image)
        pose_res = pose_model.process(image)

        image.flags.writeable = True

        # 提取各模态特征
        face_feat = extract_facial_features(
            face_res.multi_face_landmarks[0] if face_res.multi_face_landmarks else None
        )
        left_hand = right_hand = None
        if hand_res.multi_hand_landmarks and hand_res.multi_handedness:
            for idx, hl in enumerate(hand_res.multi_hand_landmarks):
                label = hand_res.multi_handedness[idx].classification[0].label
                if label == "Left":
                    left_hand = extract_hand_features(hl)
                else:
                    right_hand = extract_hand_features(hl)
        pose_feat = extract_pose_features(pose_res.pose_landmarks)

        feature_vec = frame_to_vector(face_feat, left_hand, right_hand, pose_feat)

        frames_data.append({
            "frame": frame_idx,
            "feature_vector": feature_vec.tolist(),
            "has_face": face_res.multi_face_landmarks is not None,
            "has_hands": hand_res.multi_hand_landmarks is not None,
            "has_pose": pose_res.pose_landmarks is not None,
        })
        frame_idx += 1

    cap.release()
    face_model.close()
    hand_model.close()
    pose_model.close()

    features = np.array([d["feature_vector"] for d in frames_data], dtype=np.float32)

    metadata = {
        "source": str(video_path),
        "fps": fps,
        "total_frames": total if total is not None else len(frames_data),
        "processed_frames": len(frames_data),
        "frames_with_face": sum(1 for d in frames_data if d["has_face"]),
        "frames_with_hands": sum(1 for d in frames_data if d["has_hands"]),
        "frames_with_pose": sum(1 for d in frames_data if d["has_pose"]),
    }
    return features, metadata, frames_data


# ═══════════════════════════════════════════════════
# 批量处理
# ═══════════════════════════════════════════════════

def batch_process(video_root=None, feature_root=None):
    """
    遍历 video_root 下所有子目录（每个子目录名 = 词标签），
    对其中每个视频调用 process_video，将结果保存为 JSON。
    """
    video_root = video_root or config.VIDEO_ROOT
    feature_root = feature_root or config.FEATURE_ROOT

    video_root = Path(video_root)
    feature_root = Path(feature_root)

    if not video_root.exists():
        print(f"错误：视频目录不存在 → {video_root}")
        print("请先创建目录并放入视频：每个词一个子文件夹")
        return

    # 自动发现词类
    class_dirs = sorted(
        [d for d in video_root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    )
    if not class_dirs:
        print(f"错误：{video_root} 下没有子目录（每个词一个文件夹）")
        print("示例结构：")
        print(f"  {video_root}/")
        print(f"    ni_hao/")
        print(f"      001.mp4")
        print(f"    xie_xie/")
        print(f"      001.mp4")
        return

    print(f"\n找到 {len(class_dirs)} 个词类:")
    for d in class_dirs:
        videos = [f for f in d.iterdir() if f.suffix.lower() in config.VIDEO_EXTENSIONS]
        print(f"  {d.name}: {len(videos)} 个视频")

    total_ok = 0
    total_fail = 0

    for class_dir in class_dirs:
        word = class_dir.name
        out_dir = feature_root / word
        out_dir.mkdir(parents=True, exist_ok=True)

        video_files = sorted(
            [f for f in class_dir.iterdir() if f.suffix.lower() in config.VIDEO_EXTENSIONS]
        )

        for vp in video_files:
            out_json = out_dir / f"{vp.stem}.json"
            if out_json.exists():
                print(f"  [跳过] {word}/{vp.name} (已存在)")
                total_ok += 1
                continue

            sys.stdout.write(f"  [处理] {word}/{vp.name} ... ")
            sys.stdout.flush()
            try:
                features, meta, frames = process_video(str(vp))
                # 保存完整帧数据 + 元信息
                output = {
                    "metadata": meta,
                    "feature_dim": features.shape[1],
                    "num_frames": features.shape[0],
                    "frames": frames,
                }
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(output, f, ensure_ascii=False, indent=2)
                print(f"[OK] {features.shape[0]} frames")
                total_ok += 1
            except Exception as e:
                print(f"[失败] {e}")
                total_fail += 1

    print(f"\n===== 批量处理完成 =====")
    print(f"  成功: {total_ok}  失败: {total_fail}")
    print(f"  特征文件保存在: {feature_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量视频特征提取")
    parser.add_argument("--video_root", default=None, help="视频目录（默认 config.VIDEO_ROOT）")
    parser.add_argument("--feature_root", default=None, help="特征输出目录（默认 config.FEATURE_ROOT）")
    args = parser.parse_args()
    batch_process(args.video_root, args.feature_root)
