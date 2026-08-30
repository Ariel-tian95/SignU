import cv2
import numpy as np
import warnings
import argparse
import os
import json
import time
warnings.filterwarnings('ignore')

# ---- 中文文本渲染支持（与实时识别脚本一致） ----
try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("提示：安装 Pillow 可显示中文 (pip install Pillow)")

_FONT_PATH = None
if PIL_AVAILABLE:
    _POSSIBLE_FONTS = [
        r'C:\Windows\Fonts\msyh.ttc',
        r'C:\Windows\Fonts\simsun.ttc',
        r'C:\Windows\Fonts\msyhbd.ttc',
        r'C:\Windows\Fonts\SIMLI.TTF',
    ]
    for f in _POSSIBLE_FONTS:
        if os.path.exists(f):
            _FONT_PATH = f
            break

def put_chinese_text(img, text, pos, font_size=24, color=(255, 255, 255)):
    """在 OpenCV 图像上绘制中文文本（需要 Pillow）"""
    if not PIL_AVAILABLE or _FONT_PATH is None:
        cv2.putText(img, text.encode('ascii', 'ignore').decode(), pos,
                    cv2.FONT_HERSHEY_SIMPLEX, font_size/30, color, 2)
        return
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = ImageFont.truetype(_FONT_PATH, font_size)
    draw.text(pos, text, font=font, fill=color[::-1])
    img[...] = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
    print('MediaPipe模块导入成功')
except ImportError as e:
    MEDIAPIPE_AVAILABLE = False
    print('Error importing MediaPipe:', e)
    print('请确保已安装MediaPipe: pip install mediapipe')

def extract_facial_features(face_landmarks):
    """提取面部特征：眉高、眼EAR、嘴开度、头部姿态 — 与实时识别一致"""
    if not face_landmarks:
        return None

    landmarks = face_landmarks.landmark

    left_eyebrow = [landmarks[107], landmarks[108], landmarks[109], landmarks[156], landmarks[157], landmarks[158]]
    right_eyebrow = [landmarks[336], landmarks[337], landmarks[338], landmarks[296], landmarks[297], landmarks[298]]

    left_eye = [landmarks[33], landmarks[160], landmarks[158], landmarks[133], landmarks[153], landmarks[144]]
    right_eye = [landmarks[362], landmarks[385], landmarks[387], landmarks[263], landmarks[373], landmarks[380]]

    upper_lip = [landmarks[0], landmarks[13], landmarks[14], landmarks[17], landmarks[37], landmarks[39], landmarks[40]]
    lower_lip = [landmarks[8], landmarks[19], landmarks[20], landmarks[21], landmarks[43], landmarks[45], landmarks[46]]

    nose = landmarks[1]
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

    mouth_openness = np.linalg.norm(np.array([upper_lip[3].x, upper_lip[3].y]) - np.array([lower_lip[3].x, lower_lip[3].y]))
    left_mouth_corner = landmarks[61].y
    right_mouth_corner = landmarks[291].y
    mouth_corner_diff = right_mouth_corner - left_mouth_corner

    head_pitch = forehead.y - chin.y
    head_yaw = landmarks[234].x - landmarks[454].x
    head_roll = landmarks[10].x - landmarks[152].x

    facial_features = {
        'eyebrows': {
            'left_height': left_eyebrow_height,
            'right_height': right_eyebrow_height,
            'distance': eyebrow_distance
        },
        'eyes': {
            'left_openness': left_eye_ear,
            'right_openness': right_eye_ear
        },
        'mouth': {
            'openness': mouth_openness,
            'corner_diff': mouth_corner_diff
        },
        'head': {
            'pitch': head_pitch,
            'yaw': head_yaw,
            'roll': head_roll
        }
    }

    return facial_features

def extract_hand_features(hand_landmarks):
    """提取手部特征：各指关节角度、手掌方向、指尖距离 — 与实时识别一致"""
    if not hand_landmarks:
        return None

    landmarks = hand_landmarks.landmark

    fingers = {
        'thumb': [1, 2, 3, 4],
        'index': [5, 6, 7, 8],
        'middle': [9, 10, 11, 12],
        'ring': [13, 14, 15, 16],
        'pinky': [17, 18, 19, 20]
    }

    finger_flexion = {}
    for finger_name, indices in fingers.items():
        p1 = np.array([landmarks[indices[0]].x, landmarks[indices[0]].y, landmarks[indices[0]].z])
        p2 = np.array([landmarks[indices[1]].x, landmarks[indices[1]].y, landmarks[indices[1]].z])
        p3 = np.array([landmarks[indices[2]].x, landmarks[indices[2]].y, landmarks[indices[2]].z])
        p4 = np.array([landmarks[indices[3]].x, landmarks[indices[3]].y, landmarks[indices[3]].z])

        def calculate_angle(a, b, c):
            ba = a - b
            bc = c - b
            cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
            angle = np.arccos(cosine_angle)
            return angle

        joint1_angle = calculate_angle(p1, p2, p3)
        joint2_angle = calculate_angle(p2, p3, p4)
        finger_flexion[finger_name] = {
            'joint1_angle': joint1_angle,
            'joint2_angle': joint2_angle
        }

    palm_center = np.array([landmarks[0].x, landmarks[0].y, landmarks[0].z])
    middle_mcp = np.array([landmarks[9].x, landmarks[9].y, landmarks[9].z])
    palm_direction = middle_mcp - palm_center
    palm_direction = palm_direction / np.linalg.norm(palm_direction)

    fingertips = [landmarks[4], landmarks[8], landmarks[12], landmarks[16], landmarks[20]]
    fingertip_distances = {}
    for i, tip1 in enumerate(fingertips):
        for j, tip2 in enumerate(fingertips):
            if i < j:
                distance = np.linalg.norm(
                    np.array([tip1.x, tip1.y, tip1.z]) -
                    np.array([tip2.x, tip2.y, tip2.z])
                )
                fingertip_distances[f'{i}_{j}'] = distance

    hand_features = {
        'finger_flexion': finger_flexion,
        'palm_direction': palm_direction.tolist(),
        'fingertip_distances': fingertip_distances
    }

    return hand_features

def extract_pose_features(pose_landmarks):
    """提取姿态特征：臂高、肩关节角、身体朝向 — 与实时识别一致"""
    if not pose_landmarks:
        return None

    landmarks = pose_landmarks.landmark

    shoulder_left = np.array([landmarks[11].x, landmarks[11].y, landmarks[11].z])
    shoulder_right = np.array([landmarks[12].x, landmarks[12].y, landmarks[12].z])
    elbow_left = np.array([landmarks[13].x, landmarks[13].y, landmarks[13].z])
    elbow_right = np.array([landmarks[14].x, landmarks[14].y, landmarks[14].z])
    wrist_left = np.array([landmarks[15].x, landmarks[15].y, landmarks[15].z])
    wrist_right = np.array([landmarks[16].x, landmarks[16].y, landmarks[16].z])
    hip_left = np.array([landmarks[23].x, landmarks[23].y, landmarks[23].z])
    hip_right = np.array([landmarks[24].x, landmarks[24].y, landmarks[24].z])

    arm_height_left = shoulder_left[1] - wrist_left[1]
    arm_height_right = shoulder_right[1] - wrist_right[1]

    def calculate_angle(a, b, c):
        ba = a - b
        bc = c - b
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        angle = np.arccos(cosine_angle)
        return angle

    shoulder_angle_left = calculate_angle(hip_left, shoulder_left, elbow_left)
    shoulder_angle_right = calculate_angle(hip_right, shoulder_right, elbow_right)

    shoulder_center = (shoulder_left + shoulder_right) / 2
    hip_center = (hip_left + hip_right) / 2
    body_direction = shoulder_center - hip_center
    body_direction = body_direction / np.linalg.norm(body_direction)

    pose_features = {
        'arm_height': {
            'left': arm_height_left,
            'right': arm_height_right
        },
        'shoulder_angle': {
            'left': shoulder_angle_left,
            'right': shoulder_angle_right
        },
        'body_direction': body_direction.tolist()
    }

    return pose_features

def main(video_path, save_output=True, output_dir='output', frame_skip=0, max_fps=0):
    print("正在初始化多模态手语识别系统（视频模式）...")

    if not MEDIAPIPE_AVAILABLE:
        print("错误：MediaPipe不可用，请先安装MediaPipe")
        return

    try:
        mp_hands = mp.solutions.hands
        mp_face_mesh = mp.solutions.face_mesh
        mp_pose = mp.solutions.pose

        hand_model = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        face_model = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.3,       # 与实时识别一致：降低阈值捕捉微表情
            min_tracking_confidence=0.3
        )

        pose_model = mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        HAND_CONNECTIONS = mp_hands.HAND_CONNECTIONS
        FACE_CONNECTIONS = mp_face_mesh.FACEMESH_TESSELATION
        POSE_CONNECTIONS = mp_pose.POSE_CONNECTIONS

    except Exception as e:
        print(f"错误初始化MediaPipe模型: {e}")
        print("请确保安装了正确版本的MediaPipe")
        return

    print(f"正在打开视频文件: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("错误：无法打开视频文件！")
        print("请检查：")
        print("1. 视频文件路径是否正确")
        print("2. 视频文件格式是否支持")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if max_fps == 0 or max_fps > fps:
        target_fps = fps
    else:
        target_fps = max_fps

    frame_delay = 1000.0 / target_fps
    print(f"视频已加载 - 分辨率: {width}x{height}, FPS: {fps}, 目标FPS: {target_fps}, 总帧数: {total_frames}")
    print("按 ESC 键退出程序")

    all_frame_data = []

    if save_output:
        os.makedirs(output_dir, exist_ok=True)
        output_video_path = os.path.join(output_dir, 'annotated_video.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        print(f"输出视频将保存到: {output_video_path}")

    frame_count = 0
    processed_count = 0
    start_time = time.time()

    # 模型帧调度（与实时识别一致）
    _pose_skip = 0
    hand_results = None
    pose_results = None

    # FPS 计数器（显示用）
    _fps_start = cv2.getTickCount()
    _fps_frames = 0
    _fps_display = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("视频播放完毕")
            break

        frame_count += 1

        if frame_skip > 0 and (frame_count - 1) % (frame_skip + 1) != 0:
            continue

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image.flags.writeable = False

        # ----- 模型分帧调度（与实时识别一致）-----
        # 面部 → 每帧（微表情变化最快）
        face_results = face_model.process(image)

        # 手部 → 每帧
        hand_results = hand_model.process(image)

        # 姿态 → 每4帧（变化最慢）
        _pose_skip += 1
        if _pose_skip >= 4:
            pose_results = pose_model.process(image)
            _pose_skip = 0

        image.flags.writeable = True

        # FPS 计算（每30帧更新显示值）
        _fps_frames += 1
        if _fps_frames >= 30:
            elapsed = (cv2.getTickCount() - _fps_start) / cv2.getTickFrequency()
            _fps_display = int(_fps_frames / elapsed) if elapsed > 0 else 0
            _fps_start = cv2.getTickCount()
            _fps_frames = 0

        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # ----- 绘制识别结果（与实时识别风格一致）-----
        if hand_results and hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    image_bgr,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
                    mp.solutions.drawing_styles.get_default_hand_connections_style()
                )

        # 面部网格：自定义细线（与实时识别一致：thickness=1）
        if face_results.multi_face_landmarks:
            _face_draw_spec = mp.solutions.drawing_utils.DrawingSpec(
                color=(0, 200, 0), thickness=1, circle_radius=1
            )
            for face_landmark in face_results.multi_face_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    image_bgr,
                    face_landmark,
                    mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=_face_draw_spec
                )

        if pose_results and pose_results.pose_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                image_bgr,
                pose_results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp.solutions.drawing_styles.get_default_pose_landmarks_style()
            )

        # ----- 特征提取（与实时识别函数完全一致）-----
        facial_features = extract_facial_features(
            face_results.multi_face_landmarks[0] if face_results.multi_face_landmarks else None
        )

        left_hand_features = None
        right_hand_features = None
        if hand_results and hand_results.multi_hand_landmarks and hand_results.multi_handedness:
            for idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                handedness = hand_results.multi_handedness[idx].classification[0].label
                if handedness == 'Left':
                    left_hand_features = extract_hand_features(hand_landmarks)
                else:
                    right_hand_features = extract_hand_features(hand_landmarks)

        pose_features = extract_pose_features(pose_results.pose_landmarks if pose_results else None)

        # ----- 帧数据结构化（用于JSON导出）-----
        frame_data = {
            'frame_number': frame_count,
            'timestamp': frame_count / fps,
            'facial_features': facial_features,
            'left_hand_features': left_hand_features,
            'right_hand_features': right_hand_features,
            'pose_features': pose_features,
            'has_face': True if face_results.multi_face_landmarks else False,
            'has_hands': True if (hand_results and hand_results.multi_hand_landmarks) else False,
            'has_pose': True if (pose_results and pose_results.pose_landmarks) else False
        }
        all_frame_data.append(frame_data)
        processed_count += 1

        # ----- 屏幕覆盖层（中文，与实时识别风格一致）-----
        col_x = max(10, width - 420)
        line_y = 15

        # 第1行：状态 + FPS
        status_parts = [f"帧 {frame_count}/{total_frames}  |  {_fps_display}fps"]
        if face_results.multi_face_landmarks:
            status_parts.append("脸✓")
        if hand_results and hand_results.multi_hand_landmarks:
            status_parts.append("手✓")
        if pose_results and pose_results.pose_landmarks:
            status_parts.append("姿态✓")
        put_chinese_text(image_bgr, " | ".join(status_parts), (col_x, line_y), font_size=18, color=(0, 255, 0))
        line_y += 26

        # 第2行：眼部 + 眉部
        if facial_features:
            ears = facial_features['eyes']
            brows = facial_features['eyebrows']
            ear_asym = abs(ears['left_openness'] - ears['right_openness'])
            put_chinese_text(image_bgr,
                f"眼L:{ears['left_openness']:.2f} R:{ears['right_openness']:.2f} "
                f"差:{ear_asym:.3f}  |  "
                f"眉L:{brows['left_height']:.3f} R:{brows['right_height']:.3f}",
                (col_x, line_y), font_size=15, color=(0, 200, 255))
            line_y += 22

        # 第3行：嘴部 + 头部姿态
        if facial_features:
            mouth = facial_features['mouth']
            head_m = facial_features['head']
            put_chinese_text(image_bgr,
                f"嘴开:{mouth['openness']:.3f} 偏:{mouth['corner_diff']:.3f}  |  "
                f"俯仰:{head_m['pitch']:.3f} 偏转:{head_m['yaw']:.3f}",
                (col_x, line_y), font_size=15, color=(100, 220, 255))
            line_y += 22

        # 第4行：左手
        if left_hand_features:
            flex = left_hand_features['finger_flexion']
            parts = []
            labels = [('拇', 'thumb'), ('食', 'index'), ('中', 'middle'), ('无', 'ring'), ('小', 'pinky')]
            for cn, en in labels:
                if en in flex:
                    avg_deg = np.degrees((flex[en]['joint1_angle'] + flex[en]['joint2_angle']) / 2)
                    parts.append(f"{cn}:{avg_deg:.0f}°")
            put_chinese_text(image_bgr, "左手 " + " ".join(parts), (col_x, line_y), font_size=15, color=(255, 200, 100))
            line_y += 22

        # 第5行：右手
        if right_hand_features:
            flex = right_hand_features['finger_flexion']
            parts = []
            labels = [('拇', 'thumb'), ('食', 'index'), ('中', 'middle'), ('无', 'ring'), ('小', 'pinky')]
            for cn, en in labels:
                if en in flex:
                    avg_deg = np.degrees((flex[en]['joint1_angle'] + flex[en]['joint2_angle']) / 2)
                    parts.append(f"{cn}:{avg_deg:.0f}°")
            put_chinese_text(image_bgr, "右手 " + " ".join(parts), (col_x, line_y), font_size=15, color=(255, 200, 100))
            line_y += 22

        # 第6行：上肢/姿态
        if pose_features:
            arm = pose_features['arm_height']
            shoulder = pose_features['shoulder_angle']
            pose_str = (f"臂高 L:{arm['left']:.3f} R:{arm['right']:.3f} "
                        f"肩 L:{np.degrees(shoulder['left']):.0f}°")
            put_chinese_text(image_bgr, pose_str, (col_x, line_y), font_size=15, color=(100, 255, 150))

        # 底部信息
        put_chinese_text(image_bgr, "按 ESC 退出", (width - 160, height - 30), font_size=18, color=(200, 200, 200))
        put_chinese_text(image_bgr, "视频手语识别", (10, 15), font_size=22, color=(255, 255, 255))

        cv2.imshow('Sign Language Recognition - Video Mode', image_bgr)

        if save_output:
            out.write(image_bgr)

        # 帧率控制
        elapsed_time = (time.time() - start_time) * 1000
        expected_time = processed_count * frame_delay
        sleep_ms = max(0, expected_time - elapsed_time)

        key = cv2.waitKey(max(1, int(sleep_ms))) & 0xFF
        if key == 27:
            print("程序已退出")
            break

    cap.release()
    cv2.destroyAllWindows()

    if save_output:
        out.release()
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        output_json_path = os.path.join(output_dir, f'features_{timestamp}.json')
        output_data = {
            'video_info': {
                'source': video_path,
                'width': width,
                'height': height,
                'fps': fps,
                'total_frames': total_frames,
                'processed_frames': frame_count
            },
            'frames': all_frame_data
        }
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"特征数据已保存到: {output_json_path}")

    print(f"共处理了 {frame_count} 帧")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='多模态手语识别 - 视频模式')
    parser.add_argument('video_path', type=str, help='视频文件路径')
    parser.add_argument('--no-save', action='store_true', help='不保存识别结果（默认会自动保存）')
    parser.add_argument('--output_dir', type=str, default='output', help='输出目录（默认: output）')
    parser.add_argument('--frame_skip', type=int, default=0, help='帧跳数：每处理一帧跳过的帧数（默认: 0，处理所有帧）')
    parser.add_argument('--max_fps', type=int, default=0, help='最大播放帧率（默认: 0，无限制）')
    args = parser.parse_args()
    save_output = not args.no_save
    main(args.video_path, save_output, args.output_dir, args.frame_skip, args.max_fps)
