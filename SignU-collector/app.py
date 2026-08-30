from flask import Flask, render_template, request, jsonify
import os
from datetime import datetime
import json
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / 'templates'),
    static_folder=str(BASE_DIR / 'static'),
)

# ═══════════════════════════════════════════
# 配置区 ── 分享给他人前可修改以下路径
# ═══════════════════════════════════════════
# 视频保存目录（可改为绝对路径，例如：r"D:\sign_videos"）
UPLOAD_FOLDER = str(PROJECT_ROOT / 'uploads')
# 元数据保存目录（每条视频对应的 .json 信息文件）
DATA_FOLDER = str(PROJECT_ROOT / 'data')
# 调试模式（分享给他人时建议设为 False）
DEBUG_MODE = True   # ← 给别人用时改成 False
# ═══════════════════════════════════════════
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

TRAINING_DIR = PROJECT_ROOT / 'training'
MOVE_CHECKPOINT_PATH = PROJECT_ROOT / 'checkpoints' / 'exp_augviews_baseline' / 'best_model.pth'
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / 'checkpoints' / 'best_model.pth'
HAND_TASK_MODEL = PROJECT_ROOT / 'SignU-test' / 'hand_landmarker.task'
FACE_TASK_MODEL = PROJECT_ROOT / 'SignU-test' / 'face_landmarker.task'

_realtime_model = None
_realtime_model_info = None
_realtime_device = None


def resolve_checkpoint_path():
    configured_path = os.environ.get('SIGNU_REALTIME_MODEL')
    if configured_path:
        checkpoint_path = Path(configured_path)
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
        return checkpoint_path

    for checkpoint_path in (MOVE_CHECKPOINT_PATH, DEFAULT_CHECKPOINT_PATH):
        if checkpoint_path.exists():
            return checkpoint_path

    return MOVE_CHECKPOINT_PATH

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

if not os.path.exists(DATA_FOLDER):
    os.makedirs(DATA_FOLDER)

@app.after_request
def add_security_headers(response):
    response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; connect-src 'self'; img-src 'self' data:;"
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    return response

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/realtime')
def realtime():
    return render_template('realtime.html')

def get_realtime_model():
    global _realtime_model, _realtime_model_info, _realtime_device

    if _realtime_model is not None:
        return _realtime_model, _realtime_model_info, _realtime_device

    checkpoint_path = resolve_checkpoint_path()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f'模型文件不存在：{checkpoint_path}')

    if str(TRAINING_DIR) not in sys.path:
        sys.path.insert(0, str(TRAINING_DIR))

    try:
        import torch
        import mediapipe as mp
        from predict import load_model
    except ImportError as exc:
        raise RuntimeError('模型依赖未安装，请先安装 torch、numpy、opencv-python、mediapipe。') from exc

    if not hasattr(mp, 'solutions') and (not HAND_TASK_MODEL.exists() or not FACE_TASK_MODEL.exists()):
        raise RuntimeError(
            '当前 mediapipe 使用新版 Tasks API，但缺少 hand_landmarker.task 或 face_landmarker.task。'
        )

    _realtime_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _realtime_model, _realtime_model_info = load_model(str(checkpoint_path), _realtime_device)
    _realtime_model_info['checkpoint_path'] = str(checkpoint_path)
    return _realtime_model, _realtime_model_info, _realtime_device

@app.route('/api/realtime/model-status')
def realtime_model_status():
    try:
        _, model_info, device = get_realtime_model()
        labels = [model_info['idx_to_class'][i] for i in sorted(model_info['idx_to_class'])]
        return jsonify({'ready': True, 'device': device, 'labels': labels})
    except Exception as exc:
        return jsonify({'ready': False, 'error': str(exc)}), 500

@app.route('/api/realtime/predict', methods=['POST'])
def realtime_predict():
    if 'video' not in request.files:
        return jsonify({'error': '缺少 video 文件'}), 400

    suffix = Path(request.files['video'].filename or 'gesture.webm').suffix or '.webm'
    tmp_path = None

    try:
        model, model_info, device = get_realtime_model()

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=BASE_DIR) as tmp:
            request.files['video'].save(tmp)
            tmp_path = tmp.name

        from predict import predict_video
        result = predict_video(model, model_info, tmp_path, device=device)
        all_probabilities = result.get('vocab', {}).get('all_probabilities', {})
        top3 = [
            {'label': label, 'probability': float(probability)}
            for label, probability in sorted(
                all_probabilities.items(),
                key=lambda item: item[1],
                reverse=True
            )[:3]
        ]

        return jsonify({
            'top3': top3,
            'prediction': result.get('vocab', {}).get('prediction', ''),
            'confidence': result.get('vocab', {}).get('confidence', 0),
            'metadata': {
                'device': device,
                'model': model_info.get('checkpoint_path', str(resolve_checkpoint_path()))
            }
        })
    except Exception as exc:
        return jsonify({'error': str(exc)}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.route('/favicon.ico')
def favicon():
    return '', 204

@app.route('/upload', methods=['POST'])
def upload():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file'}), 400
    
    video_file = request.files['video']
    vocab = request.form.get('vocab', '')
    area = request.form.get('area', '')
    has_emotion = request.form.get('has_emotion', 'no')
    emotion = request.form.get('emotion', '')
    
    if video_file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    original_name = video_file.filename
    _, ext = os.path.splitext(original_name)
    safe_name = f"{timestamp}{ext}"
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
    
    video_file.save(save_path)
    
    video_data = {
        'filename': safe_name,
        'original_name': original_name,
        'vocab': vocab,
        'area': area,
        'has_emotion': has_emotion,
        'emotion': emotion,
        'upload_time': datetime.now().isoformat(),
        'personal_info': None
    }
    
    data_file_path = os.path.join(DATA_FOLDER, f"{safe_name}.json")
    with open(data_file_path, 'w', encoding='utf-8') as f:
        json.dump(video_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n=== 上传信息 ===")
    print(f"视频文件名: {original_name}")
    print(f"保存路径: {save_path}")
    print(f"翻译: {vocab}")
    print(f"适用地区: {area}")
    print(f"是否存在情绪辅助表达: {has_emotion}")
    print(f"情绪: {emotion}")
    print("===============\n")
    
    return jsonify({
        'message': '上传成功',
        'filename': safe_name,
        'vocab': vocab,
        'area': area,
        'has_emotion': has_emotion,
        'emotion': emotion
    }), 200

@app.route('/save-personal-info', methods=['POST'])
def save_personal_info():
    video_id = request.form.get('video_id', '')
    name = request.form.get('name', '')
    age = request.form.get('age', '')
    gender = request.form.get('gender', '')
    reason = request.form.get('reason', '')
    
    data_file_path = os.path.join(DATA_FOLDER, f"{video_id}.json")
    if os.path.exists(data_file_path):
        with open(data_file_path, 'r', encoding='utf-8') as f:
            video_data = json.load(f)
        
        video_data['personal_info'] = {
            'name': name,
            'age': age,
            'gender': gender,
            'reason': reason
        }
        
        with open(data_file_path, 'w', encoding='utf-8') as f:
            json.dump(video_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n=== 个人信息 ===")
        print(f"关联视频: {video_id}")
        print(f"姓名/昵称/ID: {name}")
        print(f"年龄: {age}")
        print(f"性别: {gender}")
        print(f"为何使用手语: {reason}")
        print("===============\n")
    
    return jsonify({'message': '信息保存成功'}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=DEBUG_MODE)
