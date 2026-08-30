import { BackendGestureRecognitionModel } from './gestureModel.js';

const CONFIG = {
    firstCountdownSeconds: 3,
    stableDelayMs: 800,
    clipDurationMs: 2200,
    resultHoldMs: 700
};

const elements = {
    video: document.getElementById('cameraPreview'),
    status: document.getElementById('statusText'),
    countdown: document.getElementById('countdownText'),
    error: document.getElementById('errorMessage'),
    start: document.getElementById('startButton'),
    pause: document.getElementById('pauseButton'),
    restart: document.getElementById('restartButton'),
    topList: document.getElementById('topList')
};

const model = new BackendGestureRecognitionModel();
let stream = null;
let running = false;
let roundToken = 0;

function sleep(ms) {
    return new Promise(resolve => window.setTimeout(resolve, ms));
}

function setStatus(message, countdown = '') {
    elements.status.textContent = message;
    elements.countdown.textContent = countdown;
}

function setError(message) {
    elements.error.textContent = message;
    elements.error.hidden = !message;
}

function setButtons() {
    elements.start.disabled = running;
    elements.pause.disabled = !running;
    elements.restart.disabled = false;
}

function renderTopResults(results) {
    const normalized = results.length ? results : [
        { label: '等待识别', probability: 0 },
        { label: '等待识别', probability: 0 },
        { label: '等待识别', probability: 0 }
    ];

    elements.topList.innerHTML = normalized.slice(0, 3).map((item, index) => {
        const probability = (Number(item.probability || 0) * 100).toFixed(1);
        return `
            <li>
                <span>Top ${index + 1}：${item.label}</span>
                <strong>${probability}%</strong>
            </li>
        `;
    }).join('');
}

function getSupportedMimeType() {
    const candidates = [
        'video/webm;codecs=vp8',
        'video/webm',
        'video/mp4'
    ];
    return candidates.find(type => MediaRecorder.isTypeSupported(type)) || '';
}

function recordVideoClip(mediaStream, durationMs) {
    return new Promise((resolve, reject) => {
        if (!window.MediaRecorder) {
            reject(new Error('当前浏览器不支持 MediaRecorder，无法录制识别片段。'));
            return;
        }

        const chunks = [];
        const options = {};
        const mimeType = getSupportedMimeType();
        if (mimeType) {
            options.mimeType = mimeType;
        }

        const recorder = new MediaRecorder(mediaStream, options);

        recorder.ondataavailable = event => {
            if (event.data && event.data.size > 0) {
                chunks.push(event.data);
            }
        };
        recorder.onerror = event => reject(event.error || new Error('录制识别片段失败'));
        recorder.onstop = () => {
            resolve(new Blob(chunks, { type: mimeType || 'video/webm' }));
        };

        recorder.start();
        window.setTimeout(() => {
            if (recorder.state !== 'inactive') {
                recorder.stop();
            }
        }, durationMs);
    });
}

async function ensureCamera() {
    if (stream) {
        return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('当前浏览器不支持摄像头访问，请使用 Chrome、Edge、Firefox 或 Safari。');
    }

    setStatus('摄像头加载中');
    stream = await navigator.mediaDevices.getUserMedia({
        video: {
            facingMode: 'user',
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30, max: 30 }
        },
        audio: false
    });

    elements.video.srcObject = stream;
    await elements.video.play();
}

async function ensureModel() {
    setStatus('模型加载中');
    await model.load();
}

async function countdown(seconds, token) {
    for (let remaining = seconds; remaining > 0; remaining--) {
        if (!running || token !== roundToken) {
            return false;
        }
        setStatus('请准备手势', String(remaining));
        await sleep(1000);
    }
    return running && token === roundToken;
}

async function recognitionLoop(token) {
    const ready = await countdown(CONFIG.firstCountdownSeconds, token);
    if (!ready) {
        return;
    }

    while (running && token === roundToken) {
        setStatus('请把手放入画面');
        await sleep(CONFIG.stableDelayMs);

        if (!running || token !== roundToken) {
            break;
        }

        setStatus('正在识别');
        const clip = await recordVideoClip(stream, CONFIG.clipDurationMs);

        if (!running || token !== roundToken) {
            break;
        }

        const top3 = await model.predictClip(clip);
        renderTopResults(top3);
        setStatus('识别完成/继续识别中');
        await sleep(CONFIG.resultHoldMs);
    }
}

async function startRecognition() {
    if (running) {
        return;
    }

    setError('');
    running = true;
    roundToken += 1;
    setButtons();

    try {
        await ensureCamera();
        await ensureModel();
        await recognitionLoop(roundToken);
    } catch (error) {
        running = false;
        const denied = error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError';
        setError(denied ? '摄像头权限被拒绝，请在浏览器设置中允许摄像头权限后重试。' : error.message);
        setStatus('识别已停止');
    } finally {
        setButtons();
    }
}

function pauseRecognition() {
    running = false;
    roundToken += 1;
    setStatus('已暂停');
    setButtons();
}

function restartRecognition() {
    pauseRecognition();
    renderTopResults([]);
    window.setTimeout(startRecognition, 120);
}

function stopCameraOnLeave() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
}

elements.start.addEventListener('click', startRecognition);
elements.pause.addEventListener('click', pauseRecognition);
elements.restart.addEventListener('click', restartRecognition);
window.addEventListener('beforeunload', stopCameraOnLeave);

renderTopResults([]);
setButtons();
window.setTimeout(startRecognition, 300);
