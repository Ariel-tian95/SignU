const DEFAULT_LABELS = ['你好', '谢谢', '再见', '老师', '同学', '你们', '我很好', '我不知道'];

function normalizeScores(scores) {
    const total = scores.reduce((sum, item) => sum + item.probability, 0) || 1;
    return scores
        .map(item => ({
            label: item.label,
            probability: Math.max(0, Math.min(1, item.probability / total))
        }))
        .sort((a, b) => b.probability - a.probability);
}

export function averagePredictions(predictionFrames, topK = 3) {
    const totals = new Map();

    predictionFrames.flat().forEach(item => {
        totals.set(item.label, (totals.get(item.label) || 0) + item.probability);
    });

    const averaged = Array.from(totals.entries()).map(([label, probability]) => ({
        label,
        probability: probability / Math.max(1, predictionFrames.length)
    }));

    return normalizeScores(averaged).slice(0, topK);
}

export class GestureRecognitionModel {
    constructor(options = {}) {
        this.labels = options.labels || DEFAULT_LABELS;
        this.canvas = document.createElement('canvas');
        this.canvas.width = options.width || 160;
        this.canvas.height = options.height || 120;
        this.context = this.canvas.getContext('2d', { willReadFrequently: true });
        this.previousFrame = null;
        this.ready = false;
    }

    async load() {
        try {
            // TODO: 在这里加载真实模型，例如 TensorFlow.js / ONNX Runtime Web / 后端模型配置。
            // 替换真实模型时，保留 predict(videoElement) 返回 [{ label, probability }] 即可。
            await new Promise(resolve => window.setTimeout(resolve, 250));
            this.ready = true;
        } catch (error) {
            throw new Error(`模型加载失败：${error.message}`);
        }
    }

    async predict(videoElement) {
        if (!this.ready) {
            throw new Error('模型尚未加载完成');
        }

        if (!videoElement || videoElement.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
            return this.getIdlePrediction();
        }

        // TODO: 接入真实模型时，从这里改成：
        // 1. 从 videoElement/canvas 提取关键点或图像张量；
        // 2. 调用真实模型；
        // 3. 返回所有类别概率，格式为 [{ label: '你好', probability: 0.923 }, ...]。
        const features = this.extractSimpleFrameFeatures(videoElement);
        return this.mockPredict(features);
    }

    extractSimpleFrameFeatures(videoElement) {
        const { canvas, context } = this;
        context.drawImage(videoElement, 0, 0, canvas.width, canvas.height);
        const image = context.getImageData(0, 0, canvas.width, canvas.height);
        const data = image.data;
        let brightness = 0;
        let warmPixels = 0;
        let changedPixels = 0;

        for (let i = 0; i < data.length; i += 4) {
            const r = data[i];
            const g = data[i + 1];
            const b = data[i + 2];
            brightness += (r + g + b) / 3;

            if (r > 70 && g > 35 && b > 20 && r > b * 1.15 && r > g * 0.85) {
                warmPixels++;
            }

            if (this.previousFrame) {
                const delta = Math.abs(r - this.previousFrame[i]) +
                    Math.abs(g - this.previousFrame[i + 1]) +
                    Math.abs(b - this.previousFrame[i + 2]);
                if (delta > 55) {
                    changedPixels++;
                }
            }
        }

        this.previousFrame = new Uint8ClampedArray(data);

        const pixelCount = canvas.width * canvas.height;
        return {
            brightness: brightness / pixelCount / 255,
            handLikeRatio: warmPixels / pixelCount,
            motionRatio: changedPixels / pixelCount
        };
    }

    mockPredict(features) {
        if (features.handLikeRatio < 0.015 && features.motionRatio < 0.01) {
            return this.getIdlePrediction();
        }

        const seed = features.brightness * 2.7 + features.handLikeRatio * 12 + features.motionRatio * 8;
        const rawScores = this.labels.map((label, index) => ({
            label,
            probability: 0.08 + Math.abs(Math.sin(seed + index * 1.37)) * (index < 3 ? 1.1 : 0.72)
        }));

        rawScores[0].probability += features.handLikeRatio * 4.5;
        rawScores[1].probability += features.motionRatio * 3.5;
        rawScores[2].probability += Math.max(0, 0.18 - features.motionRatio) * 1.2;

        return normalizeScores(rawScores);
    }

    getIdlePrediction() {
        return normalizeScores([
            { label: '请把手放入画面', probability: 0.72 },
            { label: '你好', probability: 0.16 },
            { label: '谢谢', probability: 0.12 }
        ]);
    }
}

export class BackendGestureRecognitionModel {
    constructor(options = {}) {
        this.statusUrl = options.statusUrl || '/api/realtime/model-status';
        this.predictUrl = options.predictUrl || '/api/realtime/predict';
        this.ready = false;
    }

    async load() {
        const response = await fetch(this.statusUrl);
        const data = await response.json().catch(() => ({}));

        if (!response.ok || !data.ready) {
            throw new Error(data.error || '模型加载失败');
        }

        this.ready = true;
        return data;
    }

    async predictClip(videoBlob) {
        if (!this.ready) {
            throw new Error('模型尚未加载完成');
        }

        const formData = new FormData();
        formData.append('video', videoBlob, 'realtime-gesture.webm');

        const response = await fetch(this.predictUrl, {
            method: 'POST',
            body: formData
        });
        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
            throw new Error(data.error || '识别失败');
        }

        return data.top3 || [];
    }
}
