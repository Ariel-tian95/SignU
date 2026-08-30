# 本次修改文件清单

此文件夹保留了项目中的原目录结构。将文件合并回项目时，请按相同路径放置。

## training

- `pretrain_gesture_classifier.py`：新增有标签的手势分类预训练流程，支持从目录、清单、文件名和视频标题读取标签。
- `config.py`：增加训练集增强视图数量配置 `AUGMENT_COPIES`。
- `dataset.py`：增加只对训练集生成重复增强视图的逻辑，不修改验证集和测试集。
- `train.py`：增加 `--augment_copies` 参数，并接入普通训练和交叉验证流程。
- `extract_features.py`：兼容 MediaPipe Tasks API；解决 `.task` 模型无法从中文路径加载的问题。

## SignU-collector

- `app.py`：接入实时视频预测接口，并使用当前效果较好的模型检查点。
- `templates/realtime.html`：实时摄像头识别页面；显示名称已改为“在线翻译”。
- `templates/index.html`：首页实时识别入口显示名称已改为“在线翻译”。

说明：训练生成的数据、增强数据集和模型权重体积较大，未包含在此源码分享文件夹中。
