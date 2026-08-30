"""
从 Collector 采集器的输出目录整理训练数据。

用法：
    python prepare_training_data.py                              # 使用默认路径
    python prepare_training_data.py --dry-run                    # 预览，不实际复制
    python prepare_training_data.py --link                       # 用符号链接代替复制（省空间）

流程：
  1. 扫描 collector/data/ 下的 JSON 元数据文件
  2. 匹配 collector/uploads/ 下的对应视频
  3. 按翻译（vocab）将视频复制到 training_videos/<vocab>/
  4. 生成 training_videos/metadata_index.json 供训练使用

metadata_index.json 格式：
  {
    "谢谢/20260602_205952": {"area": "beijing", "emotion": "happy"},
    "谢谢/20260602_210046": {"area": "beijing", "emotion": "none"}
  }
  键名 = <词类>/<视频文件主名>（不含扩展名）
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def collect_data_info(data_dir, upload_dir):
    """
    遍历 collector 的 data/ 目录，读取每个 JSON，
    匹配 uploads/ 里的视频。

    返回:
        items: list of dict
            {vocab, area, emotion, video_src, video_dst_rel, stem}
        errors: list of str
    """
    data_dir = Path(data_dir)
    upload_dir = Path(upload_dir)

    if not data_dir.exists():
        print(f"错误：元数据目录不存在 → {data_dir}")
        sys.exit(1)
    if not upload_dir.exists():
        print(f"错误：视频目录不存在 → {upload_dir}")
        sys.exit(1)

    json_files = sorted(data_dir.glob("*.json"))
    if not json_files:
        print(f"错误：{data_dir} 下没有 JSON 元数据文件")
        print("请先运行 collector (app.py) 采集一些数据。")
        sys.exit(1)

    items = []
    errors = []

    print(f"\n扫描元数据: {data_dir}")
    print(f"匹配视频目录: {upload_dir}")
    print(f"找到 {len(json_files)} 个元数据文件\n")

    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as e:
            errors.append(f"[解析失败] {jf.name}: {e}")
            continue

        vocab = meta.get("vocab", "").strip()
        if not vocab:
            errors.append(f"[无翻译] {jf.name}: vocab 字段为空，跳过")
            continue

        area = meta.get("area", "").strip()
        has_emotion = meta.get("has_emotion", "no")
        if has_emotion == "yes":
            emotion = meta.get("emotion", "").strip() or "unknown"
        else:
            emotion = "none"

        video_filename = meta.get("filename", "")
        if not video_filename:
            errors.append(f"[无视频] {jf.name}: filename 字段为空，跳过")
            continue

        video_src = upload_dir / video_filename
        if not video_src.exists():
            errors.append(f"[文件丢失] {video_filename} (来自 {jf.name}) 不在 uploads 目录中，跳过")
            continue

        video_stem = Path(video_filename).stem
        video_dst_rel = f"{vocab}/{video_filename}"  # training_videos/<vocab>/<filename>

        items.append({
            "vocab": vocab,
            "area": area or "unknown",
            "emotion": emotion,
            "video_src": video_src,
            "video_dst_rel": video_dst_rel,
            "stem": video_stem,
        })

    return items, errors


def build_metadata_index(items):
    """构建 metadata_index 字典，键 = <vocab>/<stem>"""
    index = {}
    for item in items:
        key = f"{item['vocab']}/{item['stem']}"
        index[key] = {
            "area": item["area"],
            "emotion": item["emotion"],
        }
    return index


def main(args):
    data_dir = Path(args.data_dir)
    upload_dir = Path(args.upload_dir)
    video_root = Path(args.video_root)
    metadata_path = video_root / "metadata_index.json"

    items, errors = collect_data_info(data_dir, upload_dir)

    # ── 打印错误 ──
    if errors:
        print("\n--- 以下条目被跳过 ---")
        for e in errors:
            print(f"  {e}")

    if not items:
        print("\n没有可用的数据，退出。")
        sys.exit(1)

    # ── 按翻译分组统计 ──
    from collections import Counter
    vocab_counts = Counter(item["vocab"] for item in items)

    print(f"\n{'='*50}")
    print(f"按翻译（vocab）分组:")
    for vocab, count in sorted(vocab_counts.items()):
        print(f"  {vocab}: {count} 个视频")
    print(f"{'='*50}")
    print(f"总计: {len(items)} 个有效视频")

    if args.dry_run:
        print("\n[预览模式] 不会实际复制文件")
        print("\n即将创建的目录结构和文件:")
        for item in items:
            dst = video_root / item["video_dst_rel"]
            print(f"  {dst}")
        print(f"\n即将生成的 metadata_index: {metadata_path}")
        idx = build_metadata_index(items)
        print(f"  共 {len(idx)} 条记录")
        print("\n[预览完成] 加上 --no-dry-run 或去掉 --dry-run 执行实际复制")
        return

    # ── 实际复制 ──
    print(f"\n开始复制视频到: {video_root}")
    copied = 0
    skipped = 0

    for item in items:
        dst = video_root / item["video_dst_rel"]
        dst.parent.mkdir(parents=True, exist_ok=True)

        if dst.exists():
            # 同名文件已存在 → 跳过（不覆盖）
            skipped += 1
            continue

        if args.link:
            os.link(str(item["video_src"]), str(dst))
            action = "硬链接"
        else:
            shutil.copy2(str(item["video_src"]), str(dst))
            action = "复制"

        print(f"  [{action}] {item['video_dst_rel']}")
        copied += 1

    # ── 保存 metadata_index.json ──
    metadata_index = build_metadata_index(items)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata_index, f, ensure_ascii=False, indent=2)
    print(f"\n元数据索引已保存: {metadata_path}  ({len(metadata_index)} 条)")

    print(f"\n{'='*50}")
    print(f"完成！复制 {copied} 个，跳过 {skipped} 个（已存在）")
    print(f"下一步运行: python extract_features.py")
    print(f"然后运行:  python train.py")
    print(f"{'='*50}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="整理 Collector 采集数据到训练目录")
    parser.add_argument("--upload_dir", default=config.COLLECTOR_UPLOAD_DIR, help="collector 视频目录")
    parser.add_argument("--data_dir", default=config.COLLECTOR_DATA_DIR, help="collector 元数据目录")
    parser.add_argument("--video_root", default=config.VIDEO_ROOT, help="训练视频输出目录")
    parser.add_argument("--dry-run", action="store_true", help="预览模式，不实际复制")
    parser.add_argument("--link", action="store_true", help="用硬链接代替复制（省磁盘空间）")
    args = parser.parse_args()
    main(args)
