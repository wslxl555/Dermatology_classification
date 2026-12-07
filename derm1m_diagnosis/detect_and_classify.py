"""
检测/标注框 → 皮损 crop → embedding 特征空间最近邻分类 → 输出类型与数量。

两种取框来源：
  gt         ：labeled/ 的 .json 标注框（用于验证分类器，本地即可跑）
  detection  ：检测头输出的框（需先训练 14 类检测 checkpoint，在 GPU 服务器跑）

对每个框 crop → LesionEmbeddingClassifier 编码 → 找距离最近的类别原型（特征点）→
判定皮损类型，最后按图汇总每类数量。

用法:
    # GT 框验证（本地 CPU）
    python derm1m_diagnosis/detect_and_classify.py --boxes-from gt

    # 检测框（服务器，需 14 类 checkpoint）
    python derm1m_diagnosis/detect_and_classify.py --boxes-from detection \
        --checkpoint outputs/checkpoints/best.pth --dir labeled
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from derm1m_diagnosis.map_lesions import (            # noqa: E402
    parse_json_shapes, find_image_for_json, _load_parse_label,
)
from derm1m_diagnosis.morphology_embedding import PRIORITY  # noqa: E402
from derm1m_diagnosis.embedding_classifier import LesionEmbeddingClassifier  # noqa: E402

CKPT = _PROJECT_ROOT / "derm1m_diagnosis" / "outputs" / "morph_embedder_gpu.pth"
NPZ = _PROJECT_ROOT / "derm1m_diagnosis" / "outputs" / "morph_embeddings_gpu.npz"


def _read_rgb(img_path):
    img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None


def _gt_priority_label(parse_label, raw_label):
    dets = parse_label(raw_label)
    if not dets:
        return None
    return next((p for p in PRIORITY if p in dets), dets[0])


def _classify_boxes(clf, img_rgb, boxes):
    """对一组 bbox crop → NN 分类，返回 [{bbox, type, distance, sim, confidence}]。"""
    h, w = img_rgb.shape[:2]
    out = []
    for (x1, y1, x2, y2) in boxes:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        r = clf.classify_crop(img_rgb[y1:y2, x1:x2])
        out.append({"bbox": [x1, y1, x2, y2], "type": r["label"],
                    "distance": r["distance"], "confidence": r["confidence"]})
    return out


def run_gt(clf, root):
    """GT 框模式：labeled/ .json 框 → 分类 → 与 GT 优先级标签比对。"""
    parse_label = _load_parse_label()
    rows = []
    total_correct = total_lesions = 0

    for jp in sorted(Path(root).rglob("*.json")):
        img_path = find_image_for_json(jp)
        if img_path is None:
            continue
        img = _read_rgb(img_path)
        if img is None:
            continue
        shapes = parse_json_shapes(jp)  # [(raw_label, bbox), ...]
        if not shapes:
            continue

        lesions = _classify_boxes(clf, img, [bb for _, bb in shapes])
        pred_counts = Counter(l["type"] for l in lesions)
        gt_counts = Counter()
        correct = 0
        for (raw, _bb), l in zip(shapes, lesions):
            gt = _gt_priority_label(parse_label, raw)
            gt_counts[gt] += 1
            if gt == l["type"]:
                correct += 1

        total_correct += correct
        total_lesions += len(lesions)
        rows.append({
            "image": jp.stem,
            "folder": jp.parent.name,
            "n_lesions": len(lesions),
            "pred_counts": "、".join(f"{t}×{n}" for t, n in sorted(pred_counts.items())),
            "gt_counts": "、".join(f"{t}×{n}" for t, n in sorted(gt_counts.items())),
            "n_correct": correct,
            "accuracy": round(correct / len(lesions), 4) if lesions else None,
        })

    acc = total_correct / total_lesions if total_lesions else 0.0
    return rows, acc, total_lesions


def run_detection(clf, checkpoint, root, conf_thresh):
    """检测框模式：检测头出框 → crop → 分类。需 14 类检测 checkpoint。"""
    from dermatology_detection.inference.detect_lesions import load_model, detect
    from dermatology_detection.data.transforms import get_val_transforms

    device = clf.device
    model, transform, image_size = load_model(checkpoint, device)
    rows = []
    for img_path in sorted(Path(root).rglob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        img = _read_rgb(img_path)
        if img is None:
            continue
        dets = detect(model, transform, image_size, img, device, conf_thresh)
        lesions = _classify_boxes(clf, img, [d["bbox"] for d in dets])
        pred_counts = Counter(l["type"] for l in lesions)
        rows.append({
            "image": img_path.stem,
            "folder": img_path.parent.name,
            "n_lesions": len(lesions),
            "pred_counts": "、".join(f"{t}×{n}" for t, n in sorted(pred_counts.items())),
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description="检测框 → embedding 最近邻分类 → 类型+数量")
    ap.add_argument("--boxes-from", choices=["gt", "detection"], default="gt")
    ap.add_argument("--root", type=str, default=str(_PROJECT_ROOT / "labeled"))
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--conf_threshold", type=float, default=0.05)
    ap.add_argument("--out", type=str, default=str(
        _PROJECT_ROOT / "derm1m_diagnosis" / "outputs" / "lesion_types_counts.csv"))
    args = ap.parse_args()

    print(f"加载 embedding 分类器 ...")
    clf = LesionEmbeddingClassifier(CKPT, NPZ)
    print(f"类别原型数: {len(clf.class_names)} = {clf.class_names}")

    if args.boxes_from == "gt":
        rows, acc, n = run_gt(clf, args.root)
        print(f"\nGT 框验证：共 {n} 个病灶，最近邻分类准确率 = {acc:.4f}")
    else:
        if not args.checkpoint:
            raise SystemExit("detection 模式需要 --checkpoint")
        rows = run_detection(clf, args.checkpoint, args.root, args.conf_threshold)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"已写入 {out_path} ({len(rows)} 张图)")

    # 展示前 3 张
    for r in rows[:3]:
        print(f"\n  {r['image']}  ({r['folder']})  {r.get('n_lesions', '?')} 个病灶")
        print(f"    pred: {r['pred_counts']}")
        if "gt_counts" in r:
            print(f"    gt  : {r['gt_counts']}   正确 {r['n_correct']}/{r['n_lesions']}")


if __name__ == "__main__":
    main()
