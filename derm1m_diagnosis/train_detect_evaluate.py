"""
GPU 训练检测头 + embedding 最近邻分类 + 输出病灶「类别/数量」准确率。

流程:
  1) 训练检测头（复用 dermatology_detection/train_labeled.py，--detection_head 选头）
  2) 加载训练出的 checkpoint + morph_embedder 分类器（特征空间最近邻）
  3) 在 val 划分上：检测框 → crop → 编码 → 距离最近类别原型 → 类型 + 数量
  4) 与 GT(.json) 比对：检测召回 / 类别准确率 / 数量准确率，写 CSV + 控制台汇总

用法（GPU 服务器）:
    # 训练 fcos 并评估
    python derm1m_diagnosis/train_detect_evaluate.py --detection_head fcos --epochs 30
    # 只评估已有 checkpoint（不重训）
    python derm1m_diagnosis/train_detect_evaluate.py --skip-train \
        --checkpoint dermatology_detection/outputs/checkpoints/best.pth
    # 一次训练多个头
    python derm1m_diagnosis/train_detect_evaluate.py --heads fcos,faster_rcnn --epochs 20
"""

from __future__ import annotations

import argparse
import csv
import pickle
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DET_DIR = _PROJECT_ROOT / "dermatology_detection"
for p in (_DET_DIR, _PROJECT_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config import LESION_CLASSES, LESION_CLASSES_ZH, CHECKPOINT_DIR, OUTPUT_DIR  # noqa: E402
from models.multi_task_model import build_model  # noqa: E402
from data.transforms import get_val_transforms  # noqa: E402
from derm1m_diagnosis.embedding_classifier import LesionEmbeddingClassifier  # noqa: E402
from derm1m_diagnosis.map_lesions import parse_json_shapes, find_image_for_json  # noqa: E402
from derm1m_diagnosis.morphology_embedding import PRIORITY  # noqa: E402

EMBED_CKPT = _PROJECT_ROOT / "derm1m_diagnosis" / "outputs" / "morph_embedder_gpu.pth"
EMBED_NPZ = _PROJECT_ROOT / "derm1m_diagnosis" / "outputs" / "morph_embeddings_gpu.npz"
SPLITS_PKL = OUTPUT_DIR / "labeled_splits_trainval.pkl"
IOU_THRESH = 0.5


# =============================================================================
# 训练
# =============================================================================
def train_head(head, epochs, backbone="convnext_tiny"):
    cmd = [sys.executable, "train_labeled.py",
           "--detection_head", head, "--backbone", backbone, "--epochs", str(epochs)]
    print(f"\n>>> 训练 {head} ({backbone}, {epochs} epochs): {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=str(_DET_DIR))
    if r.returncode != 0:
        raise RuntimeError(f"训练失败: {head}")


# =============================================================================
# 检测（复用 detect_lesions.py 的加载/前向逻辑）
# =============================================================================
def load_detector(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = build_model(
        backbone_name=cfg.get("backbone", "convnext_tiny"),
        pretrained=False,
        detection_enabled=cfg.get("detection_enabled", True),
        detection_head=cfg.get("detection_head", "fcos"),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    image_size = cfg.get("image_size", (1024, 1024))
    if isinstance(image_size, int):
        image_size = (image_size, image_size)
    image_size = tuple(int(x) for x in image_size)
    transform = get_val_transforms(image_size=image_size, level="standard")
    return model, transform, image_size


@torch.no_grad()
def detect_boxes(model, transform, image_size, img_rgb, device, conf_thresh=0.05):
    t = transform(image=img_rgb, bboxes=[], class_labels=[])
    inp = t["image"].unsqueeze(0).to(device)
    out = model(inp)
    det = out.get("detection", {}) or {}
    boxes = det.get("boxes") or []
    scores = det.get("scores") or []
    if not boxes or boxes[0].numel() == 0:
        return []
    bb = boxes[0].cpu().numpy()
    ss = scores[0].cpu().numpy()
    orig_h, orig_w = img_rgb.shape[:2]
    in_h, in_w = image_size
    results = []
    for i in range(len(bb)):
        if float(ss[i]) < conf_thresh:
            continue
        x1 = int(round(bb[i][0] * orig_w / in_w))
        y1 = int(round(bb[i][1] * orig_h / in_h))
        x2 = int(round(bb[i][2] * orig_w / in_w))
        y2 = int(round(bb[i][3] * orig_h / in_h))
        results.append({"bbox": [x1, y1, x2, y2], "score": float(ss[i])})
    return results


# =============================================================================
# 评估
# =============================================================================
def _read_rgb(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    a_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    b_area = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / (a_area + b_area - inter + 1e-8)


def _gt_priority_label(parse_label, raw):
    dets = parse_label(raw)
    if not dets:
        return None
    return next((p for p in PRIORITY if p in dets), dets[0])


def evaluate(checkpoint_path, device, conf_thresh=0.05):
    """在 val 划分上评估，返回 (per-image rows, 汇总 dict)。"""
    parse_label = None

    model, transform, image_size = load_detector(checkpoint_path, device)
    clf = LesionEmbeddingClassifier(EMBED_CKPT, EMBED_NPZ, device=device)

    with open(SPLITS_PKL, "rb") as f:
        splits = pickle.load(f)
    val_samples = splits["val"]
    print(f"val 样本数: {len(val_samples)}")

    from derm1m_diagnosis.map_lesions import _load_parse_label
    parse_label = _load_parse_label()

    rows = []
    agg = {"gt_total": 0, "matched": 0, "correct_type": 0}
    pred_totals, gt_totals = [], []
    type_counter = Counter()  # type -> [pred_cnt, gt_cnt]

    for s in val_samples:
        img_path = Path(s["image_path"])
        json_path = Path(s["json_path"]) if s.get("json_path") else None
        img = _read_rgb(img_path)
        if img is None or json_path is None or not json_path.exists():
            continue

        # GT 框 + 优先级标签
        shapes = parse_json_shapes(json_path)
        gt_boxes, gt_labels = [], []
        for raw, bbox in shapes:
            lab = _gt_priority_label(parse_label, raw)
            if lab is None:
                continue
            gt_boxes.append(bbox)
            gt_labels.append(lab)

        # 检测 + embedding 分类
        dets = detect_boxes(model, transform, image_size, img, device, conf_thresh)
        pred_boxes, pred_labels = [], []
        h, w = img.shape[:2]
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            r = clf.classify_crop(img[y1:y2, x1:x2])
            pred_boxes.append([x1, y1, x2, y2])
            pred_labels.append(r["label"])

        # 贪心 IoU 匹配 pred -> gt
        matched_gt = set()
        correct = 0
        used_pred = set()
        # 对每个 gt，找 IoU 最大的未用 pred
        gt_used = [False] * len(gt_boxes)
        for j, gb in enumerate(gt_boxes):
            best_i, best_iou = -1, -1.0
            for i, pb in enumerate(pred_boxes):
                if i in used_pred:
                    continue
                iou = _iou(gb, pb)
                if iou > best_iou:
                    best_iou, best_i = iou, i
            if best_i >= 0 and best_iou >= IOU_THRESH:
                used_pred.add(best_i)
                gt_used[j] = True
                if pred_labels[best_i] == gt_labels[j]:
                    correct += 1

        n_gt = len(gt_boxes)
        n_match = sum(gt_used)
        agg["gt_total"] += n_gt
        agg["matched"] += n_match
        agg["correct_type"] += correct

        pred_cnt = Counter(pred_labels)
        gt_cnt = Counter(gt_labels)
        pred_totals.append(len(pred_boxes))
        gt_totals.append(n_gt)
        for t in set(list(pred_cnt) + list(gt_cnt)):
            p, g = pred_cnt.get(t, 0), gt_cnt.get(t, 0)
            pc, gc = type_counter.get(t, (0, 0))
            type_counter[t] = (pc + p, gc + g)

        rows.append({
            "image": img_path.stem,
            "folder": img_path.parent.name,
            "n_gt": n_gt,
            "n_pred": len(pred_boxes),
            "n_matched": n_match,
            "n_correct": correct,
            "pred_counts": "、".join(f"{t}×{n}" for t, n in sorted(pred_cnt.items())),
            "gt_counts": "、".join(f"{t}×{n}" for t, n in sorted(gt_cnt.items())),
        })

    # 汇总
    gt_total = agg["gt_total"]
    matched = agg["matched"]
    correct = agg["correct_type"]
    pred_arr = np.array(pred_totals, dtype=float)
    gt_arr = np.array(gt_totals, dtype=float)
    count_mae = float(np.mean(np.abs(pred_arr - gt_arr))) if len(gt_arr) else 0.0
    count_corr = float(np.corrcoef(pred_arr, gt_arr)[0, 1]) if len(gt_arr) > 1 else 0.0

    summary = {
        "detect_recall": round(matched / gt_total, 4) if gt_total else 0.0,
        "type_acc_matched": round(correct / matched, 4) if matched else 0.0,
        "type_acc_all": round(correct / gt_total, 4) if gt_total else 0.0,
        "count_mae": round(count_mae, 4),
        "count_corr": round(count_corr, 4),
        "gt_total": gt_total,
        "matched": matched,
        "correct_type": correct,
        "per_type": {
            t: {"pred": p, "gt": g, "diff": p - g}
            for t, (p, g) in sorted(type_counter.items(), key=lambda kv: -kv[1][1])
        },
    }
    return rows, summary


def _print_summary(head, summary):
    print(f"\n{'=' * 60}\n检测头: {head}\n{'=' * 60}")
    print(f"  检测召回 (IoU≥{IOU_THRESH}):  {summary['detect_recall']:.4f}  "
          f"({summary['matched']}/{summary['gt_total']})")
    print(f"  类别准确率 (已检出的):       {summary['type_acc_matched']:.4f}  "
          f"({summary['correct_type']}/{summary['matched']})")
    print(f"  类别准确率 (全部 GT):        {summary['type_acc_all']:.4f}")
    print(f"  数量 MAE (每图总病灶数):     {summary['count_mae']:.4f}")
    print(f"  数量相关 (Pearson):          {summary['count_corr']:.4f}")
    print(f"\n  各类型 预测/GT 数量:")
    for t, m in summary["per_type"].items():
        zh = LESION_CLASSES_ZH.get(t, t)
        print(f"    {t:16s}({zh})  pred={m['pred']:5d}  gt={m['gt']:5d}  diff={m['diff']:+5d}")


def main():
    ap = argparse.ArgumentParser(description="训练检测头 + embedding 分类 + 类别/数量准确率")
    ap.add_argument("--detection_head", default="fcos")
    ap.add_argument("--heads", default=None, help="逗号分隔的多个头，如 fcos,faster_rcnn")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--checkpoint", default=None,
                    help="--skip-train 时指定 checkpoint；训练时默认用 best.pth")
    ap.add_argument("--conf_threshold", type=float, default=0.05)
    ap.add_argument("--out", default=str(_PROJECT_ROOT / "derm1m_diagnosis"
                                         / "outputs" / "detect_eval.csv"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    heads = args.heads.split(",") if args.heads else [args.detection_head]

    all_rows = []
    for head in heads:
        ckpt = args.checkpoint
        if not args.skip_train:
            train_head(head, args.epochs, args.backbone)
            ckpt = str(CHECKPOINT_DIR / "best.pth")
        else:
            ckpt = ckpt or str(CHECKPOINT_DIR / "best.pth")

        rows, summary = evaluate(ckpt, device, args.conf_threshold)
        _print_summary(head, summary)
        for r in rows:
            r["head"] = head
        all_rows.extend(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n已写入 {out_path} ({len(all_rows)} 行)")


if __name__ == "__main__":
    main()
