"""
端到端推理：检测病灶区域 → 裁剪 → 判类（支持两种判类方式）。

流程：
  1) 病灶定位检测头（lesion_detector.py，二值）检测出锚框
  2) 裁剪锚框区域，resize 224
  3) 判类（二选一）：
       a. 深度分类器（--classifier，推荐）：crop → ResNet50 深头 → 类别
       b. embedding + kNN（默认）：crop → encoder embedding → 余弦 kNN

用法:
    # 用深度分类器判类（需先跑 lesion_classifier.py 训练）
    python derm1m_diagnosis/predict_lesions.py --image a.jpg --classifier outputs/lesion_classifier.pth
    # 用 embedding + kNN 判类（默认）
    python derm1m_diagnosis/predict_lesions.py --image a.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

def load_detector(detector_path, device):
    """根据 checkpoint 自动识别检测头类型：RCNN（含 min_size 键）或 FCOS。"""
    ck = torch.load(detector_path, map_location="cpu", weights_only=False)
    if "min_size" in ck:
        from derm1m_diagnosis.lesion_detector_rcnn import LesionDetectorRCNN
        return LesionDetectorRCNN(detector_path, device)
    from derm1m_diagnosis.lesion_detector import LesionDetector
    return LesionDetector(detector_path, device)
from derm1m_diagnosis.morphology_embedding import (           # noqa: E402
    build_encoder, LESION_ZH, box_size_features, SIZE_FEAT_DIM,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
OUT_DIR = _PROJECT_ROOT / "derm1m_diagnosis" / "outputs"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.228, 0.224, 0.225]).view(1, 3, 1, 1)


def load_reference(emb_path):
    data = np.load(emb_path, allow_pickle=True)
    return data["embeddings"].astype(np.float32), data["labels"], list(data["class_names"])


def load_encoder(ckpt_path, num_classes, device):
    model, feat_dim = build_encoder("resnet50", num_classes, pretrained=False)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    return model, feat_dim


def load_classifier(ckpt_path, device):
    from derm1m_diagnosis.lesion_classifier import LesionClassifierModel
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = list(ck["class_names"])
    size_dim = int(ck.get("size_dim", SIZE_FEAT_DIM))
    model = LesionClassifierModel(len(class_names), size_dim=size_dim)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    return model, class_names


def _crops_to_tensor(crops, device):
    x = torch.from_numpy(np.stack(crops).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
    return (x - _MEAN.to(device)) / _STD.to(device)


def _l2(X):
    X = X.astype(np.float64)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


@torch.no_grad()
def embed_crops(encoder, crops, device, batch_size=32):
    embs = []
    for i in range(0, len(crops), batch_size):
        x = _crops_to_tensor(crops[i:i + batch_size], device)
        embs.append(encoder(x).cpu().numpy().astype(np.float32))
    return np.vstack(embs)


@torch.no_grad()
def classify_crops_classifier(classifier, crops, sizes, device, batch_size=32):
    """深度分类器判类（含框尺寸显式特征）：返回 (preds[N], confs[N])。"""
    preds, confs = [], []
    for i in range(0, len(crops), batch_size):
        x = _crops_to_tensor(crops[i:i + batch_size], device)
        sz = torch.from_numpy(sizes[i:i + batch_size].astype(np.float32)).to(device)
        prob = torch.softmax(classifier.classify(x, sz), dim=1)
        preds.append(prob.argmax(1).cpu().numpy())
        confs.append(prob.max(1).values.cpu().numpy())
    return np.concatenate(preds), np.concatenate(confs)


def classify_knn(embs, ref_emb, ref_labels, k=5):
    """余弦 kNN 判类：返回 (preds[N], confs[N])。"""
    q = _l2(embs)
    r = _l2(ref_emb)
    sim = q @ r.T
    preds, confs = [], []
    for i in range(sim.shape[0]):
        order = np.argsort(-sim[i])[:k]
        cnt = Counter(int(ref_labels[j]) for j in order)
        pred = cnt.most_common(1)[0][0]
        preds.append(pred)
        confs.append(cnt[pred] / k)
    return np.array(preds), np.array(confs, dtype=np.float32)


def predict_image(image_path, detector, device, score_thresh=None,
                  classifier=None, encoder=None, ref_emb=None, ref_labels=None, k=5):
    """对一张图端到端：检测 → 裁剪 → 判类（classifier 或 embedding+kNN）。"""
    img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    boxes, scores, count_reg = detector.detect(img_rgb, score_thresh)
    results = []
    if len(boxes) == 0:
        return img, results, count_reg

    crops = []
    crop_boxes = []
    for (x1, y1, x2, y2) in boxes:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(img_rgb.shape[1], int(x2)), min(img_rgb.shape[0], int(y2))
        crop_boxes.append([x1, y1, x2, y2])
        if x2 <= x1 or y2 <= y1:
            crops.append(np.zeros((224, 224, 3), np.uint8))
            continue
        crop = img_rgb[y1:y2, x1:x2]
        crops.append(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA))

    img_h, img_w = img_rgb.shape[:2]
    if classifier is not None:
        sizes = box_size_features(np.array(crop_boxes, dtype=np.float64), img_w, img_h)
        preds, confs = classify_crops_classifier(classifier, crops, sizes, device)
    else:
        embs = embed_crops(encoder, crops, device)
        preds, confs = classify_knn(embs, ref_emb, ref_labels, k)

    for i, ((x1, y1, x2, y2), score) in enumerate(zip(boxes, scores)):
        results.append({
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "class_idx": int(preds[i]),
            "confidence": round(float(confs[i]), 4),
            "det_score": round(float(score), 4),
        })
    return img, results, count_reg


def draw_annotations(img_bgr, results, class_names, out_path):
    for r in results:
        x1, y1, x2, y2 = r["bbox"]
        cls = class_names[r["class_idx"]]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label_en = f"{cls} {r['confidence']:.2f}"
        cv2.putText(img_bgr, label_en, (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imencode(Path(out_path).suffix, img_bgr)[1].tofile(str(out_path))


def main():
    ap = argparse.ArgumentParser(description="检测 → 裁剪 → 判类（分类器 或 embedding+kNN）")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=str)
    g.add_argument("--dir", type=str)
    ap.add_argument("--detector", type=str, default=str(OUT_DIR / "lesion_detector.pth"))
    ap.add_argument("--classifier", type=str, default=None,
                    help="深度分类器 checkpoint（提供则用它判类，否则用 embedding+kNN）")
    ap.add_argument("--encoder", type=str, default=str(OUT_DIR / "morph_embedder_gpu.pth"))
    ap.add_argument("--reference", type=str, default=str(OUT_DIR / "morph_embeddings_gpu.npz"))
    ap.add_argument("--score_thresh", type=float, default=None,
                    help="检测分数阈值（默认用检测头 checkpoint 里保存的 F1 最优点阈值）")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR / "predictions"))
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    detector = load_detector(args.detector, device)

    classifier = None
    encoder = ref_emb = ref_labels = None
    if args.classifier:
        classifier, class_names = load_classifier(args.classifier, device)
        print(f"判类方式: 深度分类器（{len(class_names)} 类）")
    else:
        ref_emb, ref_labels, class_names = load_reference(args.reference)
        encoder, feat_dim = load_encoder(args.encoder, len(class_names), device)
        print(f"判类方式: embedding + kNN（{feat_dim} 维, {len(ref_emb)} 个参考病灶）")

    paths = [Path(args.image)] if args.image else \
        sorted(p for p in Path(args.dir).iterdir()
               if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for p in paths:
        img, results, count_reg = predict_image(p, detector, device, args.score_thresh,
                                                classifier, encoder, ref_emb, ref_labels, args.k)
        # 补上类别名
        for r in results:
            cls = class_names[r["class_idx"]]
            r["class"] = cls
            r["class_zh"] = LESION_ZH.get(cls, cls)
        all_results[str(p)] = results
        n_count = int(round(count_reg)) if count_reg is not None else len(results)
        print(f"\n【{p.name}】病灶数量(计数回归)={n_count}，检出并判类 {len(results)} 个:")
        for r in results:
            print(f"  {r['class_zh']}({r['class']}) conf={r['confidence']:.3f} "
                  f"bbox={r['bbox']}")
        vis_path = out_dir / f"{p.stem}_pred.jpg"
        draw_annotations(img, results, class_names, str(vis_path))

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(all_results, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
        print(f"\n结果 JSON 已保存: {args.out_json}")
    print(f"可视化已保存到: {out_dir}")


if __name__ == "__main__":
    main()
