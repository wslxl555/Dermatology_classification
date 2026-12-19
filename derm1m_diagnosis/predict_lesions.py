"""
端到端推理：检测病灶区域 → 裁剪 → 嵌入特征空间 → 判断皮损类别。

流程：
  1) 病灶定位检测头（lesion_detector.py 训练）检测出锚框
  2) 裁剪锚框区域，resize 224
  3) 形态 encoder（run_gpu_experiment.py 训练）把区域映射到 2048 维 embedding
  4) 与参考 embedding（15 类病灶形态）做余弦 kNN，判断该区域皮损类别

用法（需先有 detector + encoder + reference embedding 三个产物）:
    python derm1m_diagnosis/predict_lesions.py --image a.jpg
    python derm1m_diagnosis/predict_lesions.py --dir images/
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

from derm1m_diagnosis.lesion_detector import LesionDetector  # noqa: E402
from derm1m_diagnosis.morphology_embedding import (           # noqa: E402
    build_encoder, LESION_ZH,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
OUT_DIR = _PROJECT_ROOT / "derm1m_diagnosis" / "outputs"


def load_reference(emb_path):
    data = np.load(emb_path, allow_pickle=True)
    return data["embeddings"].astype(np.float32), data["labels"], list(data["class_names"])


def load_encoder(ckpt_path, num_classes, device):
    model, feat_dim = build_encoder("resnet50", num_classes, pretrained=False)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    return model, feat_dim


def _l2(X):
    X = X.astype(np.float64)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


@torch.no_grad()
def embed_crops(encoder, crops, device, batch_size=32):
    """crops: list[np RGB uint8]，返回 (N, feat_dim) embedding。"""
    embs = []
    for i in range(0, len(crops), batch_size):
        batch = crops[i:i + batch_size]
        x = torch.from_numpy(np.stack(batch).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
        x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / \
            torch.tensor([0.228, 0.224, 0.225]).view(1, 3, 1, 1)
        embs.append(encoder(x).cpu().numpy().astype(np.float32))
    return np.vstack(embs)


def classify_knn(query_emb, ref_emb, ref_labels, k=5):
    """余弦 kNN：返回 (预测类别索引, 置信度)。"""
    q = _l2(query_emb.reshape(1, -1))
    r = _l2(ref_emb)
    sim = (q @ r.T)[0]
    order = np.argsort(-sim)[:k]
    cnt = Counter(int(ref_labels[j]) for j in order)
    pred = cnt.most_common(1)[0][0]
    conf = cnt[pred] / k
    return pred, conf


def predict_image(image_path, detector, encoder, ref_emb, ref_labels, class_names,
                  device, score_thresh=0.3, k=5):
    """对一张图端到端：检测 → 裁剪 → 嵌入 → 判类。"""
    img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    boxes, scores = detector.detect(img_rgb, score_thresh)
    results = []
    if len(boxes) == 0:
        return img, results

    # 裁剪锚框区域
    crops = []
    for (x1, y1, x2, y2) in boxes:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(img_rgb.shape[1], int(x2)), min(img_rgb.shape[0], int(y2))
        if x2 <= x1 or y2 <= y1:
            crops.append(np.zeros((224, 224, 3), np.uint8))
            continue
        crop = img_rgb[y1:y2, x1:x2]
        crops.append(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA))

    embs = embed_crops(encoder, crops, device)
    for i, ((x1, y1, x2, y2), score) in enumerate(zip(boxes, scores)):
        pred, conf = classify_knn(embs[i], ref_emb, ref_labels, k)
        cls = class_names[pred]
        results.append({
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "class": cls,
            "class_zh": LESION_ZH.get(cls, cls),
            "confidence": round(conf, 4),
            "det_score": round(float(score), 4),
        })
    return img, results


def draw_annotations(img_bgr, results, out_path):
    """画框 + 类别标签（英文类别名 + 中文），保存到 out_path。"""
    for r in results:
        x1, y1, x2, y2 = r["bbox"]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{r['class']}({r['class_zh']}) {r['confidence']:.2f}"
        # cv2 不支持中文，中文用 ASCII 近似或跳过；这里只画英文
        label_en = f"{r['class']} {r['confidence']:.2f}"
        cv2.putText(img_bgr, label_en, (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imencode(Path(out_path).suffix, img_bgr)[1].tofile(str(out_path))


def main():
    ap = argparse.ArgumentParser(description="检测 → 裁剪 → 嵌入 → 判类")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=str)
    g.add_argument("--dir", type=str)
    ap.add_argument("--detector", type=str, default=str(OUT_DIR / "lesion_detector.pth"))
    ap.add_argument("--encoder", type=str, default=str(OUT_DIR / "morph_embedder_gpu.pth"))
    ap.add_argument("--reference", type=str, default=str(OUT_DIR / "morph_embeddings_gpu.npz"))
    ap.add_argument("--score_thresh", type=float, default=0.3)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR / "predictions"))
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # 加载三个产物
    ref_emb, ref_labels, class_names = load_reference(args.reference)
    detector = LesionDetector(args.detector, device)
    encoder, feat_dim = load_encoder(args.encoder, len(class_names), device)
    print(f"已加载: detector + encoder({feat_dim}维) + reference({len(ref_emb)} 个病灶)")

    paths = [Path(args.image)] if args.image else \
        sorted(p for p in Path(args.dir).iterdir()
               if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for p in paths:
        img, results = predict_image(p, detector, encoder, ref_emb, ref_labels,
                                     class_names, device, args.score_thresh, args.k)
        all_results[str(p)] = results
        print(f"\n【{p.name}】检出 {len(results)} 个病灶:")
        for r in results:
            print(f"  {r['class_zh']}({r['class']}) conf={r['confidence']:.3f} "
                  f"bbox={r['bbox']}")
        vis_path = out_dir / f"{p.stem}_pred.jpg"
        draw_annotations(img, results, str(vis_path))

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(all_results, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
        print(f"\n结果 JSON 已保存: {args.out_json}")
    print(f"可视化已保存到: {out_dir}")


if __name__ == "__main__":
    main()
