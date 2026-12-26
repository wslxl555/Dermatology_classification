"""
按图分组划分的 kNN 评估（避免同图病灶泄漏）。

与 morphology_embedding 的 leave-one-out kNN（0.9683）不同，这里把「图」作为
划分单元：参考集来自 train 图的病灶 embedding，查询集来自 val 图的病灶 embedding，
同一张图的病灶绝不会同时出现在参考集与查询集。给出更诚实的泛化 kNN 准确率。

优先复用 morph_embeddings_gpu.npz（若与当前 labeled 数据同序）；否则用当前数据
重新提取 crop 并用 morph_embedder_gpu.pth 重新编码（CPU 亦可，约数分钟）。

用法（本地 CPU）:
    python derm1m_diagnosis/eval_knn_image_split.py --k 5 --val-size 0.15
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

_DET_DIR = _PROJECT_ROOT / "dermatology_detection"
if str(_DET_DIR) not in sys.path:
    sys.path.insert(0, str(_DET_DIR))

from sklearn.model_selection import train_test_split  # noqa: E402

from derm1m_diagnosis.morphology_embedding import (     # noqa: E402
    find_image_for_json, extract_patient_id, LESION_IDX, LESION_CLASSES, PRIORITY,
    LESION_ZH, extract_crops_array, build_encoder, extract_embeddings,
)
from data.label_mapping import parse_label  # noqa: E402

NPZ = _PROJECT_ROOT / "derm1m_diagnosis" / "outputs" / "morph_embeddings_gpu.npz"
CKPT = _PROJECT_ROOT / "derm1m_diagnosis" / "outputs" / "morph_embedder_gpu.pth"


def trace_crops_with_image(labeled_root, min_size=8):
    """按 extract_crops_array 的同一顺序，额外记录每个病灶所属图片路径。

    返回 (image_keys[N], raw_idx[N], patients[N])，其中 raw_idx 是 LESION_CLASSES 下标，
    与 extract_crops_array 内部的 raw_idx 完全一致。
    """
    labeled = Path(labeled_root)
    image_keys, raw_idx, patients = [], [], []
    for jp in sorted(labeled.rglob("*.json")):
        img_path = find_image_for_json(jp)
        if img_path is None:
            continue
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pid = extract_patient_id(img_path.name)
        data = json.loads(jp.read_text(encoding="utf-8"))
        for s in data.get("shapes", []):
            if s.get("shape_type", "rectangle") != "rectangle":
                continue
            pts = s.get("points") or []
            if len(pts) < 2:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            if x2 - x1 < min_size or y2 - y1 < min_size:
                continue
            dets = parse_label(s.get("label", ""))
            if not dets:
                continue
            lab = next((p for p in PRIORITY if p in dets), dets[0])
            crop = img_rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            image_keys.append(str(img_path))
            raw_idx.append(LESION_IDX[lab])
            patients.append(pid)
    return np.array(image_keys), np.array(raw_idx), np.array(patients)


def _l2(X):
    X = X.astype(np.float64)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def knn_eval_image_split(embeddings, labels, image_keys, k=5, val_size=0.15, seed=42):
    """按图划分：train 图做参考集，val 图做查询集，余弦 kNN 分类。"""
    uniq = np.unique(image_keys)
    tr_keys, va_keys = train_test_split(uniq, test_size=val_size, random_state=seed)
    tr_mask = np.isin(image_keys, tr_keys)
    va_mask = np.isin(image_keys, va_keys)

    ref = _l2(embeddings[tr_mask])
    ref_labels = labels[tr_mask]
    q = _l2(embeddings[va_mask])
    q_labels = labels[va_mask]

    sim = q @ ref.T
    order = np.argsort(-sim, axis=1)[:, :k]
    preds = np.array([Counter(int(ref_labels[j]) for j in order[i]).most_common(1)[0][0]
                      for i in range(sim.shape[0])])
    acc = float((preds == q_labels).mean())

    return {
        "n_images": len(uniq),
        "n_train_images": len(tr_keys),
        "n_val_images": len(va_keys),
        "n_train_crops": int(tr_mask.sum()),
        "n_val_crops": int(va_mask.sum()),
        "k": k,
        "acc": acc,
        "preds": preds,
        "q_labels": q_labels,
    }


def main():
    ap = argparse.ArgumentParser(description="按图分组划分的 kNN 评估")
    ap.add_argument("--labeled_root", type=str, default=str(_PROJECT_ROOT / "labeled"))
    ap.add_argument("--npz", type=str, default=str(NPZ))
    ap.add_argument("--ckpt", type=str, default=str(CKPT))
    ap.add_argument("--min_size", type=int, default=8)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--val-size", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print("追踪病灶 -> 图片映射（与 extract_crops_array 同序）...")
    image_keys, raw_idx, patients = trace_crops_with_image(args.labeled_root, args.min_size)
    print(f"追踪到 {len(image_keys)} 个病灶 crop")

    present = sorted(set(raw_idx.tolist()))
    remap = {old: new for new, old in enumerate(present)}
    class_names = [LESION_CLASSES[i] for i in present]

    embeddings = None
    labels = None
    data = np.load(args.npz, allow_pickle=True)
    npz_labels = data["labels"].astype(np.int64)
    my_labels = np.array([remap[i] for i in raw_idx], dtype=np.int64)
    order_ok = (len(my_labels) == len(npz_labels)) and bool((my_labels == npz_labels).all())

    if order_ok:
        embeddings = data["embeddings"].astype(np.float32)
        labels = npz_labels
        print(f"复用已有 embedding: {embeddings.shape}（与当前数据同序）")
    else:
        print(f"npz（{len(npz_labels)}）与当前数据（{len(my_labels)}）不一致，"
              f"重新提取 crop 并编码...")
        crops, labels, _patients, class_names2 = extract_crops_array(
            args.labeled_root, args.min_size)
        assert len(crops) == len(image_keys), (len(crops), len(image_keys))
        model, _ = build_encoder("resnet50", len(class_names2), pretrained=False)
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        model.to(device).eval()
        print(f"编码 {len(crops)} 个 crop（设备 {device}）...")
        embeddings = extract_embeddings(model, crops, device)
        class_names = class_names2

    res = knn_eval_image_split(embeddings, labels, image_keys,
                               k=args.k, val_size=args.val_size, seed=args.seed)
    print("\n" + "=" * 60)
    print("按图分组划分的 kNN 评估结果")
    print("=" * 60)
    print(f"图片总数: {res['n_images']}  (train {res['n_train_images']} / "
          f"val {res['n_val_images']})")
    print(f"病灶 crop: 参考集 {res['n_train_crops']} / 查询集 {res['n_val_crops']}")
    print(f"kNN (k={res['k']}) 准确率: {res['acc']:.4f}")

    print("\n各类别准确率（val 查询集）:")
    per = {}
    for c in range(len(class_names)):
        idx = np.where(res["q_labels"] == c)[0]
        if len(idx):
            per[c] = float((res["preds"][idx] == c).mean())
    for c, acc_c in sorted(per.items(), key=lambda kv: -kv[1]):
        n = int((res["q_labels"] == c).sum())
        print(f"  {LESION_ZH.get(class_names[c], class_names[c]):8s}"
              f"({class_names[c]:16s}) n={n:4d}  acc={acc_c:.4f}")


if __name__ == "__main__":
    main()
