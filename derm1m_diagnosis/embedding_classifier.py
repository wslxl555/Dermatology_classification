"""
皮损形态 embedding 分类器。

用 morph_embedder_gpu.pth（ResNet50 编码器）把病灶 crop 编码到 2048 维特征空间，
再在特征空间里找「距离最近的类别原型（特征点）」判定皮损类型。

原型 = 训练集每个类别的 embedding 均值（L2 归一化）。
距离 = 余弦距离 (1 - 余弦相似度)；confidence = 对各类余弦相似度做 softmax 的相对置信度。

用法:
    clf = LesionEmbeddingClassifier(ckpt_path, npz_path)
    r = clf.classify_crop(crop_rgb)   # crop_rgb: (H,W,3) uint8 RGB
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from derm1m_diagnosis.morphology_embedding import build_encoder  # noqa: E402

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.228, 0.224, 0.225], dtype=np.float32)
IMG_SIZE = 224


class LesionEmbeddingClassifier:
    def __init__(self, checkpoint_path, npz_path, device=None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.class_names = list(ckpt["class_names"])
        num_classes = len(self.class_names)

        model, feat_dim = build_encoder("resnet50", num_classes, pretrained=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()
        self.model = model
        self.feat_dim = feat_dim

        data = np.load(npz_path, allow_pickle=True)
        embs = data["embeddings"].astype(np.float32)
        labels = data["labels"].astype(np.int64)
        self._build_prototypes(embs, labels)

    def _build_prototypes(self, embs, labels):
        e = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        protos = []
        for i in range(len(self.class_names)):
            idx = labels == i
            m = e[idx].mean(axis=0) if idx.any() else np.zeros(e.shape[1], dtype=np.float32)
            protos.append(m / (np.linalg.norm(m) + 1e-8))
        self.prototypes = np.stack(protos)  # (C, 2048)

    @torch.no_grad()
    def encode(self, crop_rgb):
        """crop_rgb: (H,W,3) uint8 RGB → 2048 维 L2 归一化 embedding。"""
        if crop_rgb.shape[0] != IMG_SIZE or crop_rgb.shape[1] != IMG_SIZE:
            crop = cv2.resize(crop_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        else:
            crop = crop_rgb
        x = crop.astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(self.device)
        e = self.model(x).cpu().numpy()[0].astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-8)

    def classify_crop(self, crop_rgb, topk=3, temperature=0.1):
        """返回 {label, label_idx, sim, distance, confidence, topk:[...]}。"""
        emb = self.encode(crop_rgb)
        sims = self.prototypes @ emb  # cosine similarity to each class prototype
        order = np.argsort(-sims)
        top = int(order[0])
        exps = np.exp((sims - sims.max()) / temperature)
        conf = exps / exps.sum()
        return {
            "label": self.class_names[top],
            "label_idx": top,
            "sim": float(sims[top]),
            "distance": float(1.0 - sims[top]),
            "confidence": float(conf[top]),
            "topk": [
                {"label": self.class_names[i], "sim": float(sims[i]),
                 "distance": float(1.0 - sims[i])}
                for i in order[:topk]
            ],
        }
