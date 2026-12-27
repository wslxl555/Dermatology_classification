"""
学习 14 类原发/继发皮损形态的像素级特征表示（embedding）。【内存优化版】

从 labeled 的锚框内区域（病灶 crop）学习，训练 CNN 编码器把每个病灶映射到
特征空间，使 14 类皮损在特征空间中清晰可分（同类聚集、异类分开）。

14 类 = 原发 7（斑疹/斑片/丘疹/斑块/水疱/大疱/脓疱）+ 继发 7
（鳞屑/痂/糜烂/抓痕/瘢痕/苔藓化/皲裂）。复合标签按诊断优先级取单标签。

内存优化（应对低内存环境）：
  * crop 统一 resize 到 224 存成 uint8 .npy，训练用 np.load(mmap_mode='r')
    的 memmap，不在内存里常驻全部 crop。
  * 默认 --freeze 冻结 backbone（linear probe）：只训练 14 类线性头，避免
    存 backbone 梯度，内存 ~200MB；--no-freeze 才微调（需更多内存）。

用法:
    python -m derm1m_diagnosis.morphology_embedding --epochs 6 --batch_size 8 \
        --save-emb outputs/morph_embeddings.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_DET_DIR = _PROJECT_ROOT / "dermatology_detection"
if str(_DET_DIR) not in sys.path:
    sys.path.insert(0, str(_DET_DIR))
from data.label_mapping import parse_label, LESION_CLASSES  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
LESION_ZH = {
    "macule": "斑疹", "patch": "斑片", "papule": "丘疹", "plaque": "斑块",
    "vesicle": "水疱", "bulla": "大疱", "pustule": "脓疱",
    "scale": "鳞屑", "crust": "痂", "erosion": "糜烂", "excoriation": "抓痕",
    "scar": "瘢痕", "lichenification": "苔藓化", "fissure": "皲裂",
}
LESION_IDX = {c: i for i, c in enumerate(LESION_CLASSES)}
IMG_SIZE = 224

PRIORITY = ["bulla", "pustule", "vesicle", "lichenification", "scale", "erosion",
            "fissure", "excoriation", "crust", "papule", "plaque",
            "patch", "macule", "scar"]

# 框尺寸显式特征维度：log1p(w), log1p(h), w/img_w, h/img_h
SIZE_FEAT_DIM = 4


def box_size_features(boxes_xyxy, img_w, img_h):
    """框的显式尺寸特征 [N,4]：绝对宽高(log) + 占图比例。

    供分类器与 crop 的 pooling 向量拼接，显式编码「大小」这一形态线索
    （斑疹 vs 斑片、丘疹 vs 斑块等主要由大小区分）。
    """
    boxes = np.asarray(boxes_xyxy, dtype=np.float64)
    if boxes.size == 0:
        return np.zeros((0, SIZE_FEAT_DIM), dtype=np.float32)
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 1.0)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    return np.stack([
        np.log1p(w), np.log1p(h),
        w / max(img_w, 1.0), h / max(img_h, 1.0),
    ], axis=1).astype(np.float32)



def find_image_for_json(json_path: Path) -> Path | None:
    stem = json_path.stem
    for f in json_path.parent.iterdir():
        if f.is_file() and f.stem == stem and f.suffix.lower() in IMAGE_EXTS:
            return f
    return None


def extract_patient_id(filename: str) -> str:
    stem = Path(filename).stem
    digits = ""
    for ch in stem:
        if ch.isdigit():
            digits += ch
        elif digits and len(digits) >= 3:
            break
        else:
            digits = ""
    return digits if len(digits) >= 3 else stem


def _resize(crop):
    if crop.shape[0] == IMG_SIZE and crop.shape[1] == IMG_SIZE:
        return crop
    return cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def extract_crops_array(labeled_root, min_size=8):
    """提取病灶 crop（统一 resize 到 224），返回 (crops_arr[N,224,224,3]uint8,
    labels[N], patients[N], class_names[有样本类别])。"""
    labeled = Path(labeled_root)
    crops, labels, patients = [], [], []
    raw_idx = []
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
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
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
            crops.append(_resize(crop))
            raw_idx.append(LESION_IDX[lab])
            patients.append(pid)

    crops_arr = np.stack(crops).astype(np.uint8) if crops else np.zeros((0, IMG_SIZE, IMG_SIZE, 3), np.uint8)
    present = sorted(set(raw_idx))
    class_names = [LESION_CLASSES[i] for i in present]
    remap = {old: new for new, old in enumerate(present)}
    labels = np.array([remap[i] for i in raw_idx], dtype=np.int64)
    return crops_arr, labels, np.array(patients), class_names


def extract_crop_sizes(labeled_root, min_size=8):
    """按 extract_crops_array 的同一顺序，返回每个病灶框的显式尺寸特征 [N,4]。

    与 extract_crops_array 走完全相同的遍历/过滤逻辑（sorted rglob、decode、
    min_size、parse_label、PRIORITY），只是不裁剪 crop 而计算尺寸特征，
    因此行序严格对齐，供 lesion_classifier 直接与 crops 拼接使用。
    """
    labeled = Path(labeled_root)
    sizes = []
    for jp in sorted(labeled.rglob("*.json")):
        img_path = find_image_for_json(jp)
        if img_path is None:
            continue
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        data = json.loads(jp.read_text(encoding="utf-8"))
        for s in data.get("shapes", []):
            if s.get("shape_type", "rectangle") != "rectangle":
                continue
            pts = s.get("points") or []
            if len(pts) < 2:
                continue
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            if x2 - x1 < min_size or y2 - y1 < min_size:
                continue
            dets = parse_label(s.get("label", ""))
            if not dets:
                continue
            _lab = next((p for p in PRIORITY if p in dets), dets[0])
            sizes.append(box_size_features(
                np.array([[x1, y1, x2, y2]], dtype=np.float64), img_w, img_h)[0])
    return np.array(sizes, dtype=np.float32)



def load_or_extract(labeled_root, min_size, cache_dir):
    """带磁盘缓存的 crop 提取（crops.npy + labels.npy）。"""
    cache_dir = Path(cache_dir)
    crops_path = cache_dir / "crops_224.npy"
    labels_path = cache_dir / "crop_labels.npy"
    if crops_path.exists() and labels_path.exists():
        print(f"从缓存加载（memmap）: {crops_path}")
        # 加载为 memmap，不占内存；labels 很小直接读
        crops = np.load(crops_path, mmap_mode="r")
        labels = np.load(labels_path)
        meta = np.load(cache_dir / "crop_meta.npy", allow_pickle=True)
        class_names = list(meta.item()["class_names"])
        patients = meta.item()["patients"]
        return crops, labels, patients, class_names
    crops, labels, patients, class_names = extract_crops_array(labeled_root, min_size)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(crops_path, crops)
    np.save(labels_path, labels)
    np.save(cache_dir / "crop_meta.npy",
            np.array({"class_names": class_names, "patients": patients}, dtype=object))
    print(f"已缓存: {crops_path} ({crops.shape})")
    return crops, labels, patients, class_names


# =============================================================================
# 编码器 + 数据集
# =============================================================================
def build_encoder(backbone="resnet50", num_classes=14, pretrained=True):
    base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1
                           if pretrained else None)
    feat_dim = 2048
    base.fc = nn.Identity()

    class Encoder(nn.Module):
        def __init__(self, base, feat_dim, num_classes):
            super().__init__()
            self.backbone = base
            self.feat_dim = feat_dim
            self.head = nn.Linear(feat_dim, num_classes)

        def forward(self, x):
            return self.backbone(x)

        def classify(self, x):
            return self.head(self.forward(x))

    return Encoder(base, feat_dim, num_classes), feat_dim


class CropDataset(Dataset):
    """从 memmap 数组索引 crop，返回归一化张量。"""

    def __init__(self, crops, labels, indices=None, train=True):
        self.crops = crops
        self.labels = labels
        self.indices = indices
        self.train = train

    def __len__(self):
        return len(self.indices) if self.indices is not None else len(self.crops)

    def __getitem__(self, i):
        idx = self.indices[i] if self.indices is not None else i
        img = self.crops[idx]  # uint8 (224,224,3)
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        if self.train and np.random.rand() < 0.5:
            x = torch.flip(x, dims=[2])  # 水平翻转增强
        x = (x - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / \
            torch.tensor([0.228, 0.224, 0.225]).view(3, 1, 1)
        return x, self.labels[idx]


def _collate(batch):
    imgs = torch.stack([b[0] for b in batch])
    labs = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return imgs, labs


def train_encoder(crops, labels, num_classes, device, epochs=6, batch_size=8,
                  lr=1e-3, freeze=True, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    n = len(labels)
    idx = np.random.permutation(n)
    val_n = max(int(n * 0.15), 1)
    val_idx, tr_idx = idx[:val_n], idx[val_n:]

    tr_ds = CropDataset(crops, labels, tr_idx, train=True)
    va_ds = CropDataset(crops, labels, val_idx, train=False)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)

    model, feat_dim = build_encoder("resnet50", num_classes, pretrained=True)
    model.to(device)
    if freeze:
        for p in model.backbone.parameters():
            p.requires_grad = False
        params = model.head.parameters()
        print("linear probe：冻结 backbone，仅训练线性头")
    else:
        params = model.parameters()
        print("微调：训练全部参数（内存占用更高）")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    best = 0.0
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for x, y in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model.classify(x), y)
            loss.backward(); opt.step()
        sched.step()
        model.eval()
        corr = tot = 0
        with torch.no_grad():
            for x, y in va_dl:
                x, y = x.to(device), y.to(device)
                corr += (model.classify(x).argmax(1) == y).sum().item()
                tot += y.numel()
        acc = corr / tot
        if acc > best:
            best = acc
        print(f"Epoch {ep:2d} | Val Acc {acc:.4f} | {time.time()-t0:.0f}s", flush=True)
    print(f"最佳 val acc: {best:.4f}")
    return model, feat_dim


# =============================================================================
# 特征提取 + 特征空间分析
# =============================================================================
@torch.no_grad()
def extract_embeddings(model, crops, device, batch_size=32):
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.228, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    embs = []
    for i in range(0, len(crops), batch_size):
        batch = crops[i:i + batch_size]
        x = torch.from_numpy(np.asarray(batch).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
        x = (x - mean) / std
        embs.append(model(x).cpu().numpy().astype(np.float32))
    return np.vstack(embs)


def _l2(X):
    X = X.astype(np.float64)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def knn_accuracy(embeddings, labels, k=5):
    E = _l2(embeddings)
    sim = E @ E.T
    n = sim.shape[0]
    order = np.argsort(-sim, axis=1)[:, 1:k + 1]
    pred = np.array([Counter(labels[j] for j in order[i]).most_common(1)[0][0]
                     for i in range(n)])
    return float((pred == labels).mean())


def analyze_space(embeddings, labels, class_names, k=5):
    acc = knn_accuracy(embeddings, labels, k)
    E = _l2(embeddings)
    centers = {}
    for i, c in enumerate(class_names):
        idx = np.where(labels == i)[0]
        if len(idx):
            centers[c] = E[idx].mean(axis=0)
    intra = {}
    for i, c in enumerate(class_names):
        idx = np.where(labels == i)[0]
        if len(idx) > 1:
            intra[c] = float(1 - (E[idx] @ centers[c]).mean())
    names = list(centers.keys())
    inter = [float(1 - centers[names[a]] @ centers[names[b]])
             for a in range(len(names)) for b in range(a + 1, len(names))]
    return {"knn_acc": acc,
            "intra_mean": float(np.mean(list(intra.values()))) if intra else 0.0,
            "inter_mean": float(np.mean(inter)) if inter else 0.0,
            "intra": intra}


def main():
    ap = argparse.ArgumentParser(description="学习 14 类皮损形态 embedding（内存优化）")
    ap.add_argument("--labeled_root", type=str, default=str(_PROJECT_ROOT / "labeled"))
    ap.add_argument("--min_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--freeze", action="store_true", default=True,
                    help="冻结 backbone 做 linear probe（省内存，默认）")
    ap.add_argument("--no-freeze", dest="freeze", action="store_false")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--cache-dir", type=str,
                    default=str(_PROJECT_ROOT / "derm1m_diagnosis" / "cache"))
    ap.add_argument("--checkpoint", type=str,
                    default=str(_PROJECT_ROOT / "derm1m_diagnosis" / "outputs"
                                / "morph_embedder.pth"))
    ap.add_argument("--save-emb", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 64)
    print("学习 14 类皮损形态 embedding（内存优化版）")
    print("=" * 64)

    crops, labels, patients, class_names = load_or_extract(
        args.labeled_root, args.min_size, args.cache_dir)
    print(f"\ncrops {crops.shape}，有样本类别 {len(class_names)} 类")
    dist = Counter(class_names[l] for l in labels)
    for c, n in dist.most_common():
        print(f"  {LESION_ZH.get(c,c):6s}({c:16s}): {n}")
    zero = [c for c in LESION_CLASSES if c not in dist]
    if zero:
        print(f"  零样本类: {[LESION_ZH.get(c,c) for c in zero]}")

    print(f"\n训练（resnet50, {len(class_names)} 类, {args.epochs} epochs, "
          f"batch {args.batch_size}, freeze={args.freeze}）...")
    model, feat_dim = train_encoder(crops, labels, len(class_names), device,
                                    args.epochs, args.batch_size, args.lr,
                                    args.freeze)
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(),
                "class_names": class_names, "feat_dim": feat_dim}, args.checkpoint)
    print(f"编码器已保存: {args.checkpoint}")

    print("\n提取 embedding...")
    embs = extract_embeddings(model, crops, device)
    print(f"embedding: {embs.shape}")

    print("\n特征空间可分性:")
    res = analyze_space(embs, labels, class_names, args.k)
    print(f"  kNN 准确率（k={args.k}）: {res['knn_acc']:.4f}")
    print(f"  类内距离（小=紧）: {res['intra_mean']:.4f}")
    print(f"  类间距离（大=分）: {res['inter_mean']:.4f}")

    if args.save_emb:
        Path(args.save_emb).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_emb, embeddings=embs, labels=labels,
                 patients=patients, class_names=np.array(class_names))
        print(f"\nembedding 已保存: {args.save_emb}")


if __name__ == "__main__":
    main()
