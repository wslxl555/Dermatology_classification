"""
深度病灶分类器 + 分频率类「病灶名 F1」评估。

在病灶 crop 上端到端训练一个更深度的分类器（ResNet50 + 多层 MLP 头），
作为病灶分类的依据（替代简单 kNN / 线性头）。用 class-balanced loss 处理
长尾，并按频率分组评估病灶名 F1，看清「整体能力」与「长尾瓶颈」。

相比 morphology_embedding（线性头 + kNN）的升级：
  * 分类头从单层线性 → 多层 MLP（2048→1024→512→14）
  * 损失从普通 CE → class-balanced CE（反频率加权，缓解长尾）
  * 患者级划分（同一患者的病灶不跨 train/val）
  * 分频率类评估：高频(≥200) / 中频(20-200) / 低频(<20) 各组病灶名 F1

用法（GPU 机器）:
    python derm1m_diagnosis/lesion_classifier.py --epochs 20 --batch_size 64
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from derm1m_diagnosis.morphology_embedding import (            # noqa: E402
    load_or_extract, CropDataset, _collate, LESION_ZH,
    extract_crop_sizes, SIZE_FEAT_DIM,
)

IMG_SIZE = 224
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.228, 0.224, 0.225])


def freq_group(n: int) -> str:
    if n >= 200:
        return "高频(≥200)"
    if n >= 20:
        return "中频(20-200)"
    return "低频(<20)"


class DeepHead(nn.Module):
    """多层 MLP 分类头：feat_dim → hidden → ... → num_classes。"""

    def __init__(self, feat_dim, num_classes, hidden_dims=(1024, 512), dropout=0.3):
        super().__init__()
        layers = []
        prev = feat_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        return self.head(x)


class LesionClassifierModel(nn.Module):
    def __init__(self, num_classes, size_dim=SIZE_FEAT_DIM, hidden_dims=(1024, 512), dropout=0.3):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.feat_dim = 2048
        self.size_dim = size_dim
        self.backbone.fc = nn.Identity()
        # 框尺寸显式特征（log1p 宽高 + 占图比例）拼到 pooling 向量后
        self.head = DeepHead(self.feat_dim + size_dim, num_classes, hidden_dims, dropout)

    def forward(self, x):
        return self.backbone(x)

    def classify(self, x, size_feats=None):
        f = self.forward(x)  # [B, 2048]
        if size_feats is None:
            size_feats = torch.zeros(x.shape[0], self.size_dim, device=x.device, dtype=x.dtype)
        return self.head(torch.cat([f, size_feats], dim=1))


class CropSizeDataset(Dataset):
    """在 CropDataset 基础上，额外返回每个 crop 的框尺寸特征。"""

    def __init__(self, crops, sizes, labels, indices=None, train=True):
        self.crops = crops
        self.sizes = sizes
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
            x = torch.flip(x, dims=[2])
        x = (x - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / \
            torch.tensor([0.228, 0.224, 0.225]).view(3, 1, 1)
        size = torch.from_numpy(self.sizes[idx].astype(np.float32))
        return x, size, self.labels[idx]


def _collate_size(batch):
    imgs = torch.stack([b[0] for b in batch])
    sizes = torch.stack([b[1] for b in batch])
    labs = torch.tensor([b[2] for b in batch], dtype=torch.long)
    return imgs, sizes, labs


def patient_indices_split(patients, labels, val_size, seed):
    """患者级 split，返回 (train_idx, val_idx)。"""
    groups = defaultdict(list)
    for i, p in enumerate(patients):
        groups[p].append(i)
    pids = list(groups.keys())
    tr_pids, va_pids = train_test_split(pids, test_size=val_size, random_state=seed)
    va = set(va_pids)
    tr_idx = [i for p in tr_pids for i in groups[p]]
    va_idx = [i for p in va_pids for i in groups[p]]
    return tr_idx, va_idx


def train(crops, labels, patients, class_names, sizes, device, epochs=20, batch_size=64,
          lr_head=1e-3, lr_backbone=1e-4, val_size=0.15, seed=42, ckpt_path=None):
    torch.manual_seed(seed); np.random.seed(seed)
    num_classes = len(class_names)
    tr_idx, va_idx = patient_indices_split(patients, labels, val_size, seed)
    print(f"train {len(tr_idx)} crop / val {len(va_idx)} crop（患者级划分）")

    tr_ds = CropSizeDataset(crops, sizes, labels, tr_idx, train=True)
    va_ds = CropSizeDataset(crops, sizes, labels, va_idx, train=False)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate_size)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_size)

    model = LesionClassifierModel(num_classes).to(device)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": lr_backbone},
        {"params": model.head.parameters(), "lr": lr_head},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # class-balanced loss（反频率加权）
    cnt = Counter(int(labels[i]) for i in tr_idx)
    w = torch.tensor([1.0 / max(cnt.get(i, 1), 1) for i in range(num_classes)],
                     dtype=torch.float32)
    w = w / w.sum() * num_classes
    crit = nn.CrossEntropyLoss(weight=w.to(device))

    best = 0.0
    for ep in range(epochs):
        model.train()
        for x, sz, y in tr_dl:
            x, y, sz = x.to(device), y.to(device), sz.to(device)
            opt.zero_grad()
            loss = crit(model.classify(x, sz), y)
            loss.backward(); opt.step()
        sched.step()
        model.eval()
        corr = tot = 0
        with torch.no_grad():
            for x, sz, y in va_dl:
                x, y, sz = x.to(device), y.to(device), sz.to(device)
                corr += (model.classify(x, sz).argmax(1) == y).sum().item()
                tot += y.numel()
        acc = corr / tot
        if acc > best:
            best = acc
            if ckpt_path:
                Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model_state_dict": model.state_dict(),
                            "class_names": class_names, "feat_dim": model.feat_dim,
                            "size_dim": model.size_dim}, ckpt_path)
        print(f"Epoch {ep:2d} | Val Acc {acc:.4f}", flush=True)

    if ckpt_path and not Path(ckpt_path).exists():
        torch.save({"model_state_dict": model.state_dict(),
                    "class_names": class_names, "feat_dim": model.feat_dim,
                    "size_dim": model.size_dim}, ckpt_path)
    return model, va_idx


@torch.no_grad()
def predict(model, crops, sizes, idx_list, device, batch_size=128):
    model.eval()
    preds = []
    ds = CropSizeDataset(crops, sizes, np.zeros(len(crops), np.int64), idx_list, train=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_size)
    for x, sz, _ in dl:
        preds.append(model.classify(x.to(device), sz.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def evaluate_by_freq(model, crops, labels, patients, class_names, sizes, va_idx, device):
    """分频率类病灶名 F1 评估。"""
    preds = predict(model, crops, sizes, va_idx, device)
    y_true = np.array([int(labels[i]) for i in va_idx])

    # 每类 F1
    per_class = precision_recall_fscore_support(y_true, preds, labels=range(len(class_names)),
                                                zero_division=0)[2]  # f1

    # 频率分组
    full_cnt = Counter(int(l) for l in labels)
    group_f1 = defaultdict(list)
    for c, name in enumerate(class_names):
        group_f1[freq_group(full_cnt[c])].append((name, full_cnt[c], per_class[c]))

    print("\n" + "=" * 64)
    print("分频率类病灶名 F1 评估（患者级 val）")
    print("=" * 64)
    overall = []
    for g in ["高频(≥200)", "中频(20-200)", "低频(<20)"]:
        items = group_f1.get(g, [])
        if not items:
            continue
        f1s = [f for _, _, f in items]
        g_mean = float(np.mean(f1s))
        overall.extend(f1s)
        print(f"\n【{g}】平均病灶名 F1 = {g_mean:.4f}（{len(items)} 类）")
        for name, cnt, f1 in items:
            print(f"    {LESION_ZH.get(name, name):8s}({name:16s}) n={cnt:4d}  F1={f1:.4f}")

    macro = float(np.mean(overall))
    print(f"\n整体 macro 病灶名 F1 = {macro:.4f}")
    return macro, {g: float(np.mean([f for _, _, f in items]))
                   for g, items in group_f1.items()}


def main():
    ap = argparse.ArgumentParser(description="深度病灶分类器 + 分频率类病灶名 F1")
    ap.add_argument("--labeled_root", type=str, default=str(_PROJECT_ROOT / "labeled"))
    ap.add_argument("--min_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--cache-dir", type=str,
                    default=str(_PROJECT_ROOT / "derm1m_diagnosis" / "cache"))
    ap.add_argument("--ckpt", type=str,
                    default=str(_PROJECT_ROOT / "derm1m_diagnosis" / "outputs"
                                / "lesion_classifier.pth"))
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"深度病灶分类器（设备 {device}）")

    crops, labels, patients, class_names = load_or_extract(
        args.labeled_root, args.min_size, args.cache_dir)
    sizes = extract_crop_sizes(args.labeled_root, args.min_size)
    assert len(sizes) == len(crops), (len(sizes), len(crops))
    print(f"crops {crops.shape}，框尺寸特征 {sizes.shape}，{len(class_names)} 类，{len(set(patients))} 患者")

    model, va_idx = train(crops, labels, patients, class_names, sizes, device,
                          args.epochs, args.batch_size, ckpt_path=args.ckpt)
    evaluate_by_freq(model, crops, labels, patients, class_names, sizes, va_idx, device)
    print(f"\n分类器已保存: {args.ckpt}")


if __name__ == "__main__":
    main()
