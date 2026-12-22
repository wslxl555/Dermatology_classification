"""
训练 14 类病灶检测头 + 图级别「病灶名 + 病灶数量」评估（可选实验）。

与 lesion_detector.py（二值定位，供 pipeline 用）不同：这里检测头直接判断
病灶类别（14 类原发/继发皮损），并以「每张图的病灶名 + 病灶数量」为评估标准。

评估（图级别，非 mAP）：
  - 病灶名准确率：类别集合 F1（预测类别集合 vs GT 类别集合）
  - 病灶数量准确率：计数 MAE（每类预测计数 vs GT 计数的平均误差）
  - 完全匹配率：类别 + 数量完全一致的图比例

用途：作为「检测头直接判类」与「二值检测 + embedding 判类」两条路线的对比实验。

用法（GPU 机器）:
    python derm1m_diagnosis/lesion_detector_multiclass.py --epochs 20 --batch_size 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from sklearn.model_selection import train_test_split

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
    "vesicle": "水疱", "bulla": "大疱", "pustule": "脓疱", "scale": "鳞屑",
    "crust": "痂", "erosion": "糜烂", "excoriation": "抓痕", "scar": "瘢痕",
    "lichenification": "苔藓化", "fissure": "皲裂",
}
LESION_IDX = {c: i for i, c in enumerate(LESION_CLASSES)}

# 复合标签 → 单标签的诊断优先级
PRIORITY = ["bulla", "pustule", "vesicle", "lichenification", "scale", "erosion",
            "fissure", "excoriation", "crust", "papule", "plaque",
            "patch", "macule", "scar"]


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


def scan_lesion_samples(labeled_root):
    """扫描 labeled，返回 [(image_path, boxes[N,4], labels[N] 1..14, patient_id)]。"""
    samples = []
    for jp in sorted(Path(labeled_root).rglob("*.json")):
        img_path = find_image_for_json(jp)
        if img_path is None:
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        boxes, labels = [], []
        for s in data.get("shapes", []):
            if s.get("shape_type", "rectangle") != "rectangle":
                continue
            pts = s.get("points") or []
            if len(pts) < 2:
                continue
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            if x2 <= x1 or y2 <= y1:
                continue
            dets = parse_label(s.get("label", ""))
            if not dets:
                continue
            lab = next((p for p in PRIORITY if p in dets), dets[0])
            boxes.append([x1, y1, x2, y2])
            labels.append(LESION_IDX[lab] + 1)  # 1..14
        if boxes:
            samples.append((str(img_path), np.array(boxes, dtype=np.float32),
                            np.array(labels, dtype=np.int64),
                            extract_patient_id(img_path.name)))
    return samples


class LesionDetectionDataset(Dataset):
    def __init__(self, samples, target_size=(512, 512), flip=False):
        self.samples = samples
        self.target_size = target_size
        self.flip = flip

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, boxes, labels, _pid = self.samples[idx]
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        boxes = boxes.copy()
        h, w = img.shape[:2]
        th, tw = self.target_size
        img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA if th < h else cv2.INTER_LINEAR)
        sx, sy = tw / w, th / h
        boxes = boxes * np.array([sx, sy, sx, sy], dtype=np.float32)
        if self.flip and np.random.rand() < 0.5:
            img = img[:, ::-1].copy()
            x1 = boxes[:, 0].copy(); x2 = boxes[:, 2].copy()
            boxes[:, 0] = tw - x2; boxes[:, 2] = tw - x1
        x = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32),
                  "labels": torch.as_tensor(labels, dtype=torch.int64)}
        return x, target


def collate_fn(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def build_detector(num_classes=None):
    if num_classes is None:
        num_classes = len(LESION_CLASSES) + 1
    return fasterrcnn_resnet50_fpn_v2(
        weights_backbone=ResNet50_Weights.IMAGENET1K_V1, num_classes=num_classes)


def patient_split(samples, val_size, seed):
    groups = defaultdict(list)
    for s in samples:
        groups[s[3]].append(s)
    pids = list(groups.keys())
    tr_pids, va_pids = train_test_split(pids, test_size=val_size, random_state=seed)
    va = set(va_pids)
    train = [s for s in samples if s[3] not in va]
    val = [s for s in samples if s[3] in va]
    return train, val


@torch.no_grad()
def evaluate_name_count(model, loader, device, score_thresh=0.3):
    """图级别评估：病灶名 + 病灶数量的准确率。"""
    model.eval()
    class_f1s, count_maes = [], []
    exact = n = 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        preds = model(images)
        for target, pred in zip(targets, preds):
            gt_count = Counter(int(l) for l in target["labels"].cpu().numpy())
            keep = pred["scores"] >= score_thresh
            pred_count = Counter(int(l) for l in pred["labels"][keep].cpu().numpy())

            gt_set, pred_set = set(gt_count), set(pred_count)
            inter = gt_set & pred_set
            p = len(inter) / max(len(pred_set), 1)
            r = len(inter) / max(len(gt_set), 1)
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            class_f1s.append(f1)

            all_cls = gt_set | pred_set
            mae = sum(abs(pred_count.get(c, 0) - gt_count.get(c, 0)) for c in all_cls) \
                / max(len(all_cls), 1)
            count_maes.append(mae)
            if pred_count == gt_count:
                exact += 1
            n += 1

    return {
        "class_f1": float(np.mean(class_f1s)) if class_f1s else 0.0,
        "count_mae": float(np.mean(count_maes)) if count_maes else 0.0,
        "exact_match": float(exact / max(n, 1)),
    }


def train_detector(labeled_root, device, epochs=20, batch_size=4, image_size=512,
                   lr=1e-4, val_size=0.15, seed=42, score_thresh=0.3, ckpt_path=None):
    torch.manual_seed(seed)
    samples = scan_lesion_samples(labeled_root)
    print(f"扫描 {len(samples)} 张带标注图片，{len(LESION_CLASSES)} 类病灶")
    train, val = patient_split(samples, val_size, seed)
    print(f"train={len(train)}, val={len(val)}")

    tr_ds = LesionDetectionDataset(train, (image_size, image_size), flip=True)
    va_ds = LesionDetectionDataset(val, (image_size, image_size), flip=False)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = build_detector().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_f1 = 0.0
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        tot_loss = 0.0
        for images, targets in tr_dl:
            images = [i.to(device) for i in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            losses = sum(model(images, targets).values())
            opt.zero_grad(); losses.backward(); opt.step()
            tot_loss += losses.item()
        sched.step()
        m = evaluate_name_count(model, va_dl, device, score_thresh)
        print(f"Epoch {ep:2d} | {time.time()-t0:5.1f}s | loss {tot_loss/max(len(tr_dl),1):.4f} "
              f"| 病灶名F1 {m['class_f1']:.4f} | 数量MAE {m['count_mae']:.2f} "
              f"| 完全匹配 {m['exact_match']:.3f}", flush=True)
        if m["class_f1"] > best_f1:
            best_f1 = m["class_f1"]
            if ckpt_path:
                Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model_state_dict": model.state_dict(),
                            "image_size": image_size,
                            "num_classes": len(LESION_CLASSES) + 1,
                            "lesion_classes": LESION_CLASSES}, ckpt_path)

    if ckpt_path and not Path(ckpt_path).exists():
        torch.save({"model_state_dict": model.state_dict(),
                    "image_size": image_size,
                    "num_classes": len(LESION_CLASSES) + 1,
                    "lesion_classes": LESION_CLASSES}, ckpt_path)

    print("\n" + "=" * 60)
    print("最终图级别评估（病灶名 + 病灶数量）")
    print("=" * 60)
    final = evaluate_name_count(model, va_dl, device, score_thresh)
    print(f"  病灶名准确率（类别集合 F1）: {final['class_f1']:.4f}")
    print(f"  病灶数量误差（计数 MAE）   : {final['count_mae']:.2f}（越小越好）")
    print(f"  完全匹配率（类别+数量全对） : {final['exact_match']:.3f}")
    return model, final


def main():
    ap = argparse.ArgumentParser(description="训练 14 类病灶检测头（病灶名+数量评估）")
    ap.add_argument("--labeled_root", type=str, default=str(_PROJECT_ROOT / "labeled"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--score_thresh", type=float, default=0.3)
    ap.add_argument("--ckpt", type=str,
                    default=str(_PROJECT_ROOT / "derm1m_diagnosis" / "outputs"
                                / "lesion_detector_multiclass.pth"))
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"训练 14 类病灶检测头（设备 {device}，评估=病灶名+数量）")
    train_detector(args.labeled_root, device, args.epochs, args.batch_size,
                   args.image_size, args.lr, score_thresh=args.score_thresh,
                   ckpt_path=args.ckpt)
    print(f"\n检测头已保存: {args.ckpt}")


if __name__ == "__main__":
    main()
