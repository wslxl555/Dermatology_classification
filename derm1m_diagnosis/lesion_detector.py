"""
训练病灶定位检测头（二值检测：病灶 vs 背景）。

用 labeled 的 LabelMe 锚框标注训练一个 Faster R-CNN 检测器，只负责
「检测出图像中病灶所在区域并用锚框标记」，不判断皮损类别（类别由
形态 encoder 的 embedding 空间在后续步骤判断）。

与 dermatology_classifier/detector 的 10 类检测不同：这里 num_classes=2
（背景 + 病灶），所有病灶框统一标记为前景类 1。

用法（GPU 机器）:
    python derm1m_diagnosis/lesion_detector.py --epochs 20 --batch_size 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.ops import box_iou
from sklearn.model_selection import train_test_split

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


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


def scan_lesion_boxes(labeled_root):
    """扫描 labeled，返回 [(image_path, boxes[N,4], patient_id)]，忽略类别。"""
    samples = []
    for jp in sorted(Path(labeled_root).rglob("*.json")):
        img_path = find_image_for_json(jp)
        if img_path is None:
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        boxes = []
        for s in data.get("shapes", []):
            if s.get("shape_type", "rectangle") != "rectangle":
                continue
            pts = s.get("points") or []
            if len(pts) < 2:
                continue
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
        if boxes:
            samples.append((str(img_path), np.array(boxes, dtype=np.float32),
                            extract_patient_id(img_path.name)))
    return samples


class LesionBoxDataset(Dataset):
    """返回 (image_tensor, target{boxes, labels=1})，所有框都是病灶。"""

    def __init__(self, samples, target_size=(512, 512), flip=False):
        self.samples = samples
        self.target_size = target_size
        self.flip = flip

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, boxes, _pid = self.samples[idx]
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
                  "labels": torch.ones((len(boxes),), dtype=torch.int64)}
        return x, target


def collate_fn(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def build_detector(num_classes=2):
    return fasterrcnn_resnet50_fpn_v2(
        weights_backbone=torchvision_weights(), num_classes=num_classes)


def torchvision_weights():
    from torchvision.models import ResNet50_Weights
    return ResNet50_Weights.IMAGENET1K_V1


def patient_split(samples, val_size, seed):
    groups = defaultdict(list)
    for s in samples:
        groups[s[2]].append(s)
    pids = list(groups.keys())
    tr_pids, va_pids = train_test_split(pids, test_size=val_size, random_state=seed)
    va = set(va_pids)
    train = [s for s in samples if s[2] not in va]
    val = [s for s in samples if s[2] in va]
    return train, val


@torch.no_grad()
def eval_detection(model, loader, device, score_thresh=0.05, iou_thresh=0.5):
    model.eval()
    n_gt = n_pred = n_matched = 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        preds = model(images)
        for target, pred in zip(targets, preds):
            gt = target["boxes"].to(device)
            keep = pred["scores"] >= score_thresh
            p_boxes = pred["boxes"][keep]
            n_gt += len(gt); n_pred += len(p_boxes)
            if len(gt) == 0 or len(p_boxes) == 0:
                continue
            iou = box_iou(gt, p_boxes)
            matched = set()
            for gi in range(len(gt)):
                best_j, best_iou = -1, iou_thresh
                for pj in range(len(p_boxes)):
                    if pj in matched:
                        continue
                    if iou[gi, pj] > best_iou:
                        best_j, best_iou = pj, iou[gi, pj].item()
                if best_j >= 0:
                    matched.add(best_j); n_matched += 1
    recall = n_matched / max(n_gt, 1)
    precision = n_matched / max(n_pred, 1)
    return recall, precision


def train_detector(labeled_root, device, epochs=20, batch_size=4, image_size=512,
                   lr=1e-4, val_size=0.15, seed=42, ckpt_path=None):
    torch.manual_seed(seed)
    samples = scan_lesion_boxes(labeled_root)
    print(f"扫描 {len(samples)} 张带标注图片")
    train, val = patient_split(samples, val_size, seed)
    print(f"train={len(train)}, val={len(val)}")

    tr_ds = LesionBoxDataset(train, (image_size, image_size), flip=True)
    va_ds = LesionBoxDataset(val, (image_size, image_size), flip=False)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = build_detector(num_classes=2).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_recall = 0.0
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
        recall, precision = eval_detection(model, va_dl, device)
        print(f"Epoch {ep:2d} | {time.time()-t0:5.1f}s | loss {tot_loss/max(len(tr_dl),1):.4f} "
              f"| recall@{0.5}={recall:.4f} precision={precision:.4f}", flush=True)
        if recall > best_recall:
            best_recall = recall
            if ckpt_path:
                Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model_state_dict": model.state_dict(),
                            "image_size": image_size,
                            "num_classes": 2}, ckpt_path)
                print(f"  >> 已保存 (recall={recall:.4f})")
    if ckpt_path and not Path(ckpt_path).exists():
        torch.save({"model_state_dict": model.state_dict(),
                    "image_size": image_size, "num_classes": 2}, ckpt_path)
    print(f"最佳 val recall@0.5: {best_recall:.4f}")
    return model


class LesionDetector:
    """加载检测头，对图像输出病灶锚框。"""

    def __init__(self, checkpoint, device):
        self.device = device
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.image_size = ck.get("image_size", 512)
        self.model = build_detector(num_classes=2)
        self.model.load_state_dict(ck["model_state_dict"])
        self.model.to(device).eval()

    @torch.no_grad()
    def detect(self, img_rgb, score_thresh=0.3):
        """返回 (boxes[N,4] 原图坐标, scores[N])。"""
        h, w = img_rgb.shape[:2]
        s = self.image_size
        img = cv2.resize(img_rgb, (s, s))
        x = torch.from_numpy(img.transpose(2, 0, 1)).float().div(255.0).unsqueeze(0).to(self.device)
        pred = self.model(x)[0]
        keep = pred["scores"] >= score_thresh
        boxes = pred["boxes"][keep].cpu().numpy() * np.array([w / s, h / s, w / s, h / s])
        scores = pred["scores"][keep].cpu().numpy()
        return boxes, scores


def main():
    ap = argparse.ArgumentParser(description="训练病灶定位检测头")
    ap.add_argument("--labeled_root", type=str, default=str(_PROJECT_ROOT / "labeled"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ckpt", type=str,
                    default=str(_PROJECT_ROOT / "derm1m_diagnosis" / "outputs"
                                / "lesion_detector.pth"))
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"训练病灶定位检测头（设备 {device}）")
    train_detector(args.labeled_root, device, args.epochs, args.batch_size,
                   args.image_size, args.lr, ckpt_path=args.ckpt)
    print(f"\n检测头已保存: {args.ckpt}")


if __name__ == "__main__":
    main()
