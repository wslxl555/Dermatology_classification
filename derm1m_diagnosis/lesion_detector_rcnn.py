"""
COCO 预训练 Faster R-CNN 病灶定位检测头（二值）。

替代 FCOS 检测头的方案：直接用 torchvision 的 COCO 预训练 Faster R-CNN
（ResNet50 + FPN），只把最后的 box_predictor 换成二分类（背景 + 病灶）。
COCO 预训练带来了强 backbone + RPN + 框回归，298 张图这种小数据集上通常
远好于从零（或仅 backbone 预训练）训练的 FCOS。

与 lesion_detector.py 的接口一致：detect() 返回 (boxes, scores, count_reg)，
count_reg 恒为 None（RCNN 无计数回归头，数量用检出框数估计）。

用法：
    python derm1m_diagnosis/lesion_detector_rcnn.py --epochs 15 --batch_size 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# 复用 lesion_detector 里无状态的工具函数（扫描标注 / IoU 匹配）
from derm1m_diagnosis.lesion_detector import (           # noqa: E402
    _iou_matrix, _match_tp_fp, scan_lesion_boxes,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _resize_to_min_side(img, boxes, min_size, max_size):
    """缩放到短边=min_size、长边<=max_size（保持宽高比），同步缩放框。"""
    h, w = img.shape[:2]
    scale = min_size / min(h, w)
    if max(scale * h, scale * w) > max_size:
        scale = max_size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return img, boxes * scale


class LesionBoxDatasetRCNN(Dataset):
    """返回 (image[C,H,W] float[0,1], target{boxes, labels=1})。labels=1 为前景。"""

    def __init__(self, samples, min_size=800, max_size=1333, flip=False):
        self.samples = samples
        self.min_size = min_size
        self.max_size = max_size
        self.flip = flip

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, boxes, _ = self.samples[idx]
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img, boxes = _resize_to_min_side(img, boxes, self.min_size, self.max_size)
        if self.flip and np.random.rand() < 0.5:
            img = img[:, ::-1].copy()
            h, w = img.shape[:2]
            x1 = boxes[:, 0].copy(); x2 = boxes[:, 2].copy()
            boxes[:, 0] = w - x2; boxes[:, 2] = w - x1
        x = torch.from_numpy((img.astype(np.float32) / 255.0).transpose(2, 0, 1))
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32),
                  "labels": torch.ones((len(boxes),), dtype=torch.int64)}
        return x, target


def collate_rcnn(batch):
    return tuple(zip(*batch))  # (tuple of images, tuple of targets)


def build_rcnn(num_classes=2):
    """构建 COCO 预训练 Faster R-CNN（ResNet50+FPN），box_predictor 换成 num_classes。"""
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    try:
        model = fasterrcnn_resnet50_fpn(weights=weights)
    except TypeError:  # 旧版 torchvision（<0.13）
        model = fasterrcnn_resnet50_fpn(pretrained=True)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


@torch.no_grad()
def eval_rcnn(model, loader, device, iou_thresh=0.5, num_thresh=51):
    """val 上按分数阈值扫描，返回 rec/prec/F1 最优点 + 计数 MAE。"""
    model.eval()
    gts, pbs, pss = [], [], []
    for images, targets in loader:
        images = [im.to(device) for im in images]
        preds = model(images)
        for i, p in enumerate(preds):
            gts.append(targets[i]["boxes"].cpu().numpy())
            pbs.append(p["boxes"].cpu().numpy())
            pss.append(p["scores"].cpu().numpy())
    n_gt = sum(len(g) for g in gts)
    empty = {"recall": 0.0, "precision": 0.0, "f1": 0.0, "thr": 0.5,
             "count_mae": float("nan")}
    if n_gt == 0 or not any(len(s) for s in pss):
        return empty
    all_scores = np.concatenate([s for s in pss if len(s)])
    lo, hi = float(all_scores.min()), float(all_scores.max())
    threshs = np.unique(np.concatenate([np.linspace(lo, hi, num_thresh), [0.0, 1.0]]))
    best = dict(empty)
    for t in threshs:
        tp = fp = 0
        for gt, pb, ps in zip(gts, pbs, pss):
            keep = ps >= t
            tp_i, fp_i = _match_tp_fp(gt, pb[keep], iou_thresh)
            tp += tp_i; fp += fp_i
        rec = tp / n_gt
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = 2 * rec * prec / (rec + prec + 1e-8)
        if f1 > best["f1"]:
            best = {"f1": f1, "recall": rec, "precision": prec, "thr": float(t)}
    errs = [abs(len(gt) - int((ps >= best["thr"]).sum()))
            for gt, ps in zip(gts, pss)]
    best["count_mae"] = float(np.mean(errs))
    return best


def train_rcnn(labeled_root, device, epochs=15, batch_size=4, min_size=800,
               lr=1e-4, val_size=0.15, seed=42, ckpt_path=None):
    torch.manual_seed(seed)
    samples = scan_lesion_boxes(labeled_root)
    print(f"扫描 {len(samples)} 张带标注图片（二值定位，RCNN）")
    train, val = train_test_split(samples, test_size=val_size, random_state=seed)
    print(f"train={len(train)}, val={len(val)}（按图分组）")
    max_size = int(round(min_size * 1333 / 800))

    tr_ds = LesionBoxDatasetRCNN(train, min_size, max_size, flip=True)
    va_ds = LesionBoxDatasetRCNN(val, min_size, max_size, flip=False)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_rcnn)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_rcnn)

    model = build_rcnn().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_f1 = 0.0
    best_state = None
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        tot = 0.0
        for images, targets in tr_dl:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            opt.zero_grad(); losses.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += losses.item()
        sched.step()
        res = eval_rcnn(model, va_dl, device)
        print(f"Epoch {ep:2d} | {time.time()-t0:5.1f}s | loss {tot/max(len(tr_dl),1):.4f} "
              f"| rec@0.5={res['recall']:.4f} prec@0.5={res['precision']:.4f} "
              f"F1={res['f1']:.4f} thr={res['thr']:.3f} | countMAE={res['count_mae']:.2f}",
              flush=True)
        if res["f1"] > best_f1:
            best_f1 = res["f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    res = eval_rcnn(model, va_dl, device)
    payload = {"model_state_dict": best_state, "score_thresh": res["thr"],
               "min_size": min_size, "max_size": max_size, "num_classes": 2}
    if ckpt_path:
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, ckpt_path)
    print(f"\n最佳 val F1={res['f1']:.4f} @ score_thresh={res['thr']:.3f} "
          f"(recall@0.5={res['recall']:.4f}, precision@0.5={res['precision']:.4f}, "
          f"countMAE={res['count_mae']:.2f})")
    return model


class LesionDetectorRCNN:
    """加载 COCO 预训练 Faster R-CNN 二值检测头，输出病灶锚框（不判类）。"""

    def __init__(self, checkpoint, device):
        self.device = device
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.min_size = int(ck.get("min_size", 800))
        self.max_size = int(ck.get("max_size", 1333))
        self.score_thresh = float(ck.get("score_thresh", 0.5))
        self.model = build_rcnn(num_classes=int(ck.get("num_classes", 2)))
        self.model.load_state_dict(ck["model_state_dict"])
        self.model.to(device).eval()

    @torch.no_grad()
    def detect(self, img_rgb, score_thresh=None):
        """返回 (boxes[N,4] 原图坐标, scores[N], count_reg=None)。"""
        if score_thresh is None:
            score_thresh = self.score_thresh
        h, w = img_rgb.shape[:2]
        scale = self.min_size / min(h, w)
        if max(scale * h, scale * w) > self.max_size:
            scale = self.max_size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        img = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy((img.astype(np.float32) / 255.0).transpose(2, 0, 1)).to(self.device)
        pred = self.model([x])[0]
        boxes = pred["boxes"].cpu().numpy() / scale
        scores = pred["scores"].cpu().numpy()
        keep = scores >= score_thresh
        return boxes[keep], scores[keep], None


def main():
    ap = argparse.ArgumentParser(description="训练 COCO 预训练 Faster R-CNN 病灶定位检测头（二值）")
    ap.add_argument("--labeled_root", type=str, default=str(_PROJECT_ROOT / "labeled"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--min_size", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ckpt", type=str,
                    default=str(_PROJECT_ROOT / "derm1m_diagnosis" / "outputs"
                                / "lesion_detector_rcnn.pth"))
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"训练 COCO 预训练 Faster R-CNN 检测头（二值，设备 {device}）")
    train_rcnn(args.labeled_root, device, args.epochs, args.batch_size,
               args.min_size, args.lr, ckpt_path=args.ckpt)
    print(f"\n检测头已保存: {args.ckpt}")


if __name__ == "__main__":
    main()
