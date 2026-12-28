"""
训练病灶定位检测头（二值检测：病灶 vs 背景）。

只负责「检测出图像中病灶所在区域并用锚框标记」，**不判断皮损类别**。
皮损类别由形态 encoder 的 embedding 空间在后续步骤判断（见 predict_lesions.py）。

与 14 类检测头（lesion_detector_multiclass.py，评估病灶名+数量）不同：
这里 num_classes=1（单前景类「病灶」，FCOS sigmoid 无显式背景类），训练更快、
召回更稳，把「检测」与「分类」彻底解耦。

初始化：用「皮肤病相关预训练检测器」dermatology_detection/outputs/checkpoints/best.pth
（convnext_tiny + FCOS，在皮肤病灶数据上预训练）做起始权重，替代 ImageNet 的
Faster R-CNN。加载时复用 backbone / FPN / 共享卷积 / 回归 / centerness，仅把
cls_logits 换成二值（1 通道）并随机初始化。

用法（GPU 机器）:
    python derm1m_diagnosis/lesion_detector.py --epochs 20 --batch_size 4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import nms
from sklearn.model_selection import train_test_split

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_DET_DIR = _PROJECT_ROOT / "dermatology_detection"
if str(_DET_DIR) not in sys.path:
    sys.path.insert(0, str(_DET_DIR))

from models.multi_task_model import build_model  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_PRETRAINED = _DET_DIR / "outputs" / "checkpoints" / "best.pth"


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
    """返回 (image_tensor[C,H,W] 归一化, target{boxes, labels=0})，所有框都是病灶前景。"""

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
        # 归一化到 ImageNet 分布（convnext_tiny 期望输入）
        x = img.astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(x.transpose(2, 0, 1)).float()
        # FCOS 二值定位：单前景类，标签统一为 0（无显式背景类）
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32),
                  "labels": torch.zeros((len(boxes),), dtype=torch.int64)}
        return x, target


def collate_fn(batch):
    images = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    return images, targets


def build_detector(num_classes=1, detection_head="fcos"):
    """构建皮肤病多任务检测模型（convnext_tiny + FCOS），二值定位 num_classes=1，含计数回归头。"""
    return build_model(
        backbone_name="convnext_tiny",
        pretrained=False,
        detection_enabled=True,
        detection_head=detection_head,
        num_disease_classes=3,
        num_lesion_classes=num_classes,
        use_count_head=True,
    )


def load_pretrained_detector(model, ckpt_path):
    """加载皮肤病预训练检测器权重：除分类头(cls_logits)外全部复用。

    预训练检测头是 9 类（旧标签集），二值定位只有 1 个前景类，cls_logits 通道数
    不匹配，故跳过并随机初始化该层；backbone / FPN / 共享卷积 / 回归 / centerness
    全部复用。
    """
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = {k: v for k, v in ck["model_state_dict"].items() if "cls_logits" not in k}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"加载皮肤病预训练检测器: {ckpt_path}")
    print(f"  复用 {len(state)} 层；新初始化 {len(missing)} 层（cls_logits 二值 + count_head）")
    if unexpected:
        print(f"  [warn] 未匹配的层: {unexpected}")
    return model


def image_split(samples, val_size, seed):
    """按图分组划分：每张图是独立样本，直接随机划分 train/val（不做患者级分组）。"""
    train, val = train_test_split(samples, test_size=val_size, random_state=seed)
    return train, val


def _iou_matrix(a, b):
    """a:(M,4) b:(N,4) xyxy -> (M,N) IoU。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum(ax2[:, None], bx2[None, :])
    iy2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    bb = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = aa[:, None] + bb[None, :] - inter
    return inter / (union + 1e-8)


def _match_tp_fp(gt, pred_boxes, iou_thresh):
    """pred_boxes 已按分数降序，贪心匹配，返回 (tp, fp)。"""
    if len(pred_boxes) == 0:
        return 0, 0
    if len(gt) == 0:
        return 0, len(pred_boxes)
    iou = _iou_matrix(pred_boxes, gt)
    matched = set()
    tp = 0
    for i in range(len(pred_boxes)):
        best_j, best_iou = -1, iou_thresh
        for j in range(len(gt)):
            if j in matched:
                continue
            if iou[i, j] > best_iou:
                best_j, best_iou = j, float(iou[i, j])
        if best_j >= 0:
            matched.add(best_j)
            tp += 1
    return tp, len(pred_boxes) - tp


@torch.no_grad()
def collect_val_predictions(model, loader, device):
    """收集 val 每张图的 GT 框与全部预测框（含分数），供阈值扫描。"""
    model.eval()
    gts, pbs, pss = [], [], []
    for images, targets in loader:
        images = images.to(device)
        out = model(images)
        det = out["detection"]
        boxes_list = det["boxes"]
        scores_list = det["scores"]
        for i, target in enumerate(targets):
            gts.append(target["boxes"].cpu().numpy().astype(np.float64))
            pbs.append(boxes_list[i].cpu().numpy().astype(np.float64))
            pss.append(scores_list[i].cpu().numpy().astype(np.float64))
    return gts, pbs, pss


@torch.no_grad()
def eval_detection_pr(model, loader, device, iou_thresh=0.5, num_thresh=51):
    """val 上按分数阈值扫描：返回 PR 曲线数据 + PR-AUC + F1 最优点阈值。"""
    gts, pbs, pss = collect_val_predictions(model, loader, device)
    n_gt = sum(len(g) for g in gts)
    if n_gt == 0:
        print("[warn] eval_detection_pr 返回 None：val 上 GT 框总数为 0（检查标注或 train/val 划分）",
              flush=True)
        return None
    all_scores = np.concatenate(pss) if pss else np.array([])
    if len(all_scores) == 0:
        print("[warn] eval_detection_pr 返回 None：模型在 val 上 0 个预测框"
              "（score>=0.05 全空，检查权重是否 NaN / 分数是否过低）", flush=True)
        return None
    lo, hi = float(all_scores.min()), float(all_scores.max())
    threshs = np.unique(np.concatenate([
        np.linspace(lo, hi, num_thresh), [0.0, 1.0]])).astype(np.float64)
    precs, recs = [], []
    for t in threshs:
        tp = fp = 0
        for gt, pb, ps in zip(gts, pbs, pss):
            keep = ps >= t
            tp_i, fp_i = _match_tp_fp(gt, pb[keep], iou_thresh)
            tp += tp_i
            fp += fp_i
        recs.append(tp / n_gt)
        precs.append(tp / (tp + fp) if (tp + fp) else 0.0)
    precs = np.array(precs)
    recs = np.array(recs)
    f1 = 2 * precs * recs / (precs + recs + 1e-8)
    # PR-AUC（AP）：按 recall 升序 + 精度右侧包络后梯形积分
    order = np.argsort(recs)
    r = recs[order]
    p = precs[order].copy()
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    pr_auc = float(np.trapz(p, r))
    best = int(np.argmax(f1))
    return {
        "thresholds": threshs,
        "precisions": precs,
        "recalls": recs,
        "f1": f1,
        "pr_auc": pr_auc,
        "best_thresh": float(threshs[best]),
        "best_precision": float(precs[best]),
        "best_recall": float(recs[best]),
        "best_f1": float(f1[best]),
        "n_gt": n_gt,
        "iou_thresh": iou_thresh,
    }


@torch.no_grad()
def eval_count(model, loader, device):
    """val 上评估计数回归头：返回 (count_mae, count_corr, preds, gts)。

    同时对比「回归计数」与「检测计数」调和后的最终计数。
    """
    model.eval()
    reg_preds, det_counts, gts = [], [], []
    for images, targets in loader:
        images = images.to(device)
        out = model(images)
        count_pred = out.get("count_pred")
        det = out["detection"]
        for i, t in enumerate(targets):
            gts.append(len(t["boxes"]))
            if count_pred is not None:
                reg_preds.append(float(count_pred[i].cpu().numpy()))
            # 检测计数：阈值 0.05（检测头内部过滤）后保留的框数
            det_counts.append(int(det["scores"][i].numel()))
    gts = np.array(gts, dtype=np.float64)
    result = {"n_images": len(gts), "gt_total": float(gts.sum())}
    if reg_preds:
        reg_preds = np.array(reg_preds)
        result["count_reg_mae"] = float(np.mean(np.abs(reg_preds - gts)))
    det_counts = np.array(det_counts, dtype=np.float64)
    result["count_det_mae"] = float(np.mean(np.abs(det_counts - gts)))
    return result


def draw_pr_curve(res, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 尽量用中文字体渲染标题，避免方块
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    precs, recs = res["precisions"], res["recalls"]
    order = np.argsort(recs)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(recs[order], precs[order], marker=".", markersize=4,
            label=f"PR curve (PR-AUC={res['pr_auc']:.4f})")
    ax.scatter([res["best_recall"]], [res["best_precision"]], color="red", zorder=5,
               label=f"F1-optimal thr={res['best_thresh']:.3f} "
                     f"(F1={res['best_f1']:.4f})")
    ax.set_xlabel("Recall@0.5")
    ax.set_ylabel("Precision@0.5")
    ax.set_title("病灶定位检测头 PR 曲线（val）")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"PR 曲线已保存: {out_png}")


def train_detector(labeled_root, device, epochs=20, batch_size=4, image_size=512,
                   lr=1e-4, val_size=0.15, seed=42, ckpt_path=None,
                   pretrained=DEFAULT_PRETRAINED, warmup_epochs=3, min_lr=1e-6):
    torch.manual_seed(seed)
    samples = scan_lesion_boxes(labeled_root)
    print(f"扫描 {len(samples)} 张带标注图片（二值定位）")
    train, val = image_split(samples, val_size, seed)
    print(f"train={len(train)}, val={len(val)}（按图分组）")

    tr_ds = LesionBoxDataset(train, (image_size, image_size), flip=True)
    va_ds = LesionBoxDataset(val, (image_size, image_size), flip=False)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = build_detector(num_classes=1).to(device)
    if pretrained and Path(pretrained).exists():
        load_pretrained_detector(model, pretrained)
    else:
        print(f"[warn] 未找到预训练检测器 {pretrained}，backbone 将随机初始化")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    # 学习率调度：线性 warmup + 余弦衰减到 min_lr（对齐预训练配方 TRAINING_CONFIG）
    min_lr_factor = min_lr / lr

    def lr_lambda(ep):
        if ep < warmup_epochs:
            return (ep + 1) / max(warmup_epochs, 1)
        progress = (ep - warmup_epochs) / max(epochs - warmup_epochs, 1)
        return min_lr_factor + (1.0 - min_lr_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_f1 = 0.0
    best_state = None
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        tot_loss = 0.0
        term_sums = {}
        for images, targets in tr_dl:
            images = images.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            opt.zero_grad()
            out = model(images, targets)
            losses = sum(out["losses"].values())
            if not torch.isfinite(losses):
                print(f"[NaN/Inf] epoch {ep} loss 非有限 ({losses.item():.4f})，跳过本次更新",
                      flush=True)
                continue
            losses.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot_loss += losses.item()
            for k, v in out["losses"].items():
                term_sums[k] = term_sums.get(k, 0.0) + float(v.item())
        sched.step()

        avg_loss = tot_loss / max(len(tr_dl), 1)
        term_str = " ".join(f"{k}={term_sums[k] / max(len(tr_dl), 1):.3f}"
                            for k in sorted(term_sums))
        res = eval_detection_pr(model, va_dl, device)
        if res is not None:
            cnt = eval_count(model, va_dl, device)
            print(f"Epoch {ep:2d} | {time.time()-t0:5.1f}s | loss {avg_loss:.4f} [{term_str}] "
                  f"| rec@0.5={res['best_recall']:.4f} prec@0.5={res['best_precision']:.4f} "
                  f"F1={res['best_f1']:.4f} thr={res['best_thresh']:.3f} "
                  f"PR-AUC={res['pr_auc']:.4f} "
                  f"cntReg={cnt.get('count_reg_mae', float('nan')):.2f} "
                  f"cntDet={cnt.get('count_det_mae', float('nan')):.2f}", flush=True)
            if res["best_f1"] > best_f1:
                best_f1 = res["best_f1"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"Epoch {ep:2d} | {time.time()-t0:5.1f}s | loss {avg_loss:.4f} [{term_str}] "
                  f"| [warn] 检测评估返回 None（详见 eval_detection_pr 告警）", flush=True)

    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    res = eval_detection_pr(model, va_dl, device)
    cnt = eval_count(model, va_dl, device)

    payload = {"model_state_dict": best_state, "image_size": image_size, "num_classes": 1}
    if ckpt_path:
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        if res is not None:
            pr_png = Path(ckpt_path).with_suffix(".pr.png")
            draw_pr_curve(res, str(pr_png))
            payload.update({"score_thresh": res["best_thresh"], "iou_thresh": res["iou_thresh"],
                            "pr_auc": res["pr_auc"], "best_f1": res["best_f1"],
                            "best_recall": res["best_recall"],
                            "best_precision": res["best_precision"]})
        payload.update({"count_reg_mae": cnt.get("count_reg_mae"),
                        "count_det_mae": cnt.get("count_det_mae")})
        torch.save(payload, ckpt_path)

    if res is not None:
        print(f"\n最佳 val F1={res['best_f1']:.4f} @ score_thresh={res['best_thresh']:.4f} "
              f"(recall@0.5={res['best_recall']:.4f}, precision@0.5={res['best_precision']:.4f}, "
              f"PR-AUC={res['pr_auc']:.4f})")
        print(f"计数 MAE: 回归={cnt.get('count_reg_mae', float('nan')):.3f} "
              f"检测={cnt.get('count_det_mae', float('nan')):.3f}（GT 总数 {cnt.get('gt_total')}）")
        print(f"已把 F1 最优点阈值写入 checkpoint: score_thresh={res['best_thresh']:.4f}")
    return model


class LesionDetector:
    """加载二值定位检测头（convnext_tiny + FCOS），对图像输出病灶锚框（不判类）。"""

    def __init__(self, checkpoint, device):
        self.device = device
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.image_size = ck.get("image_size", 512)
        self.score_thresh = float(ck.get("score_thresh", 0.3))
        self.model = build_detector(num_classes=1)
        self.model.load_state_dict(ck["model_state_dict"], strict=False)
        self.model.to(device).eval()

    @torch.no_grad()
    def detect(self, img_rgb, score_thresh=None):
        """返回 (boxes[N,4] 原图坐标, scores[N], count_reg[float|None])。

        score_thresh 为 None 时用检测头保存的 F1 最优点阈值。count_reg 为计数
        回归头预测的整图病灶总数（模型无计数头时为 None）。
        """
        if score_thresh is None:
            score_thresh = self.score_thresh
        h, w = img_rgb.shape[:2]
        s = self.image_size
        img = cv2.resize(img_rgb, (s, s), interpolation=cv2.INTER_AREA if s < h else cv2.INTER_LINEAR)
        x = img.astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(x.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device)
        out = self.model(x)
        det = out["detection"]
        boxes = det["boxes"][0]
        scores = det["scores"][0]
        keep = scores >= score_thresh
        boxes = boxes[keep]
        scores = scores[keep]
        # 不再用计数回归头硬截断到 round(count_pred) 个框：count_pred 常偏向
        # 数据集均值（~14），会裁掉密集图里真正检出的病灶。这里只做 NMS 去重
        # （阈值较严，抑制同病灶在不同 FPN 层级产生的多尺度嵌套框）。
        if boxes.shape[0] > 0:
            keep_idx = nms(boxes, scores, iou_threshold=0.4)
            boxes = boxes[keep_idx]
            scores = scores[keep_idx]
        count_pred = out.get("count_pred")
        count_reg = float(count_pred[0].cpu().numpy()) if count_pred is not None else None
        boxes = boxes.cpu().numpy() * np.array([w / s, h / s, w / s, h / s])
        scores = scores.cpu().numpy()
        return boxes, scores, count_reg


def main():
    ap = argparse.ArgumentParser(description="训练病灶定位检测头（二值，皮肤病预训练）")
    ap.add_argument("--labeled_root", type=str, default=str(_PROJECT_ROOT / "labeled"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--pretrained", type=str, default=str(DEFAULT_PRETRAINED),
                    help="皮肤病预训练检测器 checkpoint（convnext_tiny + FCOS）")
    ap.add_argument("--ckpt", type=str,
                    default=str(_PROJECT_ROOT / "derm1m_diagnosis" / "outputs"
                                / "lesion_detector.pth"))
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"训练病灶定位检测头（二值，皮肤病预训练，设备 {device}）")
    train_detector(args.labeled_root, device, args.epochs, args.batch_size,
                   args.image_size, args.lr, ckpt_path=args.ckpt,
                   pretrained=args.pretrained)
    print(f"\n检测头已保存: {args.ckpt}")


if __name__ == "__main__":
    main()
