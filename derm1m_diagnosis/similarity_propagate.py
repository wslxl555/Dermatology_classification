"""
把 unlabeled 图片映射到 Derm1M ontology tree（半监督标签传播，特征空间距离法）。

labeled 图片已通过病灶标签映射到本体树（见 map_lesions.py）。本模块用图像特征
相似度，把本体树映射「传播」到 unlabeled 图片：

  ① labeled 图：病灶标签 → ontology 节点（map_lesions），并提取整图 CNN 特征
  ② unlabeled 图：提取同样的整图 CNN 特征
  ③ 余弦相似度最近邻：每张 unlabeled 图 → top-k 近邻 labeled 图 → 节点加权投票

特征用现有整图分类器 disease_cls_best.pth 的 ConvNeXt-tiny backbone（768 维）。
（方案 B：训练检测头出病灶标签再映射，因检测 checkpoint 类别数漂移需重训，暂缓。）

用法:
    python -m derm1m_diagnosis.similarity_propagate \
        --labeled labeled --unlabeled unlabeled \
        --checkpoint dermatology_detection/outputs/checkpoints/disease_cls_best.pth \
        --k 5 --color
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from derm1m_diagnosis.map_lesions import map_json_to_ontology  # noqa: E402
from derm1m_diagnosis.concept_ontology import (                # noqa: E402
    DERM1M_ONTOLOGY_TREE, iter_leaf_nodes,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# ConvNeXt-tiny 分类器的默认 checkpoint
DEFAULT_CHECKPOINT = (
    _PROJECT_ROOT / "dermatology_detection" / "outputs" / "checkpoints"
    / "disease_cls_best.pth"
)


def load_extractor(checkpoint, device):
    """加载整图分类器的 backbone 作为特征提取器。返回 (model, transform, feat_dim)。"""
    det_dir = _PROJECT_ROOT / "dermatology_detection"
    if str(det_dir) not in sys.path:
        sys.path.insert(0, str(det_dir))
    from models.classification_model import build_classification_model

    if not Path(checkpoint).exists():
        raise FileNotFoundError(f"分类器 checkpoint 不存在: {checkpoint}")

    model = build_classification_model(backbone_name="convnext_tiny", pretrained=False)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    print(f"加载特征提取器: {checkpoint}")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.228, 0.224, 0.225)),
    ])
    feat_dim = model.feat_dim
    return model, transform, feat_dim


def _load_image(path):
    import cv2
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


@torch.no_grad()
def extract_features(model, transform, image_paths, device, batch_size=32):
    """提取整图 CNN 特征（backbone 最深 stage 全局池化），返回 (features[N,D], valid_paths)。"""
    feats, valid = [], []
    for i in range(0, len(image_paths), batch_size):
        batch = []
        bp = []
        for p in image_paths[i:i + batch_size]:
            img = _load_image(p)
            if img is None:
                continue
            batch.append(transform(img))
            bp.append(str(p))
        if not batch:
            continue
        x = torch.stack(batch).to(device)
        features = model.backbone(x)
        stage_keys = sorted(features.keys())
        global_feat = features[stage_keys[-1]]
        pooled = F.adaptive_avg_pool2d(global_feat, (1, 1)).flatten(1)
        feats.append(pooled.cpu().numpy().astype(np.float32))
        valid.extend(bp)
    return np.vstack(feats), valid


def _l2_norm(X):
    X = X.astype(np.float64)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def propagate(feat_unlabeled, feat_labeled, labeled_nodes, k=5):
    """余弦相似度最近邻：每张 unlabeled → top-k labeled 节点加权投票。

    返回 list[dict]：{node, confidence, neighbors:[(node, sim), ...]}。
    """
    feat_labeled = _l2_norm(feat_labeled)
    feat_unlabeled = _l2_norm(feat_unlabeled)
    sim = feat_unlabeled @ feat_labeled.T          # (U, L) 余弦相似度
    results = []
    for i in range(sim.shape[0]):
        order = np.argsort(-sim[i])[:k]
        weighted = defaultdict(float)
        for j in order:
            weighted[labeled_nodes[j]] += sim[i, j]
        top_node = max(weighted, key=weighted.get)
        total = sum(weighted.values()) or 1.0
        results.append({
            "node": top_node,
            "confidence": float(weighted[top_node] / total),
            "neighbors": [(labeled_nodes[j], float(sim[i, j])) for j in order],
        })
    return results


def collect_labeled_ontology(labeled_root, use_color=False):
    """对 labeled 每张图，用病灶标签映射到 ontology 节点。返回 (paths, nodes, l1_list)。"""
    paths, nodes, l1_list = [], [], []
    for jp in sorted(Path(labeled_root).rglob("*.json")):
        img = _find_image(jp)
        if img is None:
            continue
        (res, _, _), _ = map_json_to_ontology(jp, use_color)
        node = res["top_name"] if res["top_name"] else "(证据不足)"
        l1 = res["top_path"][1].split(" ")[0] if res["top_path"] else "?"
        paths.append(str(img))
        nodes.append(node)
        l1_list.append(l1)
    return paths, nodes, l1_list


def _find_image(json_path):
    stem = json_path.stem
    for f in json_path.parent.iterdir():
        if f.is_file() and f.stem == stem and f.suffix.lower() in IMAGE_EXTS:
            return f
    return None


def collect_images(root):
    """收集目录下所有图片（含子目录），返回字符串路径列表。"""
    return sorted(str(p) for p in Path(root).rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def main():
    ap = argparse.ArgumentParser(description="unlabeled → ontology tree（特征距离传播）")
    ap.add_argument("--labeled", type=str, default=str(_PROJECT_ROOT / "labeled"))
    ap.add_argument("--unlabeled", type=str, default=str(_PROJECT_ROOT / "unlabeled"))
    ap.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    ap.add_argument("--k", type=int, default=5, help="最近邻数量")
    ap.add_argument("--color", action="store_true", help="labeled 映射时纳入颜色")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--save", type=str, default=None,
                    help="把每张 unlabeled → ontology 映射写为 CSV 路径")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 68)
    print("unlabeled → ontology tree（特征空间距离传播）")
    print("=" * 68)

    # ① labeled：病灶标签 → ontology 节点
    print("\n① 映射 labeled 图到本体树...")
    labeled_paths, labeled_nodes, _ = collect_labeled_ontology(args.labeled, args.color)
    print(f"  labeled {len(labeled_paths)} 张，节点分布: "
          f"{dict(Counter(labeled_nodes).most_common())}")

    # ② 提取特征（带缓存，避免重复计算）
    print("\n② 提取整图 CNN 特征...")
    model, transform, feat_dim = load_extractor(args.checkpoint, device)
    all_paths = labeled_paths + collect_images(args.unlabeled)
    cache_path = Path(__file__).resolve().parent / "cache" / "sim_features.npz"
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        valid = list(data["paths"])
        feats = data["features"].astype(np.float32)
        print(f"  从缓存读取 {len(valid)} 张特征（维度 {feats.shape[1]}）")
    else:
        feats, valid = extract_features(model, transform, all_paths, device, args.batch_size)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, features=feats, paths=np.array(valid))
        print(f"  提取 {len(valid)} 张特征（维度 {feat_dim}），已缓存")

    # 对齐：valid 顺序 = all_paths 顺序（跳过读失败的）
    # 用 dict 映射回 labeled/unlabeled
    n_labeled = len(labeled_paths)
    # valid 里前 n_labeled 个对应 labeled（跳过失败的会错位，需按路径对齐）
    feat_map = {p: feats[i] for i, p in enumerate(valid)}
    L_feat = [feat_map[p] for p in labeled_paths if p in feat_map]
    L_paths = [p for p in labeled_paths if p in feat_map]
    L_nodes = [labeled_nodes[i] for i, p in enumerate(labeled_paths) if p in feat_map]
    unlabeled_imgs = collect_images(args.unlabeled)
    U_paths = [p for p in unlabeled_imgs if p in feat_map]
    U_feat = np.vstack([feat_map[p] for p in U_paths]) if U_paths else np.zeros((0, feats.shape[1]))

    # ③ 传播
    print(f"\n③ 余弦相似度最近邻（k={args.k}）传播...")
    results = propagate(np.vstack(U_feat) if U_paths else np.zeros((0, feats.shape[1])),
                        np.vstack(L_feat), L_nodes, k=args.k)

    # 汇总
    dist = Counter(r["node"] for r in results)
    print(f"\nunlabeled {len(results)} 张 → ontology 节点分布:")
    for node, c in dist.most_common():
        print(f"  {node:32s} {c}")

    # 按 unlabeled 目录名（粗参考，非分类依据）看传播一致性
    print("\n按 unlabeled 目录（粗参考）的传播去向:")
    dir2nodes = defaultdict(Counter)
    for p, r in zip(U_paths, results):
        d = p.split("\\")[-2] if "\\" in str(p) else Path(p).parent.name
        dir2nodes[d][r["node"]] += 1
    for d, c in dir2nodes.items():
        print(f"  {d:10s} -> {dict(c.most_common(3))}")

    # 写 CSV：每张 unlabeled → ontology 节点
    if args.save:
        name_to_path = {node["name"]: path for path, node in iter_leaf_nodes()}
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "ontology_node", "level1", "path", "confidence"])
            for p, r in zip(U_paths, results):
                path = name_to_path.get(r["node"], [r["node"]])
                level1 = path[1] if len(path) > 1 else ""
                full = " → ".join(path[1:]) if len(path) > 1 else r["node"]
                w.writerow([p, r["node"], level1, full, f"{r['confidence']:.4f}"])
        print(f"\n已写入 CSV: {args.save}（{len(results)} 行）")


if __name__ == "__main__":
    main()
