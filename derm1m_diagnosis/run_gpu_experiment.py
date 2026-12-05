"""
GPU 机器上运行：学习 14 类原发/继发皮损形态的像素级特征表示（embedding）。

完整验证流程（在 GPU 机器上跑，微调 ResNet50，不再冻结）：
  1) 提取病灶 crop（锚框内区域，resize 224，磁盘缓存）
  2) 微调 ResNet50 编码器（分层学习率：backbone 1e-4 / head 1e-3）
  3) 提取每个病灶的 2048 维 embedding
  4) 特征空间可分性分析：kNN 准确率、类内距离、类间距离
  5) t-SNE 可视化 14 类在特征空间的分布（PNG）
  6) 输出报告（txt）

产物（outputs/ 下）：
  morph_embedder_gpu.pth        编码器权重
  morph_embeddings_gpu.npz      embedding 矩阵（含标签/患者/类别）
  morph_tsne.png                t-SNE 可视化
  morph_report.txt              指标报告

用法:
    python derm1m_diagnosis/run_gpu_experiment.py --epochs 20 --batch_size 64
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from derm1m_diagnosis.morphology_embedding import (            # noqa: E402
    load_or_extract, build_encoder, CropDataset, _collate,
    extract_embeddings, analyze_space, knn_accuracy, LESION_ZH, LESION_CLASSES,
)

OUT_DIR = _PROJECT_ROOT / "derm1m_diagnosis" / "outputs"


def train_gpu(crops, labels, num_classes, device, epochs=20, batch_size=64,
              seed=42):
    """GPU 微调：分层学习率，backbone 1e-4 / head 1e-3。"""
    torch.manual_seed(seed); np.random.seed(seed)
    n = len(labels)
    idx = np.random.permutation(n)
    val_n = max(int(n * 0.15), 1)
    val_idx, tr_idx = idx[:val_n], idx[val_n:]

    tr_ds = CropDataset(crops, labels, tr_idx, train=True)
    va_ds = CropDataset(crops, labels, val_idx, train=False)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,
                       num_workers=4, collate_fn=_collate, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False,
                       num_workers=4, collate_fn=_collate, pin_memory=True)

    model, feat_dim = build_encoder("resnet50", num_classes, pretrained=True)
    model.to(device)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-4},
        {"params": model.head.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    best = 0.0
    for ep in range(epochs):
        model.train()
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = crit(model.classify(x), y)
            loss.backward(); opt.step()
        sched.step()
        model.eval()
        corr = tot = 0
        with torch.no_grad():
            for x, y in va_dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                corr += (model.classify(x).argmax(1) == y).sum().item()
                tot += y.numel()
        acc = corr / tot
        if acc > best:
            best = acc
        print(f"Epoch {ep:2d} | Val Acc {acc:.4f}", flush=True)
    print(f"最佳 val acc: {best:.4f}")
    return model, feat_dim


def visualize_tsne(embeddings, labels, class_names, out_png, max_points=3000):
    """t-SNE 可视化 14 类在特征空间的分布。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    # 降采样（t-SNE 对大量点很慢）
    n = len(labels)
    if n > max_points:
        rng = np.random.default_rng(42)
        sub = rng.choice(n, max_points, replace=False)
        E, y = embeddings[sub], labels[sub]
    else:
        E, y = embeddings, labels

    print(f"t-SNE 降维 {len(E)} 个点...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca")
    Z = tsne.fit_transform(E)

    fig, ax = plt.subplots(figsize=(12, 10))
    cmap = plt.get_cmap("tab20")
    for i, c in enumerate(class_names):
        idx = np.where(y == i)[0]
        ax.scatter(Z[idx, 0], Z[idx, 1], s=8, alpha=0.6,
                   color=cmap(i % 20), label=f"{LESION_ZH.get(c, c)}({c})")
    ax.legend(markerscale=3, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_title("14 类皮损形态在 embedding 空间的 t-SNE 分布")
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"t-SNE 图已保存: {out_png}")


def main():
    ap = argparse.ArgumentParser(description="GPU：学习 14 类皮损形态 embedding")
    ap.add_argument("--labeled_root", type=str, default=str(_PROJECT_ROOT / "labeled"))
    ap.add_argument("--min_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--cache-dir", type=str,
                    default=str(_PROJECT_ROOT / "derm1m_diagnosis" / "cache"))
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    ap.add_argument("--no-tsne", action="store_true", help="跳过 t-SNE 可视化")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("[warn] 未检测到 CUDA，回退到 CPU（会慢很多）")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 64)
    print(f"GPU 实验：14 类皮损形态 embedding（设备 {device}）")
    print("=" * 64)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 数据
    crops, labels, patients, class_names = load_or_extract(
        args.labeled_root, args.min_size, args.cache_dir)
    print(f"\n[1/5] 病灶 crop: {crops.shape}，类别 {len(class_names)}")
    dist = Counter(class_names[l] for l in labels)
    for c, n in dist.most_common():
        print(f"  {LESION_ZH.get(c, c):6s}({c:16s}): {n}")
    zero = [c for c in LESION_CLASSES if c not in dist]
    if zero:
        print(f"  零样本类（数据未标注）: {[LESION_ZH.get(c, c) for c in zero]}")

    # 2) 训练
    print(f"\n[2/5] 微调 ResNet50（{args.epochs} epochs, batch {args.batch_size}）...")
    model, feat_dim = train_gpu(crops, labels, len(class_names), device,
                                args.epochs, args.batch_size)
    ckpt_path = out_dir / "morph_embedder_gpu.pth"
    torch.save({"model_state_dict": model.state_dict(),
                "class_names": class_names, "feat_dim": feat_dim}, ckpt_path)
    print(f"编码器已保存: {ckpt_path}")

    # 3) embedding
    print("\n[3/5] 提取 embedding...")
    embs = extract_embeddings(model, crops, device)
    print(f"embedding: {embs.shape}")

    # 4) 分析
    print("\n[4/5] 特征空间可分性分析...")
    res = analyze_space(embs, labels, class_names, args.k)
    print(f"  kNN 准确率（k={args.k}）: {res['knn_acc']:.4f}")
    print(f"  类内距离（小=紧）: {res['intra_mean']:.4f}")
    print(f"  类间距离（大=分）: {res['inter_mean']:.4f}")

    # 5) 可视化 + 保存
    print("\n[5/5] 保存 + 可视化...")
    emb_path = out_dir / "morph_embeddings_gpu.npz"
    np.savez(emb_path, embeddings=embs, labels=labels,
             patients=patients, class_names=np.array(class_names))
    print(f"embedding 已保存: {emb_path}")

    if not args.no_tsne:
        tsne_path = out_dir / "morph_tsne.png"
        visualize_tsne(embs, labels, class_names, str(tsne_path))

    # 报告
    report = out_dir / "morph_report.txt"
    lines = [
        "14 类皮损形态 embedding 实验报告",
        "=" * 40,
        f"设备: {device}",
        f"病灶数: {len(labels)}，类别数: {len(class_names)}",
        f"kNN 准确率 (k={args.k}): {res['knn_acc']:.4f}",
        f"类内距离均值: {res['intra_mean']:.4f}",
        f"类间距离均值: {res['inter_mean']:.4f}",
        "",
        "各类别样本数:",
    ]
    for c, n in dist.most_common():
        lines.append(f"  {LESION_ZH.get(c, c)}({c}): {n}")
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已保存: {report}")
    print("\n完成。")


if __name__ == "__main__":
    main()
