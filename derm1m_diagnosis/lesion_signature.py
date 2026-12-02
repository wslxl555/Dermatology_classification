"""
方向① 第三步：把病灶颜色特征做细，进一步收窄与整图 CNN 的差距。

之前每病灶只用单个红度/亮度均值。这里升级为像素级颜色表示，消融对比：

  基础          : 形态比例(15) + log(总病灶数)(1)
  基础 + RGB    : 每病灶 r/g/b 均值
  基础 + 语义占比: 红 / 棕褐 / 肤色 / 深褐 的像素占比（皮肤科颜色语义）
  基础 + HSV    : 色相(循环均值) / 饱和度 / 明度
  基础 + 全部   : 上三者 + 红度不均匀度(std)

每病灶颜色向量（11 维）:
  [0:3] r/g/b 均值, [3] 红度 std, [4:8] 语义占比(红/棕褐/肤色/深褐),
  [8:11] 色相(循环)/饱和度/明度 均值

患者级聚合取各列均值。阈值沿用 lesion_features 的皮肤科启发式
（红=redness>25, 深褐=brightness<90, 肤色=brightness>170）。

用法:
    python -m derm1m_diagnosis.lesion_signature --classes 3
    python -m derm1m_diagnosis.lesion_signature --classes 4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from derm1m_diagnosis.ontology import (                    # noqa: E402
    DETECTION_CLASSES, DETECTION_CLASSES_ZH, DISEASE_ORDER, DISEASE_NAMES_ZH,
)
from derm1m_diagnosis.diagnose import diagnose             # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

CN_TO_EN = {
    "接触性皮炎": "contact_dermatitis",
    "湿疹": "eczema",
    "类天疱疹": "bullous_pemphigoid",
    "荨麻疹": "urticaria",
}
EN_TO_IDX = {en: i for i, en in enumerate(DISEASE_ORDER)}

# 细颜色特征分组（列索引，对应 _extract_color_vec 的 11 维布局）
COLOR_GROUPS = {
    "RGB均值(3)": [0, 1, 2],
    "红度std(1)": [3],
    "语义占比(4)": [4, 5, 6, 7],
    "HSV(3)": [8, 9, 10],
}
ALL_COLOR_COLS = list(range(11))


def _load_label_mapping():
    det_dir = _PROJECT_ROOT / "dermatology_detection"
    if str(det_dir) not in sys.path:
        sys.path.insert(0, str(det_dir))
    from data.label_mapping import parse_label
    return parse_label


def find_image_for_json(json_path: Path) -> Path | None:
    stem = json_path.stem
    for f in json_path.parent.iterdir():
        if f.is_file() and f.stem == stem and f.suffix.lower() in IMAGE_EXTS:
            return f
    return None


def parse_labelme_shapes(json_path: Path):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    shapes = []
    for s in data.get("shapes", []):
        if s.get("shape_type", "rectangle") != "rectangle":
            continue
        pts = s.get("points") or []
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        shapes.append((s["label"], (int(min(xs)), int(min(ys)),
                                    int(max(xs)), int(max(ys)))))
    return shapes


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


def _extract_color_vec(img_rgb, box):
    """从框内像素提取 11 维细颜色特征。框无效返回 None。"""
    h_img, w_img = img_rgb.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    if x2 <= x1 or y2 <= y1:
        return None

    crop = img_rgb[y1:y2, x1:x2]
    px = crop.reshape(-1, 3).astype(np.float32)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    redness = r - g
    brightness = (r + g + b) / 3.0

    # 语义颜色占比（皮肤科阈值，沿用 lesion_features）
    red = float((redness > 25).mean())
    dark = float((brightness < 90).mean())       # 深褐/黑
    pale = float((brightness > 170).mean())      # 肤色
    brown = float(max(0.0, 1.0 - red - dark - pale))  # 棕褐（剩余）

    # HSV（色相用 sin/cos 循环均值，正确处理红色的 0/179 环绕）
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(np.float32).flatten()
    s = hsv[..., 1].astype(np.float32).flatten()
    v = hsv[..., 2].astype(np.float32).flatten()
    h_rad = h / 180.0 * np.pi
    h_circ = float(np.arctan2(np.sin(h_rad).mean(), np.cos(h_rad).mean()))

    return np.array([
        float(r.mean()), float(g.mean()), float(b.mean()),   # 0:3
        float(redness.std()),                                # 3
        red, brown, pale, dark,                              # 4:8
        h_circ, float(s.mean()), float(v.mean()),            # 8:11
    ], dtype=np.float32)


def extract_patient_signatures(labeled_root, classes=4):
    """扫描 labeled/，返回 per-patient：形态计数 + 每病灶细颜色向量列表。"""
    parse_label = _load_label_mapping()
    labeled = Path(labeled_root)
    patients = defaultdict(lambda: {
        "disease": None, "counts": Counter(), "colors": [], "n_images": 0,
    })
    skipped_labels = Counter()
    n_json = 0

    for json_path in sorted(labeled.rglob("*.json")):
        img_path = find_image_for_json(json_path)
        if img_path is None:
            continue
        disease = CN_TO_EN.get(img_path.parent.name)
        if disease is None:
            continue
        if classes == 3 and disease == "contact_dermatitis":
            continue
        n_json += 1
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pid = extract_patient_id(img_path.name)
        rec = patients[pid]
        rec["disease"] = disease
        rec["n_images"] += 1

        for label, bbox in parse_labelme_shapes(json_path):
            dets = parse_label(label)
            if not dets:
                skipped_labels[label] += 1
                continue
            for det in dets:
                rec["counts"][det] += 1
            cv = _extract_color_vec(img_rgb, bbox)
            if cv is not None:
                rec["colors"].append(cv)

    return dict(patients), {"n_json": n_json, "skipped_labels": dict(skipped_labels)}


def _counts_to_vector(counts: Counter) -> np.ndarray:
    return np.array([counts.get(c, 0) for c in DETECTION_CLASSES], dtype=np.float32)


def _base_features(counts_vec: np.ndarray, use_counts: bool) -> np.ndarray:
    total = float(counts_vec.sum())
    if use_counts:
        body = np.minimum(counts_vec, 3.0)
    else:
        body = counts_vec / total if total > 0 else np.zeros_like(counts_vec)
    return np.concatenate([body, [math.log1p(total)]])


def _color_features(rec, cols) -> np.ndarray:
    """患者级颜色特征：每病灶颜色向量在指定列上的均值。"""
    if not rec["colors"]:
        return np.zeros(len(cols), dtype=np.float32)
    arr = np.vstack(rec["colors"])[:, cols]
    return arr.mean(axis=0).astype(np.float32)


def build_feature_matrix(patients, use_counts, color_cols):
    pat_ids = sorted(patients.keys())
    rows = []
    for pid in pat_ids:
        rec = patients[pid]
        base = _base_features(_counts_to_vector(rec["counts"]), use_counts)
        if color_cols:
            base = np.concatenate([base, _color_features(rec, color_cols)])
        rows.append(base)
    return pat_ids, np.vstack(rows)


def rule_baseline(patients):
    y_true, y_pred, scores = [], [], {}
    for pid, rec in patients.items():
        counts = dict(rec["counts"])
        res = diagnose(counts)
        y_true.append(EN_TO_IDX[rec["disease"]])
        y_pred.append(EN_TO_IDX[res["top_disease"]] if res["top_disease"] else -1)
        sd = {r["disease"]: r["score"] for r in res["rankings"]}
        scores[pid] = np.array([sd.get(d, 0.0) for d in DISEASE_ORDER], dtype=np.float32)
    return np.array(y_true), np.array(y_pred), scores


def _make_clf(max_iter):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=max_iter, class_weight="balanced")),
    ])


def cv_eval(X, y, folds, seed, max_iter):
    min_cls = min(Counter(y.tolist()).values())
    n_splits = folds
    if min_cls < n_splits:
        n_splits = max(2, min_cls)
    accs, f1s = [], []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in skf.split(X, y):
        clf = _make_clf(max_iter)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[va])
        accs.append(accuracy_score(y[va], pred))
        f1s.append(f1_score(y[va], pred, average="macro", zero_division=0))
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(f1s)), float(np.std(f1s))


def _metrics_acc_f1(y_true, y_pred):
    valid = y_pred >= 0
    yt, yp = y_true[valid], y_pred[valid]
    if len(yt) == 0:
        return 0.0, 0.0, 0
    return (float(accuracy_score(yt, yp)), float(f1_score(yt, yp, average="macro",
                                                          zero_division=0)), int(len(yt)))


def main():
    ap = argparse.ArgumentParser(description="病灶签名 + 细颜色特征 → 病种（消融）")
    ap.add_argument("--labeled_root", type=str, default=str(_PROJECT_ROOT / "labeled"))
    ap.add_argument("--classes", type=int, default=3, choices=[3, 4])
    ap.add_argument("--use-counts", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_iter", type=int, default=1000)
    args = ap.parse_args()

    print("=" * 68)
    print("病灶签名 → 病种：细颜色特征消融")
    print("=" * 68)

    patients, stats = extract_patient_signatures(args.labeled_root, args.classes)
    print(f"\n扫描 {stats['n_json']} 个 JSON，得到 {len(patients)} 个患者")
    if stats["skipped_labels"]:
        print(f"无法识别的病灶标签（已跳过）: "
              f"{dict(Counter(stats['skipped_labels']).most_common(8))}")

    print("\n病种分布（患者数 / 病灶数）:")
    dist = defaultdict(lambda: [0, 0])
    for rec in patients.values():
        dist[rec["disease"]][0] += 1
        dist[rec["disease"]][1] += sum(rec["counts"].values())
    for d in DISEASE_ORDER:
        if d in dist:
            print(f"  {DISEASE_NAMES_ZH[d]:6s}: 患者 {dist[d][0]:3d} / 病灶 {dist[d][1]:4d}")

    # 规则基线
    y_true, y_pred, _ = rule_baseline(patients)
    rule_acc, rule_f1, n = _metrics_acc_f1(y_true, y_pred)
    print(f"\n[A 规则本体] 零训练，患者 {n}:  Accuracy {rule_acc:.4f}  Macro-F1 {rule_f1:.4f}")

    pat_ids = sorted(patients.keys())
    y = np.array([EN_TO_IDX[patients[p]["disease"]] for p in pat_ids])

    # 消融
    print(f"\n{'特征组合':28s} {'Acc':>10s} {'Macro-F1':>12s}")
    print("-" * 54)

    def _run(name, color_cols):
        _, X = build_feature_matrix(patients, args.use_counts, color_cols)
        a, asd, f, fsd = cv_eval(X, y, args.folds, args.seed, args.max_iter)
        print(f"{name:28s} {a:>7.4f}±{asd:<.3f} {f:>9.4f}±{fsd:<.3f}")
        return f

    base_f1 = _run("基础(形态+总数)", None)
    for gname, cols in COLOR_GROUPS.items():
        _run(f"基础 + {gname}", cols)
    _run("基础 + 全部颜色(11)", ALL_COLOR_COLS)

    # 逐组累加（看是否 1+1>2）
    _, X_inc = build_feature_matrix(patients, args.use_counts, [])
    print("-" * 54)
    print(f"增量累加（Macro-F1）:")
    print(f"  基础                       : {base_f1:.4f}")
    inc = list(COLOR_GROUPS.keys())
    # 按语义占比 + RGB + HSV + std 顺序累加
    order = ["语义占比(4)", "RGB均值(3)", "HSV(3)", "红度std(1)"]
    cur_cols = []
    for g in order:
        cur_cols += COLOR_GROUPS[g]
        _, X = build_feature_matrix(patients, args.use_counts, cur_cols)
        _, _, f, _ = cv_eval(X, y, args.folds, args.seed, args.max_iter)
        print(f"  +{g:12s} 累计{len(cur_cols):2d}维 -> {f:.4f}")


if __name__ == "__main__":
    main()
