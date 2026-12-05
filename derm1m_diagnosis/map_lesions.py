"""
纯病灶标签 → Derm1M ontology tree 映射（默认忽略文件名 / 目录标签 / 颜色）。

对每张图，解析其 LabelMe 病灶标签（shape.label 形态标注）映射到 Derm1M 临床概念，
再沿 ontology tree 做层级诊断。可选 `--color` 读图片算病灶的红/棕褐占比，
作为颜色概念（erythema / brown(hyperpigmentation)）纳入映射。

核心 API：
    map_labels_to_ontology(raw_labels, color_red=None, color_brown=None)

用法:
    python -m derm1m_diagnosis.map_lesions --labels "Bulla,Papule+Vesicle"
    python -m derm1m_diagnosis.map_lesions --json labeled/类天疱疹/xxx.json --color
    python -m derm1m_diagnosis.map_lesions --dir labeled --color
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from derm1m_diagnosis.concept_ontology import (            # noqa: E402
    map_to_concepts, classify_ontology, format_ontology_result,
)
from derm1m_diagnosis.ontology import DETECTION_CLASSES_ZH  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _load_parse_label():
    det_dir = _PROJECT_ROOT / "dermatology_detection"
    if str(det_dir) not in sys.path:
        sys.path.insert(0, str(det_dir))
    from data.label_mapping import parse_label
    return parse_label


def parse_json_shapes(json_path) -> list[tuple[str, tuple]]:
    """从 LabelMe JSON 提取所有 (label, bbox)，仅矩形。"""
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
        bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
        shapes.append((s.get("label", ""), bbox))
    return shapes


def find_image_for_json(json_path: Path) -> Path | None:
    stem = json_path.stem
    for f in json_path.parent.iterdir():
        if f.is_file() and f.stem == stem and f.suffix.lower() in IMAGE_EXTS:
            return f
    return None


def _color_ratios(img_rgb, boxes):
    """计算病灶框内像素的整图级红/棕褐占比（语义颜色，阈值沿用临床启发式）。

    红 = redness(r-g) > 25 的像素占比；棕褐 = 除去红/深褐/肤色后的剩余。
    返回 (红占比, 棕褐占比)，无有效框时返回 (None, None)。
    """
    h, w = img_rgb.shape[:2]
    reds, browns = [], []
    for (x1, y1, x2, y2) in boxes:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = img_rgb[y1:y2, x1:x2].reshape(-1, 3).astype(np.float32)
        r, g, b = crop[:, 0], crop[:, 1], crop[:, 2]
        redness = r - g
        brightness = (r + g + b) / 3.0
        red = float((redness > 25).mean())
        dark = float((brightness < 90).mean())
        pale = float((brightness > 170).mean())
        brown = max(0.0, 1.0 - red - dark - pale)
        reds.append(red)
        browns.append(brown)
    if not reds:
        return None, None
    return float(np.mean(reds)), float(np.mean(browns))


def map_labels_to_ontology(raw_labels, color_red=None, color_brown=None):
    """纯病灶标签列表 → ontology tree 层级诊断。

    参数:
        raw_labels: 病灶标签字符串列表（如 ["Bulla", "Papule+Vesicle", "斑片+丘疹"]）。
        color_red / color_brown: 可选的红/棕褐占比（0~1），纳入颜色概念。

    返回:
        (ontology_result, concepts, counts)
    """
    parse_label = _load_parse_label()
    counts = Counter()
    for raw in raw_labels:
        for det in parse_label(raw):
            counts[det] += 1
    concepts = map_to_concepts(dict(counts), color_red, color_brown)
    res = classify_ontology(concepts)
    return res, concepts, dict(counts)


def map_json_to_ontology(json_path, use_color=False):
    """读一张 LabelMe JSON，映射到 ontology tree。use_color=True 时读图算颜色。"""
    shapes = parse_json_shapes(json_path)
    raw_labels = [lab for lab, _ in shapes]
    red = brown = None
    if use_color:
        img_path = find_image_for_json(json_path)
        if img_path is not None:
            img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8),
                               cv2.IMREAD_COLOR)
            if img is not None:
                red, brown = _color_ratios(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                                           [bb for _, bb in shapes])
    return map_labels_to_ontology(raw_labels, red, brown), (red, brown)


def _report(source, raw_labels, red=None, brown=None):
    res, concepts, counts = map_labels_to_ontology(raw_labels, red, brown)
    print(f"\n【{source}】")
    print(f"病灶标签: {raw_labels if raw_labels else '(无)'}")
    if red is not None:
        print(f"颜色占比: 红 {red:.2f} / 棕褐 {brown:.2f}")
    zh = "、".join(f"{DETECTION_CLASSES_ZH[c]}×{n}" for c, n in counts.items())
    print(f"解析为 14 类皮损: {zh or '(无)'}")
    print(format_ontology_result(res, concepts))
    return res


def main():
    ap = argparse.ArgumentParser(description="纯病灶标签 → ontology tree 映射")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--labels", type=str, help="逗号分隔的病灶标签，如 'Bulla,Papule+Vesicle'")
    g.add_argument("--json", type=str, help="单张 LabelMe JSON 路径")
    g.add_argument("--dir", type=str, help="目录，遍历所有 JSON")
    ap.add_argument("--color", action="store_true",
                    help="读图片算病灶红/棕褐占比，纳入颜色概念")
    args = ap.parse_args()

    if args.labels:
        _report("命令行标签", [x.strip() for x in args.labels.split(",") if x.strip()])
        return

    if args.json:
        p = Path(args.json)
        (res, _, counts), (red, brown) = map_json_to_ontology(p, args.color)
        _report(p.name, [lab for lab, _ in parse_json_shapes(p)], red, brown)
        return

    # --dir：遍历所有 JSON，汇总
    counter = Counter()
    n = 0
    for jp in sorted(Path(args.dir).rglob("*.json")):
        (res, _, _), _ = map_json_to_ontology(jp, args.color)
        top = res["top_name"] if res["top_name"] else "(证据不足)"
        counter[top] += 1
        n += 1
    mode = "标签+颜色" if args.color else "纯标签"
    print(f"\n共 {n} 张图，{mode} → ontology 分类分布:")
    for name, c in sorted(counter.items(), key=lambda kv: -kv[1]):
        print(f"  {name:30s} {c}")


if __name__ == "__main__":
    main()
