"""
根据 labeled/ 的 .json 病灶标签 → Derm1M ontology tree 病种分类 + 置信度。

对每张标注图（LabelMe JSON），解析其病灶标签 → Derm1M 概念 → 沿重建的 ontology
tree 做层级分类，输出「最符合病种 + softmax 相对置信度」，并写 CSV 汇总。

置信度 = 对 4 个叶子病种的 evidence score 做 softmax（与 diagnose.py 一致），
表示病种间的相对可能性，不是校准概率。

用法:
    python -m derm1m_diagnosis.classify_labeled                  # 纯标签（默认）
    python -m derm1m_diagnosis.classify_labeled --color          # 额外读图算红/棕褐占比
    python -m derm1m_diagnosis.classify_labeled --out out.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from derm1m_diagnosis.map_lesions import map_json_to_ontology, parse_json_shapes  # noqa: E402
from derm1m_diagnosis.ontology import DISEASE_NAMES_ZH  # noqa: E402

try:  # 控制台中文按 UTF-8 输出，避免 Windows GBK 乱码
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

_ZH_TO_DISEASE = {zh: key for key, zh in DISEASE_NAMES_ZH.items()}   # {中文名: 病种key}
_DISEASE_TO_ZH = {key: zh for zh, key in _ZH_TO_DISEASE.items()}     # {病种key: 中文名}


def leaf_to_disease(leaf_name: str) -> tuple[str | None, str]:
    """叶子节点名（如 'Atopic Eczema 湿疹'）→ (病种 key, 中文名)。"""
    for zh, key in _ZH_TO_DISEASE.items():
        if zh in leaf_name:
            return key, zh
    return None, leaf_name


def softmax_conf(rankings: list[dict], temperature: float = 1.0) -> list[float]:
    """对叶子 evidence score 做 softmax，得到相对置信度分布。"""
    scores = [r["score"] for r in rankings]
    if not scores:
        return []
    mx = max(scores)
    exps = [math.exp((s - mx) / temperature) for s in scores]
    denom = sum(exps) or 1.0
    return [e / denom for e in exps]


def classify_one(json_path: Path, use_color: bool = False) -> dict:
    """对单张 LabelMe JSON 做本体树分类，返回含置信度的结果。"""
    (res, _concepts, counts), _ = map_json_to_ontology(json_path, use_color=use_color)
    confs = softmax_conf(res["rankings"])

    rows = []
    for r, conf in zip(res["rankings"], confs):
        key, zh = leaf_to_disease(r["name"])
        rows.append({
            "disease": key,
            "disease_zh": zh,
            "path": " → ".join(r["path"][1:]),  # 去掉根节点
            "score": r["score"],
            "confidence": round(conf, 4),
        })

    if res["insufficient"]:
        top = {"disease": None, "disease_zh": "证据不足", "score": None, "confidence": None}
    else:
        top = rows[0]

    return {
        "insufficient": res["insufficient"],
        "counts": counts,
        "top": top,
        "ranking": rows,
    }


def main():
    ap = argparse.ArgumentParser(description="labeled/ 病灶标签 → ontology tree 病种 + 置信度")
    ap.add_argument("--root", type=str, default=str(_PROJECT_ROOT / "labeled"),
                    help="标注数据根目录（默认 labeled/）")
    ap.add_argument("--out", type=str, default=str(_PROJECT_ROOT / "derm1m_diagnosis"
                                                  / "outputs" / "ontology_classification.csv"))
    ap.add_argument("--color", action="store_true",
                    help="额外读图算红/棕褐占比，纳入颜色概念")
    args = ap.parse_args()

    root = Path(args.root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    json_files = sorted(root.rglob("*.json"))
    print(f"遍历 {root}：共 {len(json_files)} 个 JSON（模式={args.color and '标签+颜色' or '纯标签'}）")

    fieldnames = [
        "image", "folder",
        "top_disease", "top_disease_zh", "top_path", "confidence", "score",
        "top2_disease", "top2_disease_zh", "top2_confidence", "top2_score",
        "top3_disease", "top3_disease_zh", "top3_confidence", "top3_score",
        "counts",
    ]
    rows = []
    for jp in json_files:
        folder = jp.parent.name
        r = classify_one(jp, use_color=args.color)
        ranking = r["ranking"]
        counts_zh = "、".join(f"{c}×{n}" for c, n in sorted(r["counts"].items()))

        def pick(i):
            if 0 <= i < len(ranking):
                x = ranking[i]
                return x["disease"], x["disease_zh"], x["confidence"], x["score"]
            return None, None, None, None

        top_d, top_zh, top_conf, top_score = (pick(0) if not r["insufficient"]
                                              else (None, "证据不足", None, None))
        top_path = ranking[0]["path"] if not r["insufficient"] else None
        t2 = pick(1)
        t3 = pick(2)

        rows.append({
            "image": jp.stem,
            "folder": folder,
            "top_disease": top_d,
            "top_disease_zh": top_zh,
            "top_path": top_path,
            "confidence": top_conf,
            "score": top_score,
            "top2_disease": t2[0], "top2_disease_zh": t2[1],
            "top2_confidence": t2[2], "top2_score": t2[3],
            "top3_disease": t3[0], "top3_disease_zh": t3[1],
            "top3_confidence": t3[2], "top3_score": t3[3],
            "counts": counts_zh,
        })

    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"已写入 {out_path}")

    # ---- 汇总 ----
    pred_dist = Counter(r["top_disease"] or "insufficient" for r in rows)
    print("\n本体分类分布:")
    for k, n in sorted(pred_dist.items(), key=lambda kv: -kv[1]):
        zh = _DISEASE_TO_ZH.get(k, k)
        print(f"  {k:20s} {zh:6s} {n}")

    # 目录标签 vs 本体预测 交叉表（目录标签是脏的，仅供对照）
    folder_names = ["湿疹", "类天疱疹", "荨麻疹", "接触性皮炎"]
    print("\n交叉表（行=目录标签，列=本体预测）:")
    cols = ["湿疹", "类天疱疹", "荨麻疹", "接触性皮炎", "证据不足"]
    print("  " + "".join(f"{c:>8s}" for c in cols))
    for fld in folder_names:
        sub = [r for r in rows if r["folder"] == fld]
        if not sub:
            continue
        cells = []
        for c in cols:
            if c == "证据不足":
                n = sum(1 for r in sub if r["top_disease"] is None)
            else:
                key = _ZH_TO_DISEASE.get(c)
                n = sum(1 for r in sub if r["top_disease"] == key)
            cells.append(f"{n:>8d}")
        print(f"  {fld:<6s}" + "".join(cells))


if __name__ == "__main__":
    main()
