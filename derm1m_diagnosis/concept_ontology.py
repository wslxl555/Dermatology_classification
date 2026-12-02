"""
Derm1M 概念瓶颈 + 本体树分类（离线重建版）。

思路（对齐 Derm1M 论文的 Concept Bottleneck + 4 级 ontology tree）：
  ① 病灶特征（15 类皮损 + 颜色）→ 映射到 Derm1M 的 130 临床概念（标准概念词汇）
  ② 用重建的 Derm1M ontology tree（疾病层级）作为分类依据，沿树做粗到细匹配
  ③ 输出每张图/每个患者的「层级诊断路径 + 证据概念」，而非现有 4 个脏目录标签

关键说明：
  * ontology.json 官方文件本地未下载（网络受限），这里从 Derm1M 论文 Fig.1e
    的 ontology 结构 + 标准皮肤病学重建一个覆盖 4 病种的简化树；
    网络就绪后可用官方 ontology.json 替换 DERM1M_ONTOLOGY_TREE。
  * 概念词汇与 Derm1M/term_lists/ConceptTerms.json 对齐；wheal(风团) 在检测器中
    无独立类，由 papule/plaque 近似（见 concept 签名注释）。
"""

from __future__ import annotations

from .ontology import DETECTION_CLASSES, DETECTION_CLASSES_ZH

# =============================================================================
# 概念词汇：Derm1M 130 概念里与本项目病灶检测相关的子集
# =============================================================================
# 每个 Derm1M 概念，附带「由哪些检测输出得到」以及是否为核心皮损概念。
# color 类概念（erythema/brown）由病灶颜色占比近似得到。
DERM1M_CONCEPTS = {
    # 皮损形态概念（检测 15 类直接对应）
    "macule": "斑疹", "patch": "斑片", "papule": "丘疹", "plaque": "斑块",
    "nodule": "结节", "vesicle": "水疱", "bulla": "大疱", "pustule": "脓疱",
    "scale": "鳞屑", "crust": "痂", "erosion": "糜烂", "excoriation": "抓痕",
    "scar": "瘢痕", "lichenification": "苔藓化", "fissure": "皲裂",
    # 颜色 / 质地概念（由颜色占比近似）
    "erythema": "红斑/红",
    "brown(hyperpigmentation)": "棕褐/色素沉着",
    # 风团概念（Derm1M 'wheal' 直接关联 urticaria；检测器无 wheal 类，用 papule/plaque 近似）
    "wheal": "风团",
}

# 检测类别 → 同时触发的 Derm1M 概念（一个检测类可触发多个概念）
DETECTION_TO_CONCEPTS = {
    "macule": ["macule"],
    "patch": ["patch"],
    "papule": ["papule"],           # 荨麻疹的风团在检测里主要落在 papule/plaque
    "plaque": ["plaque"],
    "nodule": ["nodule"],
    "vesicle": ["vesicle"],
    "bulla": ["bulla"],
    "pustule": ["pustule"],
    "scale": ["scale"],
    "crust": ["crust"],
    "erosion": ["erosion"],
    "excoriation": ["excoriation"],
    "scar": ["scar"],
    "lichenification": ["lichenification"],
    "fissure": ["fissure"],
}

# =============================================================================
# Derm1M ontology tree（重建，覆盖 4 病种；4 级：大类 → 亚类 → 病种组 → 病种）
# =============================================================================
# 每个病种叶子带概念签名：key(特征性) / supportive(支持) / against(反对)，值为权重。
# 中间节点无签名，分类时沿树向下，用「叶子签名得分」决定路径。
DERM1M_ONTOLOGY_TREE = {
    "name": "皮肤疾病本体 (Derm1M)",
    "children": [
        {
            "name": "Inflammatory 炎症性",
            "children": [
                {
                    "name": "Eczematous Dermatitis 湿疹性皮炎",
                    "children": [
                        {
                            "name": "Atopic Eczema 湿疹",
                            "concepts": {
                                "key": {},
                                "supportive": {
                                    "scale": 1.5, "vesicle": 1.5, "papule": 1.0,
                                    "erosion": 1.0, "crust": 1.0,
                                    "lichenification": 1.2, "excoriation": 1.0,
                                    "erythema": 0.5, "brown(hyperpigmentation)": 0.6,
                                },
                                "against": {"bulla": -0.5},
                            },
                        },
                        {
                            "name": "Allergic Contact Dermatitis 接触性皮炎",
                            "concepts": {
                                "key": {},
                                "supportive": {
                                    "vesicle": 1.5, "erosion": 1.5, "bulla": 1.5,
                                    "crust": 1.0, "scale": 1.0,
                                    "lichenification": 1.0, "erythema": 0.8,
                                },
                                "against": {},
                            },
                        },
                    ],
                },
                {
                    "name": "Urticaria 荨麻疹",
                    "children": [
                        {
                            "name": "Urticaria 荨麻疹",
                            "concepts": {
                                # wheal(风团) 是特征概念，检测里由 papule/plaque 近似
                                "key": {"wheal": 1.5, "papule": 1.2, "plaque": 1.2},
                                "supportive": {"erythema": 0.8},
                                "against": {
                                    "scale": -2.0, "crust": -1.5, "bulla": -1.5,
                                    "erosion": -1.0, "lichenification": -1.0,
                                },
                            },
                        },
                    ],
                },
            ],
        },
        {
            "name": "Autoimmune Bullous 自身免疫性大疱病",
            "children": [
                {
                    "name": "Subepidermal Bullous 表皮下大疱病",
                    "children": [
                        {
                            "name": "Bullous Pemphigoid 类天疱疹",
                            "concepts": {
                                "key": {"bulla": 3.0},
                                "supportive": {
                                    "erosion": 1.5, "crust": 1.0, "vesicle": 1.0,
                                    "erythema": 0.5, "plaque": 0.5,
                                },
                                "against": {},
                            },
                        },
                    ],
                },
            ],
        },
    ],
}


def iter_leaf_nodes(tree=None):
    """遍历 ontology tree，yield (路径, 叶子节点 dict)。"""
    if tree is None:
        tree = DERM1M_ONTOLOGY_TREE

    def _walk(node, path):
        if "concepts" in node:
            yield path, node
        for ch in node.get("children", []):
            yield from _walk(ch, path + [ch["name"]])

    yield from _walk(tree, [tree["name"]])


# =============================================================================
# ① 病灶特征 → Derm1M 概念向量
# =============================================================================
def map_to_concepts(counts, color_red=None, color_brown=None, cap=3):
    """把病灶计数 + 颜色占比映射为 Derm1M 概念向量。

    参数:
        counts: {检测类别: 计数}
        color_red / color_brown: 红/棕褐占比 (0~1)，用于 erythema / brown 概念。
        cap: 计数饱和。

    返回:
        {Derm1M 概念: 强度分数}（>=0，计数饱和；颜色概念为占比本身）。
    """
    concept_scores = {}
    for det, n in counts.items():
        n = min(int(n), cap)
        if n <= 0:
            continue
        for c in DETECTION_TO_CONCEPTS.get(det, []):
            concept_scores[c] = concept_scores.get(c, 0) + n
    # 颜色概念：红/棕褐占比（0~1），直接作为强度
    if color_red is not None and color_red > 0:
        concept_scores["erythema"] = concept_scores.get("erythema", 0) + \
            min(1.0, float(color_red) * 3)
    if color_brown is not None and color_brown > 0:
        concept_scores["brown(hyperpigmentation)"] = \
            concept_scores.get("brown(hyperpigmentation)", 0) + \
            min(1.0, float(color_brown) * 3)
    return concept_scores


def _saturate(x, cap=3.0):
    return min(max(float(x), 0.0), cap)


def _score_node(concepts, node, cap=3):
    """对单个叶子节点，用概念签名打分（正=支持，负=反对）。"""
    score = 0.0
    matched, against = [], []
    sig = node.get("concepts", {})
    for role in ("key", "supportive", "against"):
        for c, w in sig.get(role, {}).items():
            val = concepts.get(c, 0.0)
            if val > 0:
                contrib = w * _saturate(val, cap)
                score += contrib
                entry = (c, round(contrib, 2), role)
                (against if role == "against" else matched).append(entry)
    matched.sort(key=lambda e: -e[1])
    against.sort(key=lambda e: e[1])
    return score, matched, against


# =============================================================================
# ② 概念 → ontology tree 层级分类
# =============================================================================
def classify_ontology(concepts, tree=None):
    """用 ontology tree 对概念向量做层级分类。

    返回:
        {
          "top_path": [大类, 亚类, ..., 病种],   # 层级诊断路径
          "top_name": 病种中文名,
          "top_score": 支持度,
          "rankings": [{path, name, score, matched, against}, ...] 按分数降序,
        }
    """
    if tree is None:
        tree = DERM1M_ONTOLOGY_TREE

    rankings = []
    for path, node in iter_leaf_nodes(tree):
        score, matched, against = _score_node(concepts, node)
        rankings.append({
            "path": path,
            "name": path[-1],
            "score": round(score, 2),
            "matched": matched,
            "against": against,
        })
    rankings.sort(key=lambda r: -r["score"])

    top = rankings[0] if rankings else None
    insufficient = (top is None) or (top["score"] <= 0)
    return {
        "top_path": None if insufficient else top["path"],
        "top_name": None if insufficient else top["name"],
        "top_score": None if insufficient else top["score"],
        "rankings": rankings,
        "insufficient": insufficient,
    }


def _concept_zh(name):
    return DERM1M_CONCEPTS.get(name, name)


def format_ontology_result(res, concepts):
    """把 ontology 分类结果格式化为可读中文。"""
    lines = []
    lines.append("检出 Derm1M 临床概念:")
    if not concepts:
        lines.append("  （无）")
    else:
        items = sorted(concepts.items(), key=lambda kv: -kv[1])
        lines.append("  " + "、".join(f"{_concept_zh(c)}({c})×{v:.1f}"
                                      for c, v in items))

    if res["insufficient"]:
        lines.append("\n本体分类: 证据不足")
        return "\n".join(lines)

    lines.append("\n本体层级诊断（沿 Derm1M ontology tree）:")
    for rank, r in enumerate(res["rankings"], 1):
        path_str = " → ".join(r["path"][1:])  # 去掉根节点
        lines.append(f"\n{rank}. {path_str}  支持度 {r['score']:+.2f}")
        if r["matched"]:
            ev = "；".join(f"{_concept_zh(c)}×{v:.1f}({role})"
                           for c, v, role in r["matched"][:6])
            lines.append(f"   支持概念: {ev}")
        if r["against"]:
            ev = "；".join(f"{_concept_zh(c)}({role} {v:+.1f})"
                           for c, v, role in r["against"][:4])
            lines.append(f"   反对概念: {ev}")

    top = res["rankings"][0]
    lines.append(f"\n结论: 最符合「{' → '.join(top['path'][1:])}」")
    return "\n".join(lines)
