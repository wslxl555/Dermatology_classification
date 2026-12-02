"""
官方 Derm1M ontology.json 下载与解析（网络就绪后使用）。

Derm1M 数据集（HuggingFace: redlessone/Derm1M）提供 ontology.json —— 390 皮肤疾病
的 4 级层级本体（疾病 → 层级路径，如 folliculitis: inflammatory → infectious →
bacterial → folliculitis）。本模块在权重/网络就绪后：

  1) download_ontology()   从 HuggingFace 下载 ontology.json
  2) load_ontology_tree()  解析成统一树结构 {name, children}（自适应多种 schema）
  3) get_disease_path()    查某疾病的 4 级路径
  4) list_diseases()       列出所有疾病及其路径

解析是「自适应」的：因为官方 ontology.json 的确切 schema 需下载后确认，这里
同时支持嵌套树(name/children)、flat 映射(疾病→路径字符串/列表)等常见形式，
并打印顶层结构供人工核对。

用法:
    python -m derm1m_diagnosis.ontology_loader --download        # 下载
    python -m derm1m_diagnosis.ontology_loader --file ontology.json --list
    python -m derm1m_diagnosis.ontology_loader --file ontology.json --find "Eczema"
"""

from __future__ import annotations

import json
from pathlib import Path


def download_ontology(repo="redlessone/Derm1M", filename="ontology.json",
                      cache_dir=None) -> str:
    """从 HuggingFace 下载 Derm1M 的 ontology.json，返回本地路径。"""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError("需要 huggingface_hub: pip install huggingface_hub")
    print(f"下载 {repo}/{filename}（首次需联网）...")
    return hf_hub_download(repo, filename, repo_type="dataset", cache_dir=cache_dir)


# =============================================================================
# 自适应解析：多种可能的 schema → 统一树 {name, children}
# =============================================================================
def _to_tree(node, name=None):
    """把任意一个节点转成统一树 {name, children}。"""
    if isinstance(node, dict):
        # 树节点：{name, children} 或 {label/title, children/subtree}
        key = next((k for k in ("name", "label", "title", "disease") if k in node), None)
        children_key = next((k for k in ("children", "subtree", "subcategories", "items")
                             if k in node), None)
        n = node.get(key) if key else name
        if children_key:
            ch = [_to_tree(c) for c in node[children_key]]
            return {"name": str(n), "children": ch}
        # 无 children 的叶子
        return {"name": str(n)}
    if isinstance(node, str):
        return {"name": node}
    return {"name": str(name or node)}


def load_ontology_tree(path) -> dict:
    """解析 ontology.json，返回统一树 {name, children}（尽力自适应 schema）。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    # 情况 1：嵌套树（dict 带 name/children，或 list 是根节点列表）
    if isinstance(data, list):
        return {"name": "root", "children": [_to_tree(c) for c in data]}
    if isinstance(data, dict):
        # 有 children / subtree 键 → 嵌套树
        if any(k in data for k in ("children", "subtree", "subcategories")):
            return _to_tree(data, name=data.get("name", "root"))
        # 情况 2：flat 映射 {疾病: 路径字符串/列表}
        # 先探测 value 类型
        vals = list(data.values())
        if vals and all(isinstance(v, (str, list)) for v in vals[:20]):
            print("[info] 检测到 flat 映射（疾病 → 路径），尝试重建树...")
            return _flat_to_tree(data)
        # 情况 3：其他未知结构，原样返回
        print("[warn] 无法识别的 ontology 结构，返回原始 dict")
        return data
    raise ValueError(f"无法解析 ontology.json，顶层类型 {type(data)}")


def _flat_to_tree(mapping: dict) -> dict:
    """把 {疾病: "a → b → c → 病"} 或 {疾病: [a,b,c,病]} 重建为树。"""
    root = {"name": "root", "children": []}

    def _insert(node, parts):
        if not parts:
            return
        head = parts[0].strip()
        child = next((c for c in node["children"] if c["name"] == head), None)
        if child is None:
            child = {"name": head, "children": []}
            node["children"].append(child)
        _insert(child, parts[1:])

    for disease, path in mapping.items():
        if isinstance(path, str):
            parts = [p.strip() for p in path.replace("->", "→").split("→") if p.strip()]
        elif isinstance(path, (list, tuple)):
            parts = [str(p).strip() for p in path if str(p).strip()]
        else:
            continue
        if not parts:
            continue
        # 路径字符串若已含疾病名（最后一级），不重复 append
        if parts[-1].lower() != str(disease).lower():
            parts.append(str(disease))
        _insert(root, parts)
    return root


def iter_leaves(tree):
    """遍历树，yield (完整路径, 叶子名)。"""
    def _walk(node, path):
        if not node.get("children"):
            yield path + [node["name"]], node["name"]
        for c in node.get("children", []):
            yield from _walk(c, path + [node["name"]])
    for c in tree.get("children", []):
        yield from _walk(c, [])


def get_disease_path(tree, disease, case_insensitive=True):
    """查找疾病在树中的 4 级路径，找不到返回 None。"""
    q = disease.lower() if case_insensitive else disease
    for path, leaf in iter_leaves(tree):
        if (leaf.lower() if case_insensitive else leaf) == q:
            return path
    return None


def list_diseases(tree, max_show=100):
    """列出所有疾病及其路径。"""
    rows = []
    for path, leaf in iter_leaves(tree):
        rows.append((leaf, " → ".join(path)))
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Derm1M 官方 ontology.json 工具")
    ap.add_argument("--download", action="store_true", help="从 HuggingFace 下载")
    ap.add_argument("--file", type=str, default=None, help="本地 ontology.json 路径")
    ap.add_argument("--find", type=str, default=None, help="查某疾病的路径")
    ap.add_argument("--list", action="store_true", help="列出所有疾病")
    ap.add_argument("--max_show", type=int, default=60)
    args = ap.parse_args()

    if args.download:
        p = download_ontology()
        print(f"已下载: {p}")
        return
    if not args.file:
        ap.error("需要 --download 或 --file")
    if not Path(args.file).exists():
        raise FileNotFoundError(f"ontology.json 不存在: {args.file}")

    tree = load_ontology_tree(args.file)
    print(f"ontology 树: 根节点 {tree.get('name', '?')}，"
          f"共 {len(list(list_diseases(tree, 10**9)))} 个叶子疾病")

    if args.find:
        path = get_disease_path(tree, args.find)
        print(f"\n「{args.find}」的层级路径:")
        print("  " + (" → ".join(path) if path else "（未找到）"))
    if args.list:
        rows = list_diseases(tree)
        print(f"\n所有疾病（前 {min(args.max_show, len(rows))} 个）:")
        for leaf, path in rows[:args.max_show]:
            print(f"  {leaf:28s} {path}")


if __name__ == "__main__":
    main()
