"""
DermLIP 零样本概念标注（网络就绪后使用）。

把「检测器给概念」升级为「DermLIP 直接给临床概念分数」：用 CLIP 式模型对图像与
概念 prompt 做匹配，得到每个临床概念的 presence score，无需任何检测/标注。

概念词汇来自本地 Derm1M/.../ConceptTerms.json（形态/颜色/皮肤镜等标准临床概念，
当前 64 个；Derm1M 数据集完整 130 概念在 concept.csv 中）。

机制严格对齐 Derm1M concept_annotation/model.py：
  image_features = encode_image(img)                  # 归一化
  target_emb(T,N_terms,D) = encode_text("... {概念词} ...")   # 模板 × 同义词
  ref_emb(T,D)             = encode_text("... 无概念 ...")
  target_sim(T)  = target_emb @ img 的 N_terms 平均
  ref_sim(T)     = ref_emb @ img
  presence = mean_t( softmax([target_sim_t/TEMP, ref_sim_t/TEMP])[0] )

依赖（网络就绪后）：pip install open_clip_torch；权重从 HuggingFace 自动下载。

模型 ID：
  - 'hf-hub:redlessone/DermLIP_ViT-B-16'
  - 'hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256'（更强）

用法:
    python -m derm1m_diagnosis.dermlip --image a.jpg --top 10
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .ontology import DERM1M_CONCEPT_TERMS_PATH

CONCEPT_PROMPT_TEMPLATES = [
    "This is skin image of {}",
    "This is dermatology image of {}",
    "This is image of {}",
    "A skin image of {}",
    "An image of {}, a skin condition.",
    "{}, a skin disorder, is shown in this image.",
]
CONCEPT_PROMPT_REFS = [
    ["This is skin image"],
    ["This is dermatology image"],
    ["This is image"],
    ["A skin image"],
    ["An image of a skin condition."],
    ["a skin disorder is shown in this image."],
]

# 与官方一致：temp = 1 / exp(4.5944)
_TEMP = 1.0 / np.exp(4.5944)


def _softmax(x, axis=0):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def load_concept_terms(concept_terms_json=None):
    path = Path(concept_terms_json or DERM1M_CONCEPT_TERMS_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"未找到概念术语表: {path}\n"
            f"请确认 Derm1M/concept_annotation/term_lists/ConceptTerms.json 存在。"
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class DermLIPAnnotator:
    """DermLIP 零样本概念标注器。"""

    def __init__(self, model_id="hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256",
                 concept_terms_json=None, device=None):
        if device is None:
            device = "cuda" if self._cuda_available() else "cpu"
        self.device = device
        self.model_id = model_id
        self.concept_terms = load_concept_terms(concept_terms_json)
        self.concept_names = list(self.concept_terms.keys())

        import torch
        self.torch = torch
        self._load_model()
        self._precompute_prompt_embeddings()

    @staticmethod
    def _cuda_available():
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def _load_model(self):
        try:
            import open_clip
        except ImportError:
            raise ImportError(
                "DermLIP 概念标注需要 open_clip_torch。\n"
                "  请先安装: pip install open_clip_torch"
            )
        print(f"加载 DermLIP: {self.model_id}（首次会从 HuggingFace 下载权重）")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.model_id)
        self.tokenizer = open_clip.get_tokenizer(self.model_id)
        self.model = self.model.to(self.device).eval()

    def _precompute_prompt_embeddings(self):
        """预计算每个概念的 target 嵌入 (T,N_terms,D) 与 reference (T,D)。"""
        torch = self.torch
        device = self.device

        with torch.no_grad():
            ref_tok = [self.tokenizer(refs).to(device) for refs in CONCEPT_PROMPT_REFS]
            ref_emb = torch.stack([self.model.encode_text(t) for t in ref_tok])
        self.ref_norm = ref_emb / ref_emb.norm(dim=2, keepdim=True)  # (T,1,D)

        self.target_norm = {}
        print(f"预计算 {len(self.concept_names)} 个概念 prompt 嵌入...")
        with torch.no_grad():
            for i, concept in enumerate(self.concept_names):
                terms = self.concept_terms[concept]
                # (T, N_terms) 个 prompt：模板 × 同义词
                prompt_target = [
                    [tpl.format(term) for term in terms]
                    for tpl in CONCEPT_PROMPT_TEMPLATES
                ]
                tok = [self.tokenizer(pl).to(device) for pl in prompt_target]
                emb = torch.stack([self.model.encode_text(t) for t in tok])  # (T,N_terms,D)
                self.target_norm[concept] = emb / emb.norm(dim=2, keepdim=True)
                if (i + 1) % 25 == 0:
                    print(f"  {i+1}/{len(self.concept_names)}")

    @staticmethod
    def _load_image(image_path):
        import cv2
        from PIL import Image
        img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8),
                           cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    def annotate(self, image) -> dict[str, float]:
        """对一张图（PIL 或路径）返回 {概念: presence score}（按分数降序）。"""
        torch = self.torch
        if isinstance(image, (str, Path)):
            image = self._load_image(str(image))
        x = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model.encode_image(x).detach().cpu().float()
        img_norm = feat / feat.norm(dim=1, keepdim=True)  # (1, D)

        ref_sims = (self.ref_norm.float() @ img_norm.T).mean(dim=1).squeeze(1)  # (T,)
        scores = {}
        for concept in self.concept_names:
            t = self.target_norm[concept].float()               # (T,N_terms,D)
            target_sims = (t @ img_norm.T).mean(dim=1).squeeze(1)  # (T,) 对 N_terms 平均
            # 先对每模板 softmax，再对模板平均（对齐官方）
            presence = _softmax(
                np.stack([target_sims.numpy() / _TEMP, ref_sims.numpy() / _TEMP]),
                axis=0,
            )[0].mean()
            scores[concept] = float(presence)
        return dict(sorted(scores.items(), key=lambda kv: -kv[1]))


def main():
    import argparse
    ap = argparse.ArgumentParser(description="DermLIP 零样本概念标注")
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--model", type=str,
                    default="hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256")
    ap.add_argument("--concept_terms_json", type=str, default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    ann = DermLIPAnnotator(args.model, args.concept_terms_json, args.device)
    scores = ann.annotate(args.image)
    print(f"\n图片: {args.image}")
    print(f"Top {args.top} Derm1M 临床概念（presence score）:")
    for i, (c, s) in enumerate(list(scores.items())[:args.top], 1):
        print(f"  {i:2d}. {c:30s} {s:.4f}")


if __name__ == "__main__":
    main()
