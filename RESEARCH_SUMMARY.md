# 皮肤疾病诊断研究小结

> 主题：基于病灶检测的炎症性/自身免疫性皮肤病可解释诊断，结合 Derm1M / PanDerm 基础模型与临床本体。
> 更新日期：2026-12-01

---

## 1. 项目概览与数据现状

**目标病种（4 类，均为炎症性/自身免疫性皮肤病）**：接触性皮炎、湿疹、类天疱疹（大疱性类天疱疮）、荨麻疹。

**数据（`labeled/` + `unlabeled/`）**

| 病种 | labeled（含 LabelMe 病灶标注） | unlabeled（仅图片） |
|---|---|---|
| 湿疹 | 200 | 329 |
| 类天疱疹 | 55 | 161 |
| 荨麻疹 | 89 | 133 |
| 接触性皮炎 | 7 | 0 |
| **合计** | **351** | **623** |

- 病灶标注为 15 类皮损词汇（斑疹/斑片/丘疹/斑块/结节/水疱/大疱/脓疱/鳞屑/痂/糜烂/抓痕/瘢痕/苔藓化/皲裂）。
- 351 张标注 → 约 227 个患者（患者级拆分，避免同一患者跨 train/test 泄漏）。

**已有工程**：`dermatology_detection`（病灶检测 + 疾病分类）、`dermatology_classifier`（整图 3 分类 + 病灶 crop 分类 + 可解释推理）。

---

## 2. 三篇参考文献定位

| 论文 | 核心 | 与本项目的关联 |
|---|---|---|
| **PanDerm**（Nat Med 2025） | 200 万图 × 4 模态自监督预训练视觉基础模型 | 少标注（10%）即达 SOTA；含病灶分割、128 病种鉴别 |
| **Derm1M**（arXiv 2503.14911） | 100 万图文对、390 病种、130 临床概念、4 级本体 | **病灶形态/概念是本体一等公民**；DermLIP 零样本概念标注 |
| **JAMA Derm 2026** | 真实场景里 AI vs 652 名医生 | **基础模型仍输给 >10 年专家**；罕见/非典型是短板；缺"为什么" |

**共同信号**：基础模型 + 视觉语言 + 临床本体方向正确、少标注有效；但在困难/非典型病例上仍不足，且需要可解释性。

**本项目独特性**：三篇论文中心几乎都是皮肤癌，而本项目是**炎症性/自身免疫性皮肤病**，且拥有**病灶级标注**（天然对齐 Derm1M 的"概念标注"）。

---

## 3. 技术路线与已完成工作

### 3.1 病灶检测与分类（已有基础）

- 检测器输出 15 类皮损（FCOS/FasterRCNN 等），整图疾病分类器 ~0.91 患者级准确率。
- **已知问题**：现有检测 checkpoint（`best.pth`）是用旧 8 个前景类训练的，与当前 15 类 config 不匹配（size mismatch），需按 15 类重训后才能端到端跑检测。

### 3.2 离线本体规则推理（`derm1m_diagnosis/`）

- `ontology.py`：15 类皮损 + 4 病种的临床本体（关键/支持/反对损害 + 权重），概念名对齐 Derm1M。
- `diagnose.py`：计数饱和 + 加权证据 + 鉴别诊断排序（可解释）。
- 纯规则零训练基线：**患者级 Macro-F1 0.43**（远低于学习型，见 3.4）。

### 3.3 PanDerm 基础模型接入（`panderm_integration/`，网络就绪版）

- `model.py`：加载 PanDerm ViT（base/large），提取 CLS / patch 特征。
- `linear_probe.py`：冻结 ViT 抽特征 → 患者级 CV 线性探测（疾病 4 类 / 病灶类型 15 类）。
- `detector_backbone.py`：ViT patch 特征 → torchvision FasterRCNN/FCOS 检测头。
- 均已用 `--dummy` 假编码器验证流水线可跑；真实权重需网络 + `timm`。

### 3.4 病灶签名 → 病种（可解释路线核心实验）

用 GT 病灶标注构建"病灶签名"（形态直方图 + 总病灶数），患者级 5-fold CV：

| 方案 | 3 类 Macro-F1 |
|---|---|
| 规则本体（零训练） | 0.43 |
| 学习型·形态签名 | **0.85** |
| 学习型·形态 + 颜色 | **0.88** |
| 融合（签名 + 规则分数拼入 LR） | 略涨/持平 |

- **StandardScaler 必须加**（否则形态签名只有 0.79）。
- 病灶可解释路线（0.88）与整图黑箱 CNN（~0.91）差距收敛到 **~3pp**。

### 3.5 颜色特征做细（消融）

| 特征组合 | 3 类 Macro-F1 |
|---|---|
| 基础（形态 + 总数） | 0.849 |
| + **红占比** | 0.880 |
| + **棕褐占比** | **0.886** |
| + 红 + 棕褐（2 维） | **0.882**（最优，最简洁可解释） |
| + 语义占比（红/棕褐/肤色/深褐 4 维） | 0.878 |
| + 肤色 / 深褐占比 | 0.846（无用/噪音） |
| + RGB / HSV | 与语义占比高度冗余 |

**结论**：真正有区分度的是两根颜色轴——**棕褐（色素沉着，区分慢性湿疹 vs 急性荨麻疹/类天疱疹）** 与 **红（炎症/红斑）**。纹理、形状、RGB/HSV 均为冗余或噪音。病灶路线边际增益已到顶，剩余 ~3pp 是整图级信息（分布/对称性/皮肤底色/空间关系）。

### 3.6 混淆对攻坚（方向修正）

- **BP vs 荨麻疹不困难**：二分类 F1 0.98（连 8 例"无大疱"BP 也全判对，因它们仍有水疱/鳞屑/痂等继发信号）。
- **真正的困难对是 湿疹 ↔ 荨麻疹**（4 类混淆矩阵 23 例互混）：二分类形态 F1 0.82 → 形态+红棕褐 F1 **0.89**。
- 主要判别信号：**鳞屑（湿疹 6.5 vs 荨麻疹 0.2，风团无鳞屑）** + 颜色。

### 3.7 数据质量核查（重要发现）

**目录标签本身很脏**（从文件名提取诊断关键词）：

| 目录 | 实际构成 |
|---|---|
| "荨麻疹"（89） | **丘疹性荨麻疹（虫咬皮炎）60 张（67%）**、明确荨麻疹仅 5 张 |
| "湿疹"（200） | 明确"湿疹"仅 8 张（4%）、"皮炎" 88、其他 96 |

- "丘疹性荨麻疹"（papular urticaria）是虫咬皮炎，有水疱/糜烂/鳞屑，与真荨麻疹（风团）病灶形态相反——**这是"荨麻疹 vs 湿疹"混淆的根因**。
- 建议：按文件名细粒度诊断重贴标签（方案 A，代价最小）。

### 3.8 Derm1M 概念瓶颈 + 本体树（`concept_ontology.py` / `map_lesions.py`）

绕开脏目录标签，用 Derm1M 标准本体做分类框架：

```
病灶特征(15类皮损+颜色) ──①──> Derm1M 临床概念 ──②──> ontology tree 层级诊断
```

- 交叉表（目录标签 vs 本体分类，227 患者）**一致率仅 ~51.5%**。
- 荨麻疹目录 47 例被本体重归类为"湿疹性皮炎"（正是丘疹性荨麻疹）；湿疹目录 18 例被归为荨麻疹。
- 本体一级大类分布：炎症性 171、自身免疫性大疱病 56。
- **纯标签映射入口 `map_lesions.py`**：只读 LabelMe 形态标签（忽略文件名/目录/颜色），
  支持 `--labels` / `--json` / `--dir` 三种输入；`--color` 开关读图算红/棕褐占比，
  纳入 `erythema` / `brown(hyperpigmentation)` 颜色概念。
  验证：接触性皮炎目录 7 张，加颜色后 2 张"证据不足"→"接触性皮炎"（颜色补足弱标签证据）；
  颜色是辅助信号，不翻转形态强信号（荨麻疹目录 47→湿疹 不变）。

### 3.9 DermLIP 零样本概念标注 + 官方 ontology（网络就绪版）

- `dermlip.py`：DermLIP 零样本概念标注器（严格对齐官方 CLIP 式机制）。
- `ontology_loader.py`：官方 ontology.json 下载 + 自适应解析。
- 均需网络/权重就绪；不依赖网络的部分已验证通过。

### 3.10 unlabeled 图片映射到本体树（`similarity_propagate.py`）

- **特征空间距离法**：整图 CNN 特征（`disease_cls_best.pth` 的 ConvNeXt-tiny，768 维）
  → labeled/unlabeled 余弦最近邻 → unlabeled 继承 ontology 节点。
- 623 张 unlabeled 全部映射：湿疹 279、类天疱疹 168、荨麻疹 160、接触性皮炎 9、证据不足 7。
- 按目录（粗参考）验证，**再次独立印证脏标签**：类天疱疹 82%、湿疹 60%、荨麻疹仅 38%
  与目录一致（荨麻疹目录 64 张漂到湿疹 = 丘疹性荨麻疹）。
- 特征已缓存（`cache/sim_features.npz`），映射输出 CSV（`outputs/unlabeled_ontology.csv`）。

### 3.11 形态 embedding 学习 + 检测→嵌入→判类（`morphology_embedding.py` / `lesion_detector.py` / `predict_lesions.py`）

从"病灶签名"升级为"病灶形态 embedding 空间"，实现端到端判类：

```
病灶定位检测头(FasterRCNN 二值) ──锚框──> 裁剪区域 ──形态encoder(ResNet50→2048维)──>
  与参考 15 类 embedding 余弦 kNN 对比 ──> 判断皮损类别(可解释，输出类别+置信度)
```

- **形态 embedding 学习**：从 4388 个病灶 crop 学习 15 类皮损形态的 ResNet50 特征表示。
  数据现实：**nodule 零样本（仅 14 类）**、长尾（papule 892 / pustule 2 / scar 9）。
- **病灶定位检测头**：FasterRCNN **二值检测**（num_classes=2，只标锚框不判类），
  把「检测」与「分类」解耦，绕开检测 checkpoint 类别数漂移（8 vs 15 类）问题。
- **端到端判类 pipeline**：检测 → 裁剪 → 嵌入 → kNN 判类，输出每框的皮损类别 + 置信度
  + 可视化（框内标注类别）。
- 均需 GPU 训练；`run_gpu.sh` 提供三步一键流程（检测头训练 + embedding 学习 + 推理）。
- 本机内存不足（8GB 总 / 0.5GB 可用）无法训练，已做内存优化（crop memmap + linear probe）
  并转 GPU 机器跑。

---

## 4. 核心发现汇总

1. **病灶级可解释诊断有效**：形态签名 0.85 → +颜色 0.88，逼近整图 CNN（0.91），差距仅 ~3pp，且每个特征有临床含义。
2. **最优颜色特征是"红占比 + 棕褐占比"**（2 维语义色），对应"炎症 vs 色素沉着"两根临床轴；纹理/形状/HSV 冗余。
3. **BP vs 荨麻疹不混淆**（大疱/水疱信号太强），**真正的难点是湿疹 vs 荨麻疹**（靠鳞屑 + 颜色）。
4. **目录标签严重脏乱**：荨麻疹目录 67% 是丘疹性荨麻疹，湿疹目录明确湿疹仅 4%；本体分类与目录标签一致率仅 ~51.5%。
5. **Derm1M 概念瓶颈 + 本体树**能绕过脏标签，给出标准化层级诊断。

---

## 5. 现实约束

- **无 CUDA**（torch 2.13.0+cpu），只能 CPU 推理 / 轻量训练（或走 HPC）。
- **HuggingFace / Google Drive 连接超时**：Derm1M `ontology.json`、DermLIP 权重、PanDerm 权重均无法下载。
- **检测 checkpoint 类别数漂移**：旧 8 类 vs 当前 15 类，需重训检测器。
- 终端中文输出需 `PYTHONIOENCODING=utf-8`。

---

## 6. 下一步方向建议（按优先级）

1. **数据清洗（方案 A）**：按文件名关键词重贴标签（丘疹性荨麻疹从荨麻疹拆出等），量化清洗前后 F1 提升。
2. **网络就绪后**：跑 `panderm_integration` linear probe（PanDerm 少样本验证）+ `dermlip.py` 零样本概念标注 + 官方 ontology.json 替换重建树。
3. **可解释性论文化**：把"病灶签名（形态+红棕褐）+ 概念瓶颈 + 本体树 + 混淆对分析"整理成一个方法贡献。
4. **补全本体树节点**：给丘疹性荨麻疹、脂溢性皮炎等加专属节点。

---

## 7. 代码资产清单

| 模块 | 功能 | 状态 |
|---|---|---|
| `derm1m_diagnosis/ontology.py` | 15 类皮损 + 4 病种本体 | ✅ |
| `derm1m_diagnosis/diagnose.py` | 规则推理引擎（可解释） | ✅ |
| `derm1m_diagnosis/cli.py` | 命令行入口 | ✅ |
| `derm1m_diagnosis/lesion_signature.py` | 病灶签名 → 病种（规则/学习/融合/颜色消融） | ✅ |
| `derm1m_diagnosis/concept_ontology.py` | Derm1M 概念瓶颈 + 本体树分类 | ✅ |
| `derm1m_diagnosis/map_lesions.py` | 纯病灶标签 → ontology 映射（含 --color） | ✅ |
| `derm1m_diagnosis/similarity_propagate.py` | unlabeled → ontology（特征距离传播） | ✅ |
| `derm1m_diagnosis/dermlip.py` | DermLIP 零样本概念标注 | ⏳ 等权重 |
| `derm1m_diagnosis/ontology_loader.py` | 官方 ontology.json 下载解析 | ⏳ 等网络 |
| `derm1m_diagnosis/morphology_embedding.py` | 15 类形态 embedding 学习 | ⏳ 等 GPU |
| `derm1m_diagnosis/lesion_detector.py` | 病灶定位检测头（二值） | ⏳ 等 GPU |
| `derm1m_diagnosis/predict_lesions.py` | 检测→嵌入→判类端到端 | ⏳ 等 GPU |
| `derm1m_diagnosis/run_gpu_experiment.py` | GPU 实验脚本（训练+分析+可视化） | ⏳ 等 GPU |
| `run_gpu.sh` | GPU 三步一键流程 | ⏳ 等 GPU |
| `panderm_integration/` | PanDerm ViT linear probe + 检测骨干 | ⏳ 等权重 |
| `dermatology_detection/` `dermatology_classifier/` | 检测 + 整图分类（已有） | ⚠️ 检测需重训 |

---

*本小结对应的关键非显而易见事实已同步写入项目 memory（见 `~/.claude/projects/.../memory/MEMORY.md`）。*
