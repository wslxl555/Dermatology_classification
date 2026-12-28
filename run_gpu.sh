#!/usr/bin/env bash
# =============================================================================
# GPU 机器上运行：病灶检测头训练 → 形态 embedding 学习 → 深度病灶分类 → 端到端判类
#
# 需要上传到 GPU 机器的内容（保持目录结构）：
#   - labeled/                                  病灶标注图片（LabelMe JSON + 图片）
#   - dermatology_detection/                    皮肤病预训练检测器模块
#       （config.py / data/label_mapping.py / models/ 等）
#   - dermatology_detection/outputs/checkpoints/best.pth    ★ 皮肤病预训练检测器权重
#   - derm1m_diagnosis/  （morphology_embedding.py / run_gpu_experiment.py /
#                          lesion_detector.py / lesion_detector_multiclass.py /
#                          lesion_classifier.py / predict_lesions.py）
#   - 本脚本 run_gpu.sh
#
# 主路线（检测定位 + 深度分类器判类）：
#   [1] 训练病灶定位检测头（默认 COCO 预训练 Faster R-CNN；--detector fcos 切回 FCOS）
#       -> outputs/lesion_detector_rcnn.pth 或 outputs/lesion_detector.pth
#   [2] 学习 14 类皮损形态 embedding（微调 ResNet50） -> morph_embedder_gpu.pth / morph_embeddings_gpu.npz
#   [3] 深度病灶分类器（ResNet50+深头，class-balanced） -> outputs/lesion_classifier.pth
#       （输出分频率类病灶名 F1）
#   [4] 端到端推理：检测→裁剪→判类（默认深度分类器，需测试图）
#
# 对比路线（14 类检测头直接判类，病灶名+数量评估）：
#   [对比] 训练 14 类检测头 -> outputs/lesion_detector_multiclass.pth
#
# 用法：
#   bash run_gpu.sh                          # 主路线 [1]+[2]+[3]+[4]，默认 RCNN 检测头
#   bash run_gpu.sh --detector fcos          # 用 FCOS 检测头（含计数回归）
#   bash run_gpu.sh --compare                # 主路线 + 对比路线（14 类检测头）
#   bash run_gpu.sh --predict /path/img.jpg  # 只跑 [4] 推理（前几步产物已存在）
# =============================================================================
set -e

# 解析参数：--compare / --predict [图] / --detector rcnn|fcos / --skip-install
COMPARE=0
PREDICT=0
PREDICT_PATH=""
DETECTOR="rcnn"
SKIP_INSTALL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --compare)
      COMPARE=1
      shift
      ;;
    --skip-install)
      SKIP_INSTALL=1
      shift
      ;;
    --detector)
      DETECTOR="$2"
      shift 2
      ;;
    --predict)
      PREDICT=1
      shift
      # 下一个非选项参数作为输入图片
      if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then
        PREDICT_PATH="$1"
        shift
      fi
      ;;
    *)
      echo "未知参数: $1" >&2
      echo "用法: bash run_gpu.sh [--compare] [--predict /path/img.jpg] [--detector rcnn|fcos] [--skip-install]" >&2
      exit 2
      ;;
  esac
done

cd "$(dirname "$0")"

# 检测头 checkpoint（rcnn 或 fcos）
if [ "$DETECTOR" = "rcnn" ]; then
  DET_CKPT="derm1m_diagnosis/outputs/lesion_detector_rcnn.pth"
else
  DET_CKPT="derm1m_diagnosis/outputs/lesion_detector.pth"
fi

# 只跑推理模式（--predict）：跳过 [1][2][3] 训练，直接用已有 checkpoint
if [ "$PREDICT" = "1" ]; then
  echo ""
  echo "=== [4/4] 端到端推理（检测→裁剪→判类，默认深度分类器）==="
  if [ -n "$PREDICT_PATH" ]; then
    python derm1m_diagnosis/predict_lesions.py \
      --detector "$DET_CKPT" \
      --classifier derm1m_diagnosis/outputs/lesion_classifier.pth --image "$PREDICT_PATH"
  else
    python derm1m_diagnosis/predict_lesions.py \
      --detector "$DET_CKPT" \
      --classifier derm1m_diagnosis/outputs/lesion_classifier.pth --dir labeled/predict/
  fi
  echo ""
  echo "=== 完成 ==="
  echo "可视化输出在 derm1m_diagnosis/outputs/predictions/"
  exit 0
fi

if [ "$DETECTOR" = "rcnn" ]; then
  echo ""
  echo "=== [1/4] 训练病灶定位检测头（COCO 预训练 Faster R-CNN，二值）==="
  python derm1m_diagnosis/lesion_detector_rcnn.py --epochs 15 --batch_size 4
else
  echo ""
  echo "=== [1/4] 训练病灶定位检测头（FCOS + 计数回归头，皮肤病预训练）==="
  python derm1m_diagnosis/lesion_detector.py --epochs 25 --batch_size 4 \
    --pretrained dermatology_detection/outputs/checkpoints/best.pth
fi

echo ""
echo "=== [2/4] 学习 14 类皮损形态 embedding（微调 ResNet50）==="
python derm1m_diagnosis/run_gpu_experiment.py --epochs 50 --batch_size 64

echo ""
echo "=== [3/4] 深度病灶分类器（ResNet50 深头 + class-balanced）==="
python derm1m_diagnosis/lesion_classifier.py --epochs 30 --batch_size 64

if [ "$COMPARE" = "1" ]; then
  echo ""
  echo "=== [对比] 训练 14 类检测头（病灶名+数量评估）==="
  python derm1m_diagnosis/lesion_detector_multiclass.py --epochs 20 --batch_size 4
fi

echo ""
echo "=== [4/4] 端到端推理（检测→裁剪→判类，默认深度分类器）==="
python derm1m_diagnosis/predict_lesions.py --detector "$DET_CKPT" --classifier derm1m_diagnosis/outputs/lesion_classifier.pth --dir labeled/predict/
echo "推理（提供 --predict <图>）。手动运行："
echo "  python derm1m_diagnosis/predict_lesions.py --classifier derm1m_diagnosis/outputs/lesion_classifier.pth --image /path/test.jpg"
echo "  # 或用 embedding+kNN 判类（不带 --classifier）"

echo ""
echo "=== 完成 ==="
echo "产物在 derm1m_diagnosis/outputs/ 下："
echo "  lesion_detector.pth              病灶定位检测头（FCOS + 计数回归头）"
echo "  lesion_detector_rcnn.pth         病灶定位检测头（COCO 预训练 Faster R-CNN）"
echo "  lesion_detector.pr.png           定位检测 val PR 曲线（F1 最优点已标）"
echo "  morph_embedder_gpu.pth           形态 encoder（crop→2048 维）"
echo "  morph_embeddings_gpu.npz         14 类参考 embedding"
echo "  lesion_classifier.pth            深度病灶分类器（判类依据）"
echo "  morph_tsne.png / morph_report.txt"
if [ "$COMPARE" = "1" ]; then
  echo "  lesion_detector_multiclass.pth   14 类检测头（对比路线）"
fi
echo "  predictions/                     端到端推理可视化"
echo ""
echo "提示："
echo "  - 定位头训练日志里会同时打印 rec@0.5/prec@0.5/F1/PR-AUC 与计数 MAE（回归 vs 检测）。"
echo "  - 显存不足（OOM）时调小 batch_size（检测头默认 4，encoder/分类器默认 64）。"
