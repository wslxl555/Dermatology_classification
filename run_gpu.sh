#!/usr/bin/env bash
# =============================================================================
# GPU 机器上运行：病灶检测头训练 → 形态 embedding 学习 → 端到端判类推理
#
# 需要上传到 GPU 机器的内容（保持目录结构）：
#   - labeled/                                  病灶标注图片（LabelMe JSON + 图片）
#   - dermatology_detection/data/label_mapping.py （解析 14 类标签用）
#   - derm1m_diagnosis/  （morphology_embedding.py / run_gpu_experiment.py /
#                          lesion_detector.py / predict_lesions.py）
#   - 本脚本 run_gpu.sh
#
# 三步流程：
#   [1] 训练病灶定位检测头（二值检测，只标锚框）      -> outputs/lesion_detector.pth
#   [2] 学习 14 类皮损形态 embedding（微调 ResNet50）  -> morph_embedder_gpu.pth / morph_embeddings_gpu.npz
#   [3] 端到端推理：检测→裁剪→嵌入→判类（需测试图）
#
# 用法：
#   bash run_gpu.sh                          # 完整跑 [1]+[2]（含依赖安装）
#   bash run_gpu.sh --skip-install           # 跳过依赖安装（容器环境已装好）
#   bash run_gpu.sh --predict /path/img.jpg  # 只跑 [3] 推理（前两步产物已存在）
# =============================================================================
set -e

# 容器内（依赖已装好）用 --skip-install 跳过安装；standalone GPU 机器默认安装
#if [ "${1:-}" = "--skip-install" ]; then
#  shift
#  echo "=== [0/3] 跳过依赖安装（环境已装好）==="
#else
#  echo "=== [0/3] 安装依赖 ==="
  # 根据 CUDA 版本二选一：cu118 / cu121
#  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
#  pip install opencv-python scikit-learn matplotlib numpy
#fi

cd "$(dirname "$0")"

echo ""
echo "=== [1/3] 训练病灶定位检测头 ==="
python derm1m_diagnosis/lesion_detector.py --epochs 20 --batch_size 4

echo ""
echo "=== [2/3] 学习 14 类皮损形态 embedding ==="
python derm1m_diagnosis/run_gpu_experiment.py --epochs 20 --batch_size 64

echo ""
echo "=== [3/3] 端到端推理（检测→裁剪→嵌入→判类）==="
if [ "$1" = "--predict" ]; then
  shift
  python derm1m_diagnosis/predict_lesions.py --dir /labeled/predict/
else
  echo "跳过推理（未提供 --predict <图>）。手动运行："
  echo "  python derm1m_diagnosis/predict_lesions.py --image /path/to/test.jpg"
  echo "  python derm1m_diagnosis/predict_lesions.py --dir /path/to/images/ --out-json res.json"
fi

echo ""
echo "=== 完成 ==="
echo "产物在 derm1m_diagnosis/outputs/ 下："
echo "  lesion_detector.pth        病灶定位检测头"
echo "  morph_embedder_gpu.pth     形态 encoder（crop→2048 维）"
echo "  morph_embeddings_gpu.npz   14 类参考 embedding"
echo "  morph_tsne.png / morph_report.txt"
echo "  predictions/               端到端推理可视化"
echo ""
echo "提示：显存不足（OOM）时调小 batch_size（检测头默认 4，encoder 默认 64）。"
