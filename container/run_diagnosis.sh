#!/usr/bin/env bash
# =============================================================================
# GPU 机器上运行：学习 15 类皮损形态 embedding（验证脚本）
#
# 需要上传到 GPU 机器的内容（保持目录结构）：
#   - labeled/                        病灶标注图片（LabelMe JSON + 图片）
#   - dermatology_detection/data/label_mapping.py   （用于解析 15 类标签）
#   - derm1m_diagnosis/morphology_embedding.py
#   - derm1m_diagnosis/run_gpu_experiment.py
#   - 本脚本 run_diagnosis.sh
#
# 用法:
#   bash run_diagnosis.sh                        # 默认 20 epoch, batch 64
#   bash run_diagnosis.sh -- --epochs 30 --batch_size 128
#   bash run_diagnosis.sh -- --no-tsne
# =============================================================================
set -e

IMAGE=dermatology_env:latest
# ★ 改成 Docker 服务器上项目目录的实际路径（训练时要挂载进容器）
PROJECT_DIR=/root/wslxl555/Dermatology_classification
#echo "=== [1/3] 安装依赖 ==="
# 根据 CUDA 版本二选一：
#   CUDA 11.8 ->  cu118
#   CUDA 12.1 ->  cu121
#pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
#pip install opencv-python scikit-learn matplotlib numpy -i https://pypi.tuna.tsinghua.edu.cn/simple

#echo ""
#echo "=== [2/3] 检查 CUDA ==="
#python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available(#) else 'CPU')"

echo ""
echo "=== 运行实验 ==="
docker run --gpus all --shm-size=8g -d --name train04 \
    -v "$PROJECT_DIR":/workspace \
    -v /root/.cache/torch/hub/checkpoints:/root/.cache/torch/hub/checkpoints \
    "$IMAGE" \
    bash -lc "command -v python >/dev/null 2>&1 || ln -s /usr/bin/python3 /usr/bin/python; \
              cd /workspace/derm1m_diagnosis && \
              bash run_diagnosis.sh"
echo ""
echo "=== 完成 ==="
echo "产物在 derm1m_diagnosis/outputs/ 下："
echo "  morph_embedder_gpu.pth    编码器权重"
echo "  morph_embeddings_gpu.npz  embedding 矩阵"
echo "  morph_tsne.png            t-SNE 可视化"
echo "  morph_report.txt          指标报告"
echo ""
echo "提示：显存不足（OOM）时，把 batch_size 降到 32 重跑："
echo "  bash run_diagnosis.sh -- --batch_size 32"
