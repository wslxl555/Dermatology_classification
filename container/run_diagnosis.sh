#!/usr/bin/env bash
# =============================================================================
# GPU 机器上运行：病灶检测头训练 → 形态 embedding 学习 → 端到端判类推理
#
# 本脚本是 Docker 启动器：在 Docker 服务器上启动容器，容器内调用项目根目录的
# run_gpu.sh（--skip-install，因为镜像已装好 torch/cv2/sklearn 等依赖）。
#
# 需要上传到 GPU 服务器的内容（保持目录结构）：
#   - labeled/                                    病灶标注图片（LabelMe JSON + 图片）
#   - dermatology_detection/data/label_mapping.py （解析 14 类标签用）
#   - derm1m_diagnosis/  （morphology_embedding.py / run_gpu_experiment.py /
#                          lesion_detector.py / predict_lesions.py）
#   - run_gpu.sh（项目根目录，容器内实际执行的三步流程）
#   - 本脚本 container/run_diagnosis.sh
#
# 用法（在 Docker 服务器上）：
#   bash container/run_diagnosis.sh
#
# 容器内 run_gpu.sh 三步：
#   [1] 病灶定位检测头训练      -> outputs/lesion_detector.pth
#   [2] 14 类形态 embedding 学习 -> morph_embedder_gpu.pth / morph_embeddings_gpu.npz
#   [3] 端到端推理（检测→裁剪→嵌入→判类，需测试图）
# =============================================================================
set -e

IMAGE=dermatology_env:latest
# ★ 改成 Docker 服务器上项目目录的实际路径（训练时要挂载进容器）
PROJECT_DIR=/root/wslxl555/Dermatology_classification

echo ""
echo "=== 启动容器，运行 run_gpu.sh 三步流程 ==="
docker run --gpus all --shm-size=8g -d --name train04 \
    -v "$PROJECT_DIR":/workspace \
    -v /root/.cache/torch/hub/checkpoints:/root/.cache/torch/hub/checkpoints \
    "$IMAGE" \
    bash -lc "command -v python >/dev/null 2>&1 || ln -s /usr/bin/python3 /usr/bin/python; \
              cd /workspace && \
              bash run_gpu.sh --predict /labeled/predict --skip-install"

echo ""
echo "=== 结果 ==="
echo "产物在 derm1m_diagnosis/outputs/ 下："
echo "  lesion_detector.pth        病灶定位检测头"
echo "  morph_embedder_gpu.pth     形态 encoder（crop→2048 维）"
echo "  morph_embeddings_gpu.npz   14 类参考 embedding"
echo "  morph_tsne.png / morph_report.txt"
echo "  predictions/               端到端推理可视化"
echo ""
echo "查看训练日志："
echo "  docker logs -f train04"
echo ""
echo "提示：显存不足（OOM）时，编辑 run_gpu.sh 调小 batch_size。"
