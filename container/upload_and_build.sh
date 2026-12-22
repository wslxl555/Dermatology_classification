#!/usr/bin/env bash
# =============================================================================
# 上传依赖环境到 Docker GPU 服务器 → 在服务器上构建镜像 → 验证 torch/CUDA
#
# 在【本地 Windows Git Bash 或 MobaXterm 终端】运行：
#   bash upload_and_build.sh
#
# 为什么是"重新构建"而不是"上传现成镜像"？
#   container/dermatology_env.tar.gz 已确认被截断（750 MiB，gzip EOF），且缺
#   manifest/index 元数据，docker load 还原不了。Dockerfile.pip 是自包含的
#   pip 声明式构建，不依赖任何现成环境，在服务器上直接 build 最稳。
#
# 前提：目标服务器能联网（拉 nvidia/cuda 基底 + pip 装包），已装好
#       NVIDIA 驱动 + nvidia-container-toolkit。
# =============================================================================
set -euo pipefail

# ===== ★ 按实际改这几行 =====
SERVER="root@183.220.37.151"                                   # Docker GPU 服务器，例 root@183.220.37.151
SSH_PORT="22"                                                  # SSH 端口
REMOTE_DIR="/root/wslxl555/Dermatology_classification/container"  # 服务器上的 container 目录
IMAGE="dermatology_env:latest"
# ============================

# 本地要上传的文件（脚本所在目录）
LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_FILES=(Dockerfile.pip requirements.txt)

# 端口参数（22 就不加 -P，避免老版本 ssh 报错）
PORT_ARG=()
if [ "${SSH_PORT}" != "22" ]; then PORT_ARG=(-P "${SSH_PORT}"); fi

echo "=============================================="
echo " 目标服务器: ${SERVER}"
echo " 远程目录:   ${REMOTE_DIR}"
echo " 镜像名:     ${IMAGE}"
echo "=============================================="

# ---- 0) 预检：提示本地镜像包已损坏（不影响本次构建，仅告知）----
if [ -f "${LOCAL_DIR}/dermatology_env.tar.gz" ]; then
  echo
  echo "[提示] 检测到本地 dermatology_env.tar.gz。注意：该文件此前已确认被截断，"
  echo "       本次不再上传它，改为在服务器上重新 build。"
fi

# ---- 1) 上传构建配方 ----
echo
echo ">>> [1/3] 上传 Dockerfile.pip + requirements.txt ..."
ssh "${PORT_ARG[@]}" "${SERVER}" "mkdir -p ${REMOTE_DIR}"
for f in "${BUILD_FILES[@]}"; do
  scp "${PORT_ARG[@]}" "${LOCAL_DIR}/${f}" "${SERVER}:${REMOTE_DIR}/"
done

# ---- 2) 服务器上构建镜像 ----
echo
echo ">>> [2/3] 服务器上 docker build（首次约 10~30 分钟，视网速）..."
ssh "${PORT_ARG[@]}" "${SERVER}" "cd ${REMOTE_DIR} && docker build -f Dockerfile.pip -t ${IMAGE} ."

# ---- 3) 验证环境 ----
echo
echo ">>> [3/3] 验证 torch / torchvision / CUDA ..."
ssh "${PORT_ARG[@]}" "${SERVER}" \
  "docker run --rm --gpus all ${IMAGE} bash -lc 'python3 -c \"import torch, torchvision; print(\\\"torch\\\", torch.__version__, \\\"torchvision\\\", torchvision.__version__, \\\"cuda\\\", torch.cuda.is_available())\"'"

echo
echo "=============================================="
echo " 完成。镜像已就绪：${IMAGE}"
echo " 后续跑训练参考 container/run_classifier.sh / run_detection.sh / run_diagnosis.sh"
echo "=============================================="
