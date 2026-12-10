#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_REPO_PATH=""
OCR_BACKEND="qwen"
HF_OFFLINE=""
NO_START=0

usage() {
  cat <<EOF
Usage: sudo ./install_linux.sh --model-path /path/to/model-hme100k [options]

Options:
  --model-path PATH   Path to model-hme100k directory (required unless .env already sets it)
  --backend NAME      OCR backend: qwen (default) or keras
  --offline 0|1       HF_HUB_OFFLINE value (auto-detected from data/hf_cache if omitted)
  --no-start          Install dependencies and write .env without running docker compose up
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path)
      MODEL_REPO_PATH="${2:-}"
      shift 2
      ;;
    --backend)
      OCR_BACKEND="${2:-}"
      shift 2
      ;;
    --offline)
      HF_OFFLINE="${2:-}"
      shift 2
      ;;
    --no-start)
      NO_START=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ "$OCR_BACKEND" != "qwen" && "$OCR_BACKEND" != "keras" ]]; then
  echo "Error: --backend must be 'qwen' or 'keras' (got '$OCR_BACKEND')." >&2
  exit 1
fi

if [[ "$EUID" -ne 0 ]]; then
  echo "Please run as root (e.g. sudo ./install_linux.sh ...)." >&2
  exit 1
fi

if ! command -v apt-get >/dev/null 2>&1; then
  echo "Error: This script supports Ubuntu/Debian (apt-get)." >&2
  exit 1
fi

. /etc/os-release
DISTRO_ID="${ID:-ubuntu}"
CODENAME="${VERSION_CODENAME:-}"

echo "[1/6] Installing base system packages..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y ca-certificates curl gnupg lsb-release git openssl

echo "[2/6] Checking NVIDIA GPU driver..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA driver not detected. Installing recommended driver..."
  if [[ "$DISTRO_ID" == "ubuntu" ]]; then
    apt-get install -y ubuntu-drivers-common
    ubuntu-drivers install
    echo ""
    echo "================================================================"
    echo "NVIDIA driver installed. Reboot now, then re-run this script:"
    echo "  sudo reboot"
    echo "================================================================"
    exit 0
  else
    echo "Please install the NVIDIA driver for $DISTRO_ID, reboot, and re-run this script." >&2
    exit 1
  fi
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

echo "[3/6] Installing Docker Engine & Docker Compose plugin..."
if ! command -v docker >/dev/null 2>&1; then
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL "https://download.docker.com/linux/${DISTRO_ID}/gpg" | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
  chmod a+r /etc/apt/keyrings/docker.gpg
  echo \
    "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/${DISTRO_ID} \
    ${CODENAME} stable" > /etc/apt/sources.list.d/docker.list
  apt-get update -y
  apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
systemctl enable --now docker

if [[ -n "${SUDO_USER:-}" ]]; then
  usermod -aG docker "$SUDO_USER" || true
fi

echo "[4/6] Installing NVIDIA Container Toolkit..."
if ! command -v nvidia-ctk >/dev/null 2>&1; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
    gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -y
  apt-get install -y nvidia-container-toolkit
fi
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

echo "[5/6] Verifying GPU passthrough inside Docker..."
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi

echo "[6/6] Configuring .env and firewall..."
cd "$SCRIPT_DIR"

if [[ ! -f .env ]]; then
  cp .env.example .env
fi

if [[ -z "$MODEL_REPO_PATH" ]]; then
  MODEL_REPO_PATH="$(grep -E '^MODEL_REPO_PATH=' .env | head -n1 | cut -d= -f2- || true)"
fi

if [[ -z "$MODEL_REPO_PATH" || ! -d "$MODEL_REPO_PATH" ]]; then
  echo "Error: MODEL_REPO_PATH ('$MODEL_REPO_PATH') does not exist. Pass --model-path /path/to/model-hme100k." >&2
  exit 1
fi

MODEL_REPO_PATH="$(cd "$MODEL_REPO_PATH" && pwd)"

if [[ -z "$HF_OFFLINE" ]]; then
  if [[ -d "$MODEL_REPO_PATH/data/hf_cache/hub" ]] && [[ -n "$(ls -A "$MODEL_REPO_PATH/data/hf_cache/hub" 2>/dev/null || true)" ]]; then
    HF_OFFLINE="1"
  else
    HF_OFFLINE="0"
  fi
fi

set_env_var() {
  local key="$1"
  local val="$2"
  if grep -qE "^${key}=" .env; then
    sed -i "s|^${key}=.*|${key}=${val}|" .env
  else
    echo "${key}=${val}" >> .env
  fi
}

set_env_var "MODEL_REPO_PATH" "$MODEL_REPO_PATH"
set_env_var "OCR_BACKEND" "$OCR_BACKEND"
set_env_var "HF_HUB_OFFLINE" "$HF_OFFLINE"

CURRENT_JWT="$(grep -E '^JWT_SECRET=' .env | head -n1 | cut -d= -f2- || true)"
if [[ -z "$CURRENT_JWT" || "$CURRENT_JWT" == "change-this-secret-in-production-projeto-grupo" ]]; then
  set_env_var "JWT_SECRET" "$(openssl rand -hex 32)"
fi

if command -v ufw >/dev/null 2>&1 && ufw status | grep -q "Status: active"; then
  ufw allow 8000/tcp || true
fi

if [[ "$NO_START" -eq 1 ]]; then
  echo "Setup complete (--no-start). Run: docker compose up --build -d"
  exit 0
fi

echo "Building and starting Docker Compose stack..."
docker compose up --build -d

echo ""
echo "================================================================"
echo "Stack started! Check status and health:"
echo "  docker compose ps"
echo "  curl http://localhost:8000/health"
echo "  curl http://localhost:8000/ocr/health"
echo "================================================================"
