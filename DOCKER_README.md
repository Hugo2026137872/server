# Projeto Grupo — Docker Compose Deployment Guide

Seven-service Docker setup for the **3D AR Equations API**, **2-Tier Handwritten Math OCR** (parallel Keras fast-path + Qwen fallback), **PostgreSQL** database, **Caddy** reverse proxy (automatic HTTPS), **DuckDNS** dynamic DNS updater, and **Adminer** database admin UI:

- **`caddy`** (`caddy:2-alpine`, ports `${HTTP_PORT:-8000}`, `80`, `443`, `frontend` network) — Reverse proxy and single public entry point handling upload limits (`15MB`), OCR timeouts (`120s`), security headers, and automatic Let's Encrypt HTTPS.
- **`duckdns`** (`lscr.io/linuxserver/duckdns:latest`, `frontend` network) — Periodically updates your `<subdomain>.duckdns.org` DNS record with your current public IP.
- **`api`** (CPU, internal port `8000`, `frontend` + `backend` networks) — Stateless FastAPI webserver (`main.py`, running as non-root `app` user) handling authentication, equation CRUD, and `POST /ocr/recognize` routing (`?mode=auto|keras|qwen`).
- **`db`** (`postgres:16-alpine`, `backend` network) — PostgreSQL database storing users and equations in the persistent `pgdata` volume.
- **`ocr`** (NVIDIA GPU, internal port `8001`, `backend` network) — Primary fast-path OCR service (`ocr_service/main.py` in `model-hme100k`), defaulting to `OCR_BACKEND=keras` with `KERAS_WORKERS=4` parallel workers (`DenseNet121 + Transformer`, ~0.5 GB VRAM each).
- **`ocr-fallback`** (NVIDIA GPU, internal port `8001`, `backend` network) — Fallback OCR service (`OCR_FALLBACK_BACKEND=qwen`, 1 worker `Qwen/Qwen2.5-VL-3B-Instruct` + LoRA) automatically invoked when Keras outputs `<UNK>`, unbalanced braces, empty LaTeX, or low confidence (`mean_prob < 0.82` or `min_prob < 0.30`).
- **`adminer`** (`adminer:4-standalone`, `127.0.0.1:${ADMINER_PORT:-8080}`, `backend` network) — Local web UI for inspecting and administering the PostgreSQL database (`http://localhost:8080`).

Model weights are **mounted as volumes** at runtime instead of being baked into the Docker image, and `db`, `ocr`, and `ocr-fallback` are isolated on the private `backend` network.

---

## Quick Start (Automated Installer)

### Ubuntu / Debian Linux (Empty Server with NVIDIA GPU)
```bash
chmod +x install_linux.sh
sudo ./install_linux.sh --model-path /opt/model-hme100k
```
Optional flags:
- `--backend qwen|keras` (default: `qwen`)
- `--offline 0|1` (auto-detected from `MODEL_REPO_PATH/data/hf_cache` if omitted)
- `--no-start` (install prerequisites and generate `.env` without starting containers)

### Windows 10/11 (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File .\install_windows.ps1
```
Optional flags:
- `-ModelRepoPath "C:/path/to/model-hme100k"`
- `-Backend qwen|keras`
- `-OpenFirewall` (run PowerShell as Administrator to open TCP port `8000` for physical phones on LAN)
- `-SkipStart`

---

## Pull Prebuilt Images from Docker Hub

Prebuilt `api` and `ocr` images are referenced in `docker-compose.yml` via `DOCKER_REPO` (`hugo2026137872/projeto_grupo:api` and `:ocr`). On a machine that already has `MODEL_REPO_PATH` and `.env` configured, you can pull and start without rebuilding the 12 GB OCR image:

```bash
docker compose pull
docker compose up -d
```

To rebuild and push updated `api` / `ocr` images to Docker Hub:
```bash
docker compose build api
docker compose push api
```

---

## Manual Setup from an Empty Ubuntu / Debian Linux OS

### 1. Update System & Install NVIDIA Driver
```bash
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y ubuntu-drivers-common ca-certificates curl gnupg git
sudo ubuntu-drivers install
sudo reboot
```
After rebooting, confirm the GPU is visible:
```bash
nvidia-smi
```

### 2. Install Docker Engine & Docker Compose Plugin
```bash
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
newgrp docker
```

### 3. Install NVIDIA Container Toolkit
```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```
Verify GPU access inside Docker:
```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
```

### 4. Place Project Files & Model Weights
Copy/clone both repositories onto the server:
- `server/` (this folder: `main.py`, `Dockerfile`, `docker-compose.yml`, `caddy/Caddyfile`, `requirements.txt`, `.env.example`)
- `model-hme100k/` (containing `ocr_service/`, `augmentations.py`, `model.py`, `predict.py`, `qwen_lora/eval_qwen.py`, plus your trained checkpoints):
  - For Qwen LoRA: `model-hme100k/qwen_lora/checkpoints/best_lora/` (and optionally `model-hme100k/data/hf_cache/`)
  - For Keras: `model-hme100k/checkpoints/best.keras` and `model-hme100k/checkpoints/vocabulary.json`

### 5. Configure `.env`
```bash
cp .env.example .env
nano .env
```
Set:
- `MODEL_REPO_PATH=/opt/model-hme100k` *(path to `model-hme100k` on the host)*
- `OCR_BACKEND=keras`, `KERAS_WORKERS=4`, `OCR_MAX_CONCURRENCY=4` *(parallel Keras fast-path)*
- `OCR_FALLBACK_BACKEND=qwen`, `OCR_FALLBACK_CONCURRENCY=1` *(Qwen2.5-VL-3B + LoRA fallback)*
- `HF_HUB_OFFLINE=0` *(if `data/hf_cache` does not already contain `Qwen/Qwen2.5-VL-3B-Instruct`; set to `1` once cached)*
- `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`
- `JWT_SECRET=<long-random-secret>`

### 6. Open Firewall Port (if using UFW)
```bash
sudo ufw allow 8000/tcp
```

### 7. Build & Start
```bash
docker compose up --build -d
```

---

## Manual Setup from an Empty Windows 10/11 PC

1. **Install NVIDIA Driver:** Install the latest Game Ready or Studio Driver for your GPU (e.g., RTX 5060 Ti) and verify `nvidia-smi` works in PowerShell.
2. **Enable WSL2:**
   ```powershell
   wsl --install
   ```
   Reboot if prompted.
3. **Install Docker Desktop:** Install [Docker Desktop for Windows](https://www.docker.com/products/docker-desktop/) with the **WSL2 backend** enabled, then launch Docker Desktop and wait until it shows *Engine running*.
4. **Configure `.env`:** Copy `.env.example` to `.env` and ensure `MODEL_REPO_PATH` uses forward slashes (e.g. `MODEL_REPO_PATH=C:/Users/<your-user>/Downloads/model-hme100k`).
5. **Allow Port `8000` in Windows Firewall (for physical Android phones on Wi-Fi):**
   Run PowerShell as Administrator:
   ```powershell
   New-NetFirewallRule -DisplayName "ProjetoGrupo-API-8000" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
   ```
6. **Build & Start:**
   ```powershell
   docker compose up --build -d
   ```

---

## Verification & Common Operations

### Check Container Health
```bash
docker compose ps
curl http://localhost:8000/health
curl http://localhost:8000/ocr/health
```
`GET /health` returns `{"status": "ok", "database": "postgresql"}`.
`GET /ocr/health` returns `"reachable": true`, `"model_loaded": true`, `"device": "cuda"` for the primary `ocr` service, plus a `"fallback"` object with the status of `ocr-fallback`.

### Public HTTPS Access (DuckDNS + Caddy)
1. Create a free subdomain at `https://www.duckdns.org` and copy your account **Token**.
2. Set these values in `.env`:
   ```env
   DUCKDNS_SUBDOMAIN=<your-subdomain>
   DUCKDNS_TOKEN=<your-duckdns-token>
   DUCKDNS_DOMAIN=<your-subdomain>.duckdns.org
   TZ=Europe/Lisbon
   ```
3. Forward **TCP port `80`** and **TCP port `443`** on your router to this PC's local IP, and allow TCP `80` and `443` in your firewall (Windows Firewall or UFW).
4. Start/update the stack and verify HTTPS:
   ```bash
   docker compose up -d --remove-orphans
   curl https://<your-subdomain>.duckdns.org/health
   ```
Caddy will automatically obtain and renew a Let's Encrypt TLS certificate (persisted in the `caddy_data` volume).

### Database Admin UI (Adminer)
Open **`http://localhost:8080`** in your browser (bound to `127.0.0.1` only for security):
- **System:** `PostgreSQL`
- **Server:** `db`
- **Username / Password / Database:** values from `.env` (`projeto_grupo` / `projeto_grupo_secret` / `equations` by default)

### Test OCR Endpoint
```bash
# Auto mode (parallel Keras fast-path with automatic Qwen fallback)
curl -X POST http://localhost:8000/ocr/recognize \
  -F "file=@/path/to/equation_photo.jpg"

# Force a specific backend (?mode=auto|keras|qwen)
curl -X POST "http://localhost:8000/ocr/recognize?mode=qwen" \
  -F "file=@/path/to/equation_photo.jpg"
```

### Tune Workers or Switch Backends
1. Edit `OCR_BACKEND`, `KERAS_WORKERS`, `OCR_MAX_CONCURRENCY`, or `OCR_FALLBACK_BACKEND` in `.env`.
2. Recreate the affected containers:
   ```bash
   docker compose up -d ocr ocr-fallback api
   ```

### View Logs / Stop Stack
```bash
docker compose logs -f caddy duckdns api db ocr ocr-fallback
docker compose down
```

### Connect the Android App
- **Android Emulator:** `http://10.0.2.2:8000`
- **Physical Android Phone (same Wi-Fi/LAN):** `http://<SERVER_LOCAL_IP>:8000`
