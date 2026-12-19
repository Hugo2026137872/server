# Projeto Grupo — Docker Compose Deployment Guide

7-service stack: **`caddy`** (TLS reverse proxy, `:80/:443/:8000`), **`duckdns`** (DDNS), **`api`** (stateless FastAPI, user `app`), **`db`** (`postgres:16-alpine`, `pgdata`), **`ocr`** (GPU Keras elastic pool `1–6` subprocesses), **`ocr-fallback`** (GPU Qwen LoRA in isolated `qwen_worker.py` subprocess with full VRAM release on `/unload`), and **`adminer`** (local DB UI on `127.0.0.1:8080`). Model weights are mounted as read-only volumes; `db`, `ocr`, and `ocr-fallback` stay isolated on the private `backend` network.

---

## Quick Start (Automated Installer)

### Ubuntu / Debian Linux (NVIDIA GPU)
```bash
chmod +x install_linux.sh
sudo ./install_linux.sh --model-path /opt/model-hme100k
```
Flags: `--backend qwen|keras`, `--offline 0|1`, `--no-start`.

### Windows 10/11 (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File .\install_windows.ps1
```
Flags: `-ModelRepoPath "C:/path/to/model-hme100k"`, `-Backend qwen|keras`, `-OpenFirewall` (Admin), `-SkipStart`.

---

## Pull Prebuilt Images from Docker Hub

Prebuilt `api` and `ocr` images are referenced via `DOCKER_REPO` (`hugo2026137872/projeto_grupo:api` / `:ocr`):

```bash
docker compose pull
docker compose up -d
```

Rebuild & push:
```bash
docker compose build api
docker compose push api
```

---

## Manual Setup — Ubuntu / Debian Linux

1. **NVIDIA Driver:**
   ```bash
   sudo apt-get update && sudo apt-get upgrade -y
   sudo apt-get install -y ubuntu-drivers-common ca-certificates curl gnupg git
   sudo ubuntu-drivers install
   sudo reboot
   ```
   Verify with `nvidia-smi`.

2. **Docker Engine & Compose:**
   ```bash
   sudo install -m 0755 -d /etc/apt/keyrings
   curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
   sudo chmod a+r /etc/apt/keyrings/docker.gpg
   echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
   sudo apt-get update
   sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
   sudo systemctl enable --now docker
   sudo usermod -aG docker "$USER"
   newgrp docker
   ```

3. **NVIDIA Container Toolkit:**
   ```bash
   curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
   curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
   ```

4. **Place Files & Weights:**
   - `server/` (`main.py`, `Dockerfile`, `docker-compose.yml`, `caddy/Caddyfile`, `requirements.txt`, `.env.example`)
   - `model-hme100k/` (`ocr_service/`, `augmentations.py`, `model.py`, `predict.py`, `qwen_lora/eval_qwen.py`, plus `checkpoints/best.keras`, `checkpoints/vocabulary.json`, `qwen_lora/checkpoints/best_lora/`, and optionally `data/hf_cache/`)

5. **Configure `.env`:**
   ```bash
   cp .env.example .env
   nano .env
   ```
   Key values:
   - `MODEL_REPO_PATH=/opt/model-hme100k`
   - `OCR_BACKEND=keras`, `KERAS_MIN_WORKERS=1`, `KERAS_MAX_WORKERS=4`, `KERAS_IDLE_TIMEOUT_S=120`, `OCR_MAX_CONCURRENCY=6`
   - `OCR_FALLBACK_BACKEND=qwen`, `OCR_FALLBACK_CONCURRENCY=1`
   - `HF_HUB_OFFLINE=0` until `Qwen/Qwen2.5-VL-3B-Instruct` is cached, then `1`
   - `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `JWT_SECRET`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`

6. **Firewall & Start:**
   ```bash
   sudo ufw allow 8000/tcp
   docker compose up --build -d
   ```

---

## Manual Setup — Windows 10/11

1. Install the latest NVIDIA driver and verify `nvidia-smi`.
2. Enable WSL2: `wsl --install` (reboot if prompted).
3. Install Docker Desktop with the **WSL2 backend** enabled.
4. Copy `.env.example` to `.env` and set `MODEL_REPO_PATH` with forward slashes (e.g. `MODEL_REPO_PATH=C:/Users/<your-user>/Downloads/model-hme100k`).
5. Optional LAN firewall rule (Admin PowerShell):
   ```powershell
   New-NetFirewallRule -DisplayName "ProjetoGrupo-API-8000" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
   ```
6. Start:
   ```powershell
   docker compose up --build -d
   ```

---

## Verification & Operations

### Health Checks
```bash
docker compose ps
curl http://localhost:8000/health
curl http://localhost:8000/ocr/health
```

### Public HTTPS (DuckDNS + Caddy)
1. Create a subdomain at `https://www.duckdns.org` and set `DUCKDNS_SUBDOMAIN`, `DUCKDNS_TOKEN`, `DUCKDNS_DOMAIN`, and `TZ=Europe/Lisbon` in `.env`.
2. Forward **TCP `80` and `443`** on your router and allow them in your firewall.
3. Run:
   ```bash
   docker compose up -d --remove-orphans
   curl https://<your-subdomain>.duckdns.org/health
   ```

### Admin & Database UI
- **Admin Dashboard:** `http://localhost:8000/admin` (or HTTPS domain) — live tuning of mode (`auto`/`keras`/`qwen`), `beam_size`, `TTA`, and elastic Keras worker limits (`1–6`) without restarting containers.
- **Adminer:** `http://localhost:8080` (`PostgreSQL`, server `db`, credentials from `.env`).

### Test OCR Endpoint
```bash
# Auto mode (Keras fast-path with automatic Qwen fallback)
curl -X POST http://localhost:8000/ocr/recognize \
  -H "Authorization: Bearer <token>" \
  -F "file=@/path/to/equation_photo.jpg"

# Force backend (?mode=auto|keras|qwen)
curl -X POST "http://localhost:8000/ocr/recognize?mode=qwen" \
  -H "Authorization: Bearer <token>" \
  -F "file=@/path/to/equation_photo.jpg"
```

### Defaults / Logs / Stop
To change **startup defaults** (beyond live `/admin` overrides), edit `.env` (`OCR_BACKEND`, `KERAS_MIN_WORKERS`, `KERAS_MAX_WORKERS`, `KERAS_IDLE_TIMEOUT_S`, `OCR_MAX_CONCURRENCY`, `OCR_FALLBACK_BACKEND`) and run:
```bash
docker compose up -d ocr ocr-fallback api
docker compose logs -f caddy duckdns api db ocr ocr-fallback
docker compose down
```

### Connect the Android App
- **Public HTTPS:** `https://<your-subdomain>.duckdns.org`
- **Android Emulator:** `http://10.0.2.2:8000`
- **Physical Phone (LAN):** `http://<SERVER_LOCAL_IP>:8000`
