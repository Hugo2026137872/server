# Projeto Grupo — Servidor API (Equações 3D em RA)

API REST em **FastAPI** + **PostgreSQL** (fallback SQLite), **OCR em GPU em 2 níveis** (`Keras` + fallback `Qwen`), **solver numérico de EDPs** (`pde_solver.py`), painel `/admin`, **Caddy** (HTTPS) e **DuckDNS**.

---

## Arquitetura Docker (7 Serviços)

```mermaid
flowchart LR
    Client["Android App / Browser"] -->|":80 / :443 (HTTPS) ou :8000 (HTTP)"| Caddy["caddy (caddy:2-alpine)"]
    DuckDNS["duckdns (DDNS)"] -.->|"Atualiza IP público"| Client
    subgraph frontend["Rede frontend"]
        Caddy
        DuckDNS
    end
    Caddy -->|"reverse_proxy api:8000"| API["api (FastAPI, user app)"]
    subgraph backend["Rede backend (privada)"]
        API -->|"PostgreSQL :5432"| DB["db (postgres:16-alpine)"]
        subgraph gpu["GPU: RTX 5060 Ti 16 GB"]
            OCR["ocr (Keras, pool elástico 1-6w)"]
            OCR_FB["ocr-fallback (Qwen2.5-VL-3B + LoRA)"]
        end
        API -->|"HTTP :8001"| OCR
        API -->|"HTTP :8001 (fallback)"| OCR_FB
        Adminer["adminer (127.0.0.1:8080)"] -->|"PostgreSQL :5432"| DB
    end
```

| Serviço | Rede(s) | Portas | Função |
| :--- | :--- | :--- | :--- |
| **`caddy`** | `frontend` | `8000`, `80`, `443` | Reverse proxy (`15MB` máx.), headers e HTTPS (Let's Encrypt) |
| **`duckdns`** | `frontend` | — | Atualiza o IP público de `<subdomínio>.duckdns.org` |
| **`api`** | `frontend`, `backend` | — *(interno `:8000`)* | Auth, equações, EDPs, `/admin` e router OCR |
| **`db`** | `backend` | — *(interno `:5432`)* | PostgreSQL (`pgdata`: `users`, `equations`, `equation_variables`, `ocr_logs`, `pipeline_telemetry`, `system_config`) |
| **`ocr`** | `backend` | — *(interno `:8001`)* | Keras (`DenseNet121 + Transformer`), pool elástico `1–6` subprocessos |
| **`ocr-fallback`** | `backend` | — *(interno `:8001`)* | Qwen (`Qwen2.5-VL-3B + LoRA`) em subprocesso isolado (`qwen_worker.py`) |
| **`adminer`** | `backend` | `127.0.0.1:8080` | UI local da base de dados |

- **Isolamento:** Apenas `caddy` expõe portas externas; healthchecks em `db`, `ocr`, `ocr-fallback`, `api` e `caddy`; logs `10m × 3`.
- **VRAM dinâmica:** Trocar o modo (`auto` / `keras` / `qwen`) em `/admin` carrega/descarrega os workers libertando 100% da VRAM; ambos executam `torch.cuda.empty_cache()` por inferência.
- **Fallback `auto`:** Encaminha Keras → Qwen se saída vazia, `<UNK>`, `{}` desequilibradas, `mean_prob < 0.82` ou `min_prob < 0.30`.

---

## Instalação e HTTPS

**Docker Compose** (guia completo em [DOCKER_README.md](DOCKER_README.md)):
```powershell
cp .env.example .env
# Preencher MODEL_REPO_PATH, credenciais, JWT_SECRET e DuckDNS
docker compose up --build -d --remove-orphans
```

**Local sem Docker (SQLite):**
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**DuckDNS + HTTPS:** Criar subdomínio em [duckdns.org](https://www.duckdns.org), definir `DUCKDNS_SUBDOMAIN`, `DUCKDNS_TOKEN` e `DUCKDNS_DOMAIN` no `.env`, abrir TCP `80`/`443` no router/firewall e validar com `curl.exe https://<subdomínio>.duckdns.org/health`.

### Variáveis de Ambiente

| Variável | Descrição | Padrão |
| :--- | :--- | :--- |
| `MODEL_REPO_PATH` | Caminho para `model-hme100k` | *(obrigatório no Docker)* |
| `OCR_BACKEND` / `OCR_FALLBACK_BACKEND` | Backends primário / fallback | `keras` / `qwen` |
| `KERAS_MIN_WORKERS` / `KERAS_MAX_WORKERS` | Pool elástico Keras | `1` / `4` |
| `KERAS_IDLE_TIMEOUT_S` | Timeout (s) para descarregar workers extra | `120` |
| `OCR_MAX_CONCURRENCY` / `OCR_FALLBACK_CONCURRENCY` | Concorrência máxima da `api` | `6` / `1` |
| `KERAS_FALLBACK_MEAN_PROB` / `KERAS_FALLBACK_MIN_PROB` | Limiares de fallback Keras → Qwen | `0.82` / `0.30` |
| `HF_HUB_OFFLINE` | `1` cache local HF, `0` download | `1` |
| `OCR_TIMEOUT_SECONDS` | Timeout (s) `api` → `ocr` | `60` |
| `DATABASE_URL` / `EQUATIONS_DB_PATH` | PostgreSQL (Docker) / SQLite (local) | Compose / `equations.db` |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | Credenciais PostgreSQL | `projeto_grupo` / `projeto_grupo_secret` / `equations` |
| `JWT_SECRET` | Segredo JWT e *share tokens* | *(alterar em produção)* |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | Login do painel `/admin` | `admin` / `admin` |
| `CORS_ALLOW_ORIGINS` | Origens CORS (vírgula) | `https://<your-subdomain>.duckdns.org,http://localhost:8000` |
| `DUCKDNS_SUBDOMAIN` / `DUCKDNS_TOKEN` / `DUCKDNS_DOMAIN` | DuckDNS e domínio TLS | *(vazio)* / *(vazio)* / `localhost` |
| `HTTP_PORT` / `ADMINER_PORT` | Portas no host | `8000` / `8080` |

---

## Endpoints

Todas as rotas estão montadas em `/` e `/api`.

| Área | Endpoints | Notas |
| :--- | :--- | :--- |
| **Saúde & OCR** | `GET /health` · `GET /config` · `GET /ocr/health` · `POST /ocr/recognize` | `?mode=auto\|keras\|qwen`, requer `Bearer` |
| **EDPs & Telemetria** | `POST /pde/solve` · `POST /telemetry/pipeline` | HTTP `422` se EDP não suportada; telemetria `60 req/min/IP` |
| **Auth** | `POST /auth/register` · `POST /auth/login` · `GET /auth/me` · `POST /auth/api-key/rotate` | JWT (`Bearer`) + API key (`eqk_...`) |
| **Equações** | `GET/POST /equations` · `GET/PUT/PATCH/DELETE /equations/{id}` · `POST /equations/{id}/share` | `share_token` temporário (1–1440 min) |
| **Variáveis & Web** | `GET/PATCH/PUT /equations/{id}/variables[/{var}]` · `GET /equations/{id}/control` | Também em `/{user}/{eq}/...`; aceita `?token=` ou `X-API-Key` |
| **Admin** | `GET /admin` · `POST /admin/login` · `GET /admin/stats` · `PATCH /admin/config` · `GET /admin/logs/export` · `GET /admin/telemetry/export` · `DELETE /admin/logs` · `DELETE /admin/equations/{id}` | Exportação CSV/JSON e gestão de pool/modelos |

---

## Benchmarks OCR (HME100K — RTX 5060 Ti)

5.000 imagens via `/admin/ocr/test` (1 worker, 0 erros HTTP em 30.000 inferências); tokenização via `vocabulary.json` e *exact match* sem espaços.

| Configuração | ExpRate | ≤1 err | ≤2 err | TokAcc | Média (ms) | P50 (ms) | P95 (ms) | p/s | Fallback |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Keras (`beam=1, TTA=off`) | 70.90% | 85.92% | 91.20% | 96.12% | 321.0 | 283.3 | 617.7 | 3.11 | 0.0% |
| Keras (`beam=6, TTA=off`) | 71.02% | 86.04% | 91.48% | 96.18% | 357.3 | 319.4 | 670.2 | 2.80 | 0.0% |
| **Keras (`beam=6, TTA=on`)** | 71.60% | 86.36% | 91.68% | 96.27% | 362.2 | 324.5 | 677.3 | 2.76 | 0.0% |
| Keras (`beam=16, TTA=off`) | 71.00% | 86.02% | 91.40% | 96.10% | 388.8 | 349.9 | 709.8 | 2.57 | 0.0% |
| Keras (`beam=16, TTA=on`) | 71.58% | 86.34% | 91.62% | 96.21% | 397.4 | 356.1 | 738.3 | 2.52 | 0.0% |
| **Auto Keras+Qwen (`beam=6, TTA=on`)** | **72.00%** | **86.70%** | **91.92%** | **96.40%** | 588.2 | 352.0 | 1982.6 | 1.70 | 4.1% |

**Recursos de hardware** (amostra de 1.000 imagens/config via `/admin/stats`; VRAM total reportada pelo driver):

| Configuração | VRAM Méd. / Pico (MB) | GPU Méd. / Pico (%) | RAM Pico (GB) | CPU Méd. (%) | Temp Pico (°C) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Keras (`beam=1, TTA=off`) | 1465.4 / 1489.0 | 9.4 / 14.0 | 3.46 | 10.2 | 48.0 |
| Keras (`beam=6, TTA=off`) | 1490.5 / 1620.0 | 12.8 / 19.0 | 3.51 | 10.4 | 54.0 |
| **Keras (`beam=6, TTA=on`)** | 1938.1 / 3136.0 | 20.6 / 36.0 | 3.46 | 10.7 | 65.0 |
| Keras (`beam=16, TTA=off`) | 1619.6 / 2352.0 | 17.5 / 37.0 | 3.44 | 10.6 | 64.0 |
| Keras (`beam=16, TTA=on`) | 2288.5 / 14088.0 | 35.1 / 78.0 | 3.49 | 10.7 | 62.0 |
| **Auto Keras+Qwen (`beam=6, TTA=on`)** | 9410.5 / 10280.0 | 25.1 / 61.0 | 5.31 | 10.7 | 62.0 |

> Melhor equilíbrio Keras: `beam=6, TTA=on`. Melhor precisão global: `Auto Keras+Qwen`.
> Reproduzir: `python benchmark_ocr.py --num-images 5000` (`benchmark_outputs/benchmark_summary.{md,csv,json}`).

---

## Solver Numérico de EDPs (`pde_solver.py`)

`POST /pde/solve` resolve **5 classes canónicas** (NumPy puro, domínios `x_max`/`y_max` dinâmicos, proteção CFL e `NaN`/`Inf`). EDPs não suportadas (ordem ≥3, 2D dependentes do tempo ou mistas) devolvem **HTTP `422`**.

**Validação numérica** (1.000 execuções — 200/classe, grelha `48×48`):

| Classe | Método | MAE | RMSE | L∞ Máx. | Solve Méd. / P95 (ms) | E2E Méd. / P95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `heat_1d` | Crank-Nicolson | 5.35e-05 | 6.47e-05 | 1.36e-04 | 5.22 / 5.69 | 19.18 / 34.56 |
| `wave_1d` | Dif. Finitas 2.ª ord. | 9.33e-05 | 1.31e-04 | 6.59e-04 | 0.61 / 0.87 | 14.93 / 26.85 |
| `laplace_2d` | SOR Red-Black | 7.22e-05 | 9.20e-05 | 3.23e-04 | 3.81 / 4.34 | 16.32 / 30.15 |
| `poisson_2d` | SOR Red-Black | 2.16e-04 | 2.72e-04 | 9.27e-04 | 4.29 / 4.68 | 18.82 / 31.97 |
| `advection_1d` | Lax-Wendroff 2.ª ord. | 4.16e-04 | 9.09e-04 | 8.23e-03 | 0.86 / 1.27 | 15.89 / 28.54 |

> Telemetria *end-to-end* silenciosa em `POST /telemetry/pipeline` (exportável em `/admin/telemetry/export?format=csv|json`).
> Reproduzir: `python benchmark_pde_pipeline.py --runs-per-class 200 --no-telemetry` (`benchmark_outputs/pde_validation_summary.{md,csv,json}`).
