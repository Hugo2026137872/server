# Projeto Grupo — Servidor API (Equações 3D em RA)

API REST em **FastAPI** + **PostgreSQL** (fallback SQLite local), **OCR em GPU em 2 níveis** (`Keras DenseNet121 + Transformer` com pool elástico de subprocessos + fallback automático para `Qwen2.5-VL-3B-Instruct + LoRA` em subprocesso isolado), painel `/admin` com telemetria em tempo real, **Caddy** (HTTPS automático), **DuckDNS** e **Adminer**.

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
            OCR["ocr (Keras DenseNet121 + Transformer, pool elástico 1-6w)"]
            OCR_FB["ocr-fallback (Qwen2.5-VL-3B + LoRA, subprocesso isolado)"]
        end
        API -->|"HTTP :8001 (pool elástico)"| OCR
        API -->|"HTTP :8001 (fallback baixa confiança / OOV)"| OCR_FB
        Adminer["adminer (127.0.0.1:8080)"] -->|"PostgreSQL :5432"| DB
    end
```

### Serviços

| Serviço | Imagem / Build | Rede(s) | Portas no Host | Função |
| :--- | :--- | :--- | :--- | :--- |
| **`caddy`** | `caddy:2-alpine` | `frontend` | `8000`, `80`, `443` | Reverse proxy, limite `15MB`, headers de segurança e HTTPS (Let's Encrypt) |
| **`duckdns`** | `lscr.io/linuxserver/duckdns:latest` | `frontend` | — | Atualiza o IP público do subdomínio `<subdomínio>.duckdns.org` |
| **`api`** | `hugo2026137872/projeto_grupo:api` | `frontend`, `backend` | — *(interno `:8000`)* | API *stateless* (user `app`): auth, equações, `/admin` e router OCR |
| **`db`** | `postgres:16-alpine` | `backend` | — *(interno `:5432`)* | PostgreSQL persistido no volume `pgdata` |
| **`ocr`** | `hugo2026137872/projeto_grupo:ocr` | `backend` | — *(interno `:8001`)* | Keras (`DenseNet121 + Transformer`), pool elástico `1–6` subprocessos |
| **`ocr-fallback`** | `hugo2026137872/projeto_grupo:ocr` | `backend` | — *(interno `:8001`)* | Qwen (`Qwen2.5-VL-3B + LoRA`) em subprocesso isolado (`qwen_worker.py`) |
| **`adminer`** | `adminer:4-standalone` | `backend` | `127.0.0.1:8080` | UI web da base de dados (apenas acesso local) |

### Notas de Arquitetura e OCR Dinâmico
- **Segurança e operação:** Apenas o `caddy` expõe portas externas; `db`, `ocr` e `ocr-fallback` ficam isolados na rede `backend`. Healthchecks em `db`, `ocr`, `ocr-fallback`, `api` e `caddy`; logs com rotação `10m × 3`.
- **Gestão elástica de GPU / VRAM:**
  - `ocr` escala entre `KERAS_MIN_WORKERS` e `KERAS_MAX_WORKERS` (até 6, `OCR_MAX_CONCURRENCY=6`) e descarrega workers extra após inatividade (`KERAS_IDLE_TIMEOUT_S`).
  - `ocr-fallback` corre em subprocesso isolado (`qwen_worker.py`, `OCR_FALLBACK_CONCURRENCY=1`). Trocar o modo (`auto` / `keras` / `qwen`) em `/admin` carrega/descarrega automaticamente cada modelo libertando 100% da VRAM.
  - Ambos executam `torch.cuda.empty_cache()` após cada inferência.
- **Roteamento (`POST /ocr/recognize?mode=auto|keras|qwen`):**
  - **Keras** (~102 MB, vocabulário 195 tokens, **~1.94 GB VRAM média** com 1 worker `beam=6, TTA=on`, **71.60% ExpRate** em HME100K).
  - **Qwen** (vocabulário aberto, **~9.41 GB VRAM média** em modo `auto` Keras+Qwen, **69.64% ExpRate** em HME100K, **70.1% TokAcc** em fotos universitárias reais).
  - No modo `auto`, o fallback para Qwen dispara se o Keras devolver saída vazia, `<UNK>`, `{}` desequilibradas, `mean_prob < 0.82` ou `min_prob < 0.30`. Se o fallback falhar, devolve o LaTeX não vazio do Keras.

---

## Acesso HTTPS (DuckDNS + Caddy)

1. Crie um subdomínio em [duckdns.org](https://www.duckdns.org) e copie o **Token**.
2. Defina no `.env`:
   ```env
   DUCKDNS_SUBDOMAIN=meu-projeto
   DUCKDNS_TOKEN=<o-seu-token-duckdns>
   DUCKDNS_DOMAIN=meu-projeto.duckdns.org
   TZ=Europe/Lisbon
   ```
3. Encaminhe **TCP `80` e `443`** no router e permita-as na Firewall.
4. Inicie e teste:
   ```powershell
   docker compose up -d --remove-orphans
   curl.exe https://meu-projeto.duckdns.org/health
   ```

---

## Funcionalidades

- **Auth & API Key:** JWT (`Bearer`) em `/auth/*` + `api_key` pessoal (`eqk_...`) renovável em `/auth/api-key/rotate`.
- **Base de dados (PostgreSQL/SQLite):** Tabelas `users`, `equations`, `equation_variables` (variáveis arbitrárias normalizadas), `ocr_logs` e `system_config`, com migração automática e equação padrão `eq_1`.
- **Variáveis e Partilha:** Deteção automática de parâmetros não-$(x, y)$, `share_token` temporário (1–1440 min) restrito por equação/variáveis e página web com sliders (`/control`).
- **Admin (`/admin`):** Telemetria OCR, métricas de hardware em tempo real, configuração dinâmica dos modelos/pool, exportação CSV e gestão de utilizadores/equações.
- **Rotas duplas:** Endpoints disponíveis em `/` e `/api`. Adminer local em `http://localhost:8080` (`PostgreSQL`, server `db`).

---

## Instalação e Execução

### Docker Compose (Recomendado)
Guia completo em [DOCKER_README.md](DOCKER_README.md).

```powershell
cp .env.example .env
# Editar .env com MODEL_REPO_PATH, credenciais, JWT_SECRET e DuckDNS
docker compose up --build -d --remove-orphans
```

### Local sem Docker (SQLite)
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Variáveis de Ambiente

| Variável | Descrição | Valor padrão |
| :--- | :--- | :--- |
| `MODEL_REPO_PATH` | Caminho para `model-hme100k` | *(obrigatório no Docker)* |
| `OCR_BACKEND` / `OCR_FALLBACK_BACKEND` | Backends primário / fallback (`keras` ou `qwen`) | `keras` / `qwen` |
| `KERAS_MIN_WORKERS` / `KERAS_MAX_WORKERS` | Limites do pool elástico Keras | `1` / `4` |
| `KERAS_IDLE_TIMEOUT_S` | Tempo (s) até descarregar workers extra Keras | `120` |
| `OCR_MAX_CONCURRENCY` / `OCR_FALLBACK_CONCURRENCY` | Concorrência máxima da `api` para `ocr` / `ocr-fallback` | `6` / `1` |
| `KERAS_FALLBACK_MEAN_PROB` / `KERAS_FALLBACK_MIN_PROB` | Limiares de confiança média / mínima para Keras | `0.82` / `0.30` |
| `HF_HUB_OFFLINE` | `1` cache local HF, `0` descarregar | `1` |
| `OCR_TIMEOUT_SECONDS` | Timeout (s) da chamada `api` → `ocr` | `60` |
| `DATABASE_URL` | URL PostgreSQL (omitir para SQLite) | Definido no Compose |
| `EQUATIONS_DB_PATH` | Caminho SQLite (sem `DATABASE_URL`) | `equations.db` |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | Credenciais PostgreSQL | `projeto_grupo` / `projeto_grupo_secret` / `equations` |
| `JWT_SECRET` | Segredo JWT e *share tokens* | *(alterar em produção)* |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | Credenciais do painel `/admin` | `admin` / `admin` |
| `CORS_ALLOW_ORIGINS` | Origens CORS permitidas (vírgula) | `https://<your-subdomain>.duckdns.org,http://localhost:8000` |
| `DUCKDNS_SUBDOMAIN` / `DUCKDNS_TOKEN` / `DUCKDNS_DOMAIN` | Configuração DuckDNS e domínio TLS | *(vazio)* / *(vazio)* / `localhost` |
| `HTTP_PORT` / `ADMINER_PORT` | Portas no host para HTTP local / Adminer | `8000` / `8080` |

Exemplo mínimo de `.env` (completo em [`.env.example`](.env.example)):

```env
MODEL_REPO_PATH=C:/Users/<your-user>/Downloads/model-hme100k
POSTGRES_PASSWORD=change-me-db-password
JWT_SECRET=change-me-long-random-secret
ADMIN_USERNAME=admin
ADMIN_PASSWORD=change-me-admin-password
DUCKDNS_SUBDOMAIN=
DUCKDNS_TOKEN=
DUCKDNS_DOMAIN=localhost
```

---

## Endpoints

### Saúde, OCR, EDPs, Telemetria, Auth e Admin
- `GET /health` · `GET /config` · `GET /ocr/health`
- `POST /ocr/recognize` (`?mode=auto|keras|qwen`, `Bearer`)
- `POST /pde/solve` (resolve 5 classes canónicas de EDPs em grelha `nx×ny`; devolve HTTP `422` para EDPs não suportadas)
- `POST /telemetry/pipeline` (registo silencioso de latências *end-to-end*, rate limit `60 req/min/IP`)
- `POST /auth/register` · `POST /auth/login` · `GET /auth/me` · `POST /auth/api-key/rotate`
- `GET /admin` · `POST /admin/login` · `GET /admin/stats` · `PATCH /admin/config` · `GET /admin/logs/export` · `GET /admin/telemetry/export` · `DELETE /admin/logs` · `DELETE /admin/equations/{id}`

### Equações, Variáveis e Controlo Web
- `GET /equations` · `GET /equations/{equation_id}` · `POST /equations` · `PUT/PATCH /equations/{equation_id}` · `DELETE /equations/{equation_id}`
- `POST /equations/{equation_id}/share` (`Bearer`)
- `GET /equations/{equation_id}/variables` · `PATCH/PUT /equations/{equation_id}/variables` · `PATCH/PUT /equations/{equation_id}/variables/{var_name}`
- `GET /equations/{equation_id}/control` (`?token=...` ou `?api_key=...`)
- Também acessível via `/{username}/{equation_name}/variables` e `/{username}/{equation_name}/control` (ou `/users/{username}/equations/{equation_name}/...`).

### Exemplos rápidos (`curl`)

```bash
# Atualizar variáveis usando a API Key pessoal
curl -X PATCH "http://localhost:8000/equations/eq_123456/variables" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: eqk_sua_chave" \
  -d '{"variables": {"a": 1.8, "b": 2.5}}'

# Gerar um token temporário válido por 30 minutos apenas para 'a' e 'b'
curl -X POST "http://localhost:8000/equations/eq_123456/share" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <seu_jwt>" \
  -d '{"allowed_vars": ["a", "b"], "expires_in_minutes": 30}'
```

---

## Benchmarks OCR (HME100K — 5.000 imagens, RTX 5060 Ti)

Medições *end-to-end* via `/admin/ocr/test` (1 worker / 1 imagem de cada vez, 0 erros HTTP em 30.000 inferências), tokenização via `vocabulary.json` e exact match sem espaços:

| Configuração | OK/Total | ExpRate | ≤1 err | ≤2 err | TokAcc | Média (ms) | P50 (ms) | P95 (ms) | p/s | Fallback |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Keras (1w, beam=1, TTA=off) | 5000/5000 | 70.90% | 85.92% | 91.20% | 96.12% | 321.0 | 283.3 | 617.7 | 3.11 | 0.0% |
| Keras (1w, beam=6, TTA=off) | 5000/5000 | 71.02% | 86.04% | 91.48% | 96.18% | 357.3 | 319.4 | 670.2 | 2.80 | 0.0% |
| Keras (1w, beam=6, TTA=on) | 5000/5000 | 71.60% | 86.36% | 91.68% | 96.27% | 362.2 | 324.5 | 677.3 | 2.76 | 0.0% |
| Keras (1w, beam=16, TTA=off) | 5000/5000 | 71.00% | 86.02% | 91.40% | 96.10% | 388.8 | 349.9 | 709.8 | 2.57 | 0.0% |
| Keras (1w, beam=16, TTA=on) | 5000/5000 | 71.58% | 86.34% | 91.62% | 96.21% | 397.4 | 356.1 | 738.3 | 2.52 | 0.0% |
| Auto Keras+Qwen (1w, beam=6, TTA=on) | 5000/5000 | **72.00%** | **86.70%** | **91.92%** | **96.40%** | 588.2 | 352.0 | 1982.6 | 1.70 | 4.1% |

### Recursos de Hardware

> Recolhido via `/admin/stats` numa amostra de **1.000 imagens** por configuração (560–833 amostras/config). VRAM corresponde ao uso total da GPU reportado pelo driver.

| Configuração | VRAM Média (MB) | VRAM Pico (MB) | GPU Média (%) | GPU Pico (%) | RAM Pico (GB) | CPU Média (%) | Temp Pico (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Keras (1w, beam=1, TTA=off) | 1465.4 | 1489.0 | 9.4 | 14.0 | 3.46 | 10.2 | 48.0 |
| Keras (1w, beam=6, TTA=off) | 1490.5 | 1620.0 | 12.8 | 19.0 | 3.51 | 10.4 | 54.0 |
| Keras (1w, beam=6, TTA=on) | 1938.1 | 3136.0 | 20.6 | 36.0 | 3.46 | 10.7 | 65.0 |
| Keras (1w, beam=16, TTA=off) | 1619.6 | 2352.0 | 17.5 | 37.0 | 3.44 | 10.6 | 64.0 |
| Keras (1w, beam=16, TTA=on) | 2288.5 | 14088.0 | 35.1 | 78.0 | 3.49 | 10.7 | 62.0 |
| Auto Keras+Qwen (1w, beam=6, TTA=on) | 9410.5 | 10280.0 | 25.1 | 61.0 | 5.31 | 10.7 | 62.0 |

- **Melhor equilíbrio Keras:** `beam=6, TTA=on` (`71.60%`, `362.2 ms`, `~1.94 GB` VRAM média / `3.14 GB` pico) supera `beam=16, TTA=on` (que atinge picos de `14.09 GB` e `78%` GPU em expressões longas).
- **Melhor precisão global:** `Auto Keras+Qwen` (`72.00%`, `96.40%` TokAcc, `4.1%` fallback, `P50 = 352.0 ms`).
- **Reproduzir:** `python benchmark_ocr.py --num-images 5000` (saída em `benchmark_outputs/benchmark_summary.{md,csv,json}`).

---

## Solver Numérico de EDPs (`pde_solver.py`)

O endpoint `POST /pde/solve` deteta e resolve numericamente **5 classes canónicas de EDPs** (NumPy puro, com suporte a domínios dinâmicos `x_max`/`y_max` e validação contra `NaN`/`Inf` e limites CFL). Expressões não suportadas (ex.: derivadas de ordem ≥3 ou EDPs 2D/mistas como Calor 2D, Onda 2D ou Advecção-Difusão) são rejeitadas com **HTTP `422`**.

### Validação Numérica (1.000 execuções — 200/classe, grelha `48×48`)

| Classe de EDP | OK/Total | MAE Médio | RMSE Médio | L∞ Máx. | Solve Médio (ms) | Solve P95 (ms) | E2E Médio (ms) | E2E P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `heat_1d` (Crank-Nicolson) | 200/200 | 5.35e-05 | 6.47e-05 | 1.36e-04 | 5.22 | 5.69 | 19.18 | 34.56 |
| `wave_1d` (Diferenças Finitas 2.ª ord.) | 200/200 | 9.33e-05 | 1.31e-04 | 6.59e-04 | 0.61 | 0.87 | 14.93 | 26.85 |
| `laplace_2d` (SOR Red-Black) | 200/200 | 7.22e-05 | 9.20e-05 | 3.23e-04 | 3.81 | 4.34 | 16.32 | 30.15 |
| `poisson_2d` (SOR Red-Black) | 200/200 | 2.16e-04 | 2.72e-04 | 9.27e-04 | 4.29 | 4.68 | 18.82 | 31.97 |
| `advection_1d` (Lax-Wendroff 2.ª ord.) | 200/200 | 4.16e-04 | 9.09e-04 | 8.23e-03 | 0.86 | 1.27 | 15.89 | 28.54 |

- **Telemetria silenciosa:** `POST /telemetry/pipeline` regista latências *end-to-end* (`hmer_ms`, `pde_solve_ms`, `mesh_render_ms`, `total_ms`) na tabela `pipeline_telemetry`, exportável em `/admin/telemetry/export?format=csv|json` (requer sessão `/admin`).
- **Reproduzir:** `python benchmark_pde_pipeline.py --runs-per-class 200 --no-telemetry` (saída em `benchmark_outputs/pde_validation_summary.{md,csv,json}`).
