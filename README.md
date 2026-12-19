# Projeto Grupo — Servidor API (Equações 3D em RA)

API REST construída em **FastAPI** + **PostgreSQL** (com *fallback* para SQLite em desenvolvimento local), arquitetura de **OCR em GPU em 2 níveis** (`DenseNet121 + Transformer` com 4 workers paralelos em `Keras` + *fallback* automático para `Qwen2.5-VL-3B-Instruct` + LoRA), **Caddy** (reverse proxy com HTTPS automático via Let's Encrypt), **DuckDNS** (DNS dinâmico) e **Adminer** (painel de administração da base de dados).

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
        API -->|"HTTP :8001 (4 workers paralelos)"| OCR["ocr (Keras DenseNet121 + Transformer)"]
        API -->|"HTTP :8001 (fallback baixa confiança / OOV)"| OCR_FB["ocr-fallback (Qwen2.5-VL-3B + LoRA)"]
        Adminer["adminer (127.0.0.1:8080)"] -->|"PostgreSQL :5432"| DB
    end
```

### Serviços

| Serviço | Imagem / Build | Rede(s) | Portas no Host | Função |
| :--- | :--- | :--- | :--- | :--- |
| **`caddy`** | `caddy:2-alpine` | `frontend` | `8000`, `80`, `443` (TCP/UDP) | Reverse proxy, limite de upload (`15MB`), headers de segurança (HSTS, `nosniff`, `SAMEORIGIN`, remoção de `Server`) e HTTPS automático (Let's Encrypt) |
| **`duckdns`** | `lscr.io/linuxserver/duckdns:latest` | `frontend` | — | Atualiza periodicamente o IP público do subdomínio `<subdomínio>.duckdns.org` |
| **`api`** | `hugo2026137872/projeto_grupo:api` (`Dockerfile`) | `frontend`, `backend` | — *(interno `:8000`)* | API FastAPI *stateless* (autenticação, CRUD de equações, controlo web e router OCR) |
| **`db`** | `postgres:16-alpine` | `backend` | — *(interno `:5432`)* | Base de dados PostgreSQL com persistência no volume `pgdata` |
| **`ocr`** | `hugo2026137872/projeto_grupo:ocr` (`model-hme100k`) | `backend` | — *(interno `:8001`)* | Serviço FastAPI rápido e paralelo em GPU (`OCR_BACKEND=keras`, `KERAS_WORKERS=4` workers `DenseNet121 + Transformer`) |
| **`ocr-fallback`** | `hugo2026137872/projeto_grupo:ocr` (`model-hme100k`) | `backend` | — *(interno `:8001`)* | Serviço FastAPI de *fallback* em GPU (`OCR_FALLBACK_BACKEND=qwen`, 1 worker `Qwen2.5-VL-3B-Instruct + LoRA` para notação universitária, símbolos fora do vocabulário ou baixa confiança) |
| **`adminer`** | `adminer:4-standalone` | `backend` | `127.0.0.1:8080` | Interface web de administração da base de dados (apenas acesso local) |

### Decisões de Arquitetura
- **Isolamento de redes (`frontend` e `backend`):** `db`, `ocr` e `ocr-fallback` estão apenas na rede `backend` e não expõem portas no host; apenas o `caddy` recebe tráfego externo.
- **API *stateless* e utilizador não-root:** O estado foi movido para o PostgreSQL (`db`), e o container `api` executa como utilizador de sistema `app` (sem privilégios de `root`).
- **Healthchecks e ordem de arranque:** `db`, `ocr`, `ocr-fallback`, `api` e `caddy` têm *healthchecks* configurados; `api` e `adminer` aguardam `db` (`condition: service_healthy`), e `caddy` aguarda `api` (`condition: service_healthy`).
- **OCR em 2 níveis (Keras paralelo + Fallback Qwen):** O container `ocr` corre `KERAS_WORKERS=4` workers em paralelo (`OCR_MAX_CONCURRENCY=4`, ~0.5 GB VRAM cada) para respostas rápidas na maioria das equações. Se o Keras devolver `<UNK>`, chavetas `{}` desequilibradas, saída vazia ou confiança baixa (`mean_prob < 0.82` ou `min_prob < 0.30`), a `api` encaminha automaticamente a imagem para o `ocr-fallback` (`OCR_FALLBACK_CONCURRENCY=1`, ~6.5 GB VRAM).
- **Rotação de logs e Docker Hub:** Todos os serviços usam `json-file` com limite `10m` × `3` ficheiros, e as imagens `api` e `ocr` estão ligadas ao repositório `hugo2026137872/projeto_grupo`.

### Escolha Dinâmica de OCR (Keras → Qwen)
- **Modelo 1 — Especialista (`Keras DenseNet121 + Transformer`):** ~102 MB (~0.5 GB VRAM/worker), **~350 ms**, **71.60% ExpRate** em 5.000 imagens HME100K, vocabulário fechado de 195 tokens (ideal para equações padrão).
- **Modelo 2 — VLM (`Qwen2.5-VL-3B-Instruct + LoRA`):** ~6.5 GB VRAM (1 worker), **~1.6 s**, **69.64% ExpRate** em 5.000 imagens HME100K e **70.1% precisão de tokens** em fotos universitárias reais, com vocabulário aberto (matrizes, `\mathbb`, `\hbar`, etc.).
- **Modos (`POST /ocr/recognize?mode=auto|keras|qwen`):** O padrão `auto` envia primeiro para o `ocr` (Keras) e só recorre ao `ocr-fallback` (Qwen) quando necessário; `keras` ou `qwen` forçam diretamente o respetivo modelo.
- **Critérios automáticos de *fallback*:** No modo `auto`, o Qwen é ativado se o Keras devolver saída vazia (`empty_output`), token `<UNK>` (`unk_token`), chavetas `{}` desequilibradas (`unbalanced_braces`), confiança média `< 0.82` (`KERAS_FALLBACK_MEAN_PROB`) ou confiança mínima de um token `< 0.30` (`KERAS_FALLBACK_MIN_PROB`).
- **Tolerância a falhas e validação:** Se o `ocr-fallback` falhar mas o Keras tiver produzido LaTeX não vazio, devolve esse resultado. Em testes concorrentes (4 clientes, 0 erros HTTP): **95.9%** das equações HME100K (5.000 imagens) ficaram no Keras (**72.00% ExpRate** — superior a qualquer um dos modelos isolados — e **96.40%** precisão de tokens a `3.07 req/s`), enquanto **76%** das fotos universitárias (50 pedidos) ativaram automaticamente o Qwen.

---

## Acesso HTTPS pela Internet (DuckDNS + Caddy)

Para expor o servidor na Internet com HTTPS gratuito a partir do próprio PC:

1. **Criar subdomínio no DuckDNS:** Aceda a [duckdns.org](https://www.duckdns.org), crie um subdomínio gratuito (ex.: `meu-projeto.duckdns.org`) e copie o seu **Token**.
2. **Configurar o `.env`:**
   ```env
   DUCKDNS_SUBDOMAIN=meu-projeto
   DUCKDNS_TOKEN=<o-seu-token-duckdns>
   DUCKDNS_DOMAIN=meu-projeto.duckdns.org
   TZ=Europe/Lisbon
   ```
3. **Encaminhamento de portas no Router (Port Forwarding):**
   Encaminhe as portas **TCP `80`** e **TCP `443`** do router para o IP local deste PC, e permita as portas `80` e `443` na Firewall do Windows/Linux.
4. **Iniciar e testar:**
   ```powershell
   docker compose up -d --remove-orphans
   curl.exe https://meu-projeto.duckdns.org/health
   ```
   O Caddy obtém e renova automaticamente o certificado TLS (Let's Encrypt) e guarda-o no volume `caddy_data`.

---

## Funcionalidades

- **Autenticação JWT (`Bearer`):** Registo, início de sessão e validação de sessão (`/auth/register`, `/auth/login`, `/auth/me`).
- **API Key Pessoal (`eqk_...`):** Gerada no registo e renovável em `/auth/api-key/rotate` para chamadas externas via cabeçalho `X-API-Key` ou corpo JSON (`api_key`).
- **Persistência em PostgreSQL (ou SQLite):** Tabelas `users`, `equations` e `equation_variables` (suporte normalizado a variáveis arbitrárias) com criação e migração automática no arranque (`lifespan`), incluindo a equação padrão `eq_1`.
- **Variáveis Dinâmicas:** Deteção automática dos parâmetros não-$(x, y)$ na expressão matemática e atualização parcial ou unitária via `PATCH`/`PUT`.
- **Tokens Temporários Restritos (`Share Tokens`):** Criação de links/QR codes temporários (`POST /equations/{id}/share`) limitados a uma única equação, a um subconjunto de variáveis escolhido pelo utilizador e com prazo de validade (1 a 1440 minutos), sem expor a `api_key` pessoal.
- **Página Web de Controlo (`/control`):** Interface web em HTML/JS com sliders dinâmicos por variável e contagem decrescente em tempo real do tempo restante quando acedida com `?token=...`.
- **Reconhecimento OCR (`/ocr/recognize`):** Encaminha imagens de equações para o serviço `ocr` em GPU e devolve LaTeX.
- **Administração da Base de Dados (Adminer):** Disponível localmente em `http://localhost:8080` (System: `PostgreSQL`, Server: `db`).
- **Rotas duplas:** Todos os endpoints estão montados em `/` e em `/api`.

---

## Instalação e Execução

### Opção 1 — Docker Compose (Recomendado)
Consulte o guia completo em [DOCKER_README.md](DOCKER_README.md).

```powershell
cp .env.example .env
# Editar .env com MODEL_REPO_PATH, credenciais PostgreSQL, JWT_SECRET e DuckDNS
docker compose up --build -d --remove-orphans
```

### Opção 2 — Execução Local sem Docker (SQLite)
Requisitos: Python 3.12 (ou 3.10+) e dependências em `requirements.txt` (`fastapi`, `uvicorn`, `PyJWT`, `pydantic`, `httpx`, `python-multipart`, `psycopg[binary]`).

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Variáveis de Ambiente

| Variável | Descrição | Valor padrão |
| :--- | :--- | :--- |
| `MODEL_REPO_PATH` | Caminho para o repositório `model-hme100k` | *(obrigatório no Docker)* |
| `OCR_BACKEND` | Backend primário de OCR (`keras` ou `qwen`) | `keras` |
| `KERAS_MIN_WORKERS` / `KERAS_MAX_WORKERS` | Limites mínimo e máximo de workers elásticos no container `ocr` | `1` / `4` |
| `KERAS_IDLE_TIMEOUT_S` | Tempo de inatividade (s) antes de descarregar workers extra do Keras | `120` |
| `OCR_MAX_CONCURRENCY` | Máximo de pedidos simultâneos da `api` para `ocr` | `6` |
| `OCR_FALLBACK_BACKEND` | Backend de *fallback* no container `ocr-fallback` | `qwen` |
| `OCR_FALLBACK_CONCURRENCY` | Máximo de pedidos simultâneos para `ocr-fallback` | `1` |
| `KERAS_FALLBACK_MEAN_PROB` / `KERAS_FALLBACK_MIN_PROB` | Limiares de confiança mínima (média / por token) para aceitar Keras sem *fallback* | `0.82` / `0.30` |
| `HF_HUB_OFFLINE` | `1` para usar cache local do Hugging Face, `0` para descarregar | `1` |
| `OCR_TIMEOUT_SECONDS` | Timeout (segundos) da chamada `api` -> `ocr` | `60` |
| `DATABASE_URL` | URL PostgreSQL (`postgresql://...`). Se omitido, usa SQLite | Definido no Compose |
| `EQUATIONS_DB_PATH` | Caminho para o ficheiro SQLite (apenas sem `DATABASE_URL`) | `equations.db` |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | Credenciais do container PostgreSQL | `projeto_grupo` / `projeto_grupo_secret` / `equations` |
| `JWT_SECRET` | Segredo utilizado para assinar JWTs e *share tokens* | Chave de desenvolvimento (alterar em produção) |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | Credenciais dedicadas do painel `/admin` (isoladas dos utilizadores da app) | `admin` / `admin` |
| `CORS_ALLOW_ORIGINS` | Origens permitidas para CORS (separadas por vírgula) | `https://<your-subdomain>.duckdns.org,http://localhost:8000` |
| `DUCKDNS_SUBDOMAIN` / `DUCKDNS_TOKEN` | Subdomínio e token do DuckDNS | *(vazio)* |
| `DUCKDNS_DOMAIN` | Domínio completo para o Caddy emitir TLS | `localhost` |
| `HTTP_PORT` / `ADMINER_PORT` | Portas expostas no host para HTTP local e Adminer | `8000` / `8080` |

Exemplo mínimo de `.env` (modelo completo em [`.env.example`](.env.example)):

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

## Resumo dos Endpoints

### Saúde, OCR e Autenticação
- `GET /health` — Verifica o estado da API e da base de dados (`{"status": "ok", "database": "postgresql"}`).
- `GET /config` — Devolve a configuração dinâmica atual do servidor (`ocr_default_mode`, limiares de *fallback* e *rate limit*).
- `GET /admin` — Painel web de Administração, Monitorização e Analytics OCR (atualização automática, latência Keras vs. Qwen, motivos de *fallback* e gestão remota de utilizadores/equações).
- `POST /admin/login` — Autenticação isolada de administrador (`ADMIN_USERNAME` / `ADMIN_PASSWORD`).
- `GET /admin/stats` / `PATCH /admin/config` — API de administrador para consultar telemetria (`ocr_logs`) e alterar configuração remota em tempo real.
- `GET /admin/logs/export` / `DELETE /admin/logs` / `DELETE /admin/equations/{id}` — Exportação CSV dos registos OCR, limpeza de registos e remoção remota de equações.
- `GET /ocr/health` — Verifica a disponibilidade e carregamento dos modelos nos serviços `ocr` (primário) e `ocr-fallback` (campo `fallback`).
- `POST /ocr/recognize` — Recebe uma imagem (`multipart/form-data`, `file`) e parâmetro opcional `?mode=auto|keras|qwen` (padrão `auto`), devolvendo `latex`, `backend`, `latency_ms`, `confidence`, `min_token_prob`, `fallback_used` e `fallback_reason` (requer autenticação `Bearer`; *rate limit* dinâmico configurável em `/admin`).
- `POST /auth/register` — Cria uma conta e devolve `access_token`, `user` e `api_key` (*rate limit* de 5 pedidos/min por IP).
- `POST /auth/login` — Autentica por `identifier` (`username` ou `email`) e `password` (*rate limit* de 10 pedidos/min por IP).
- `GET /auth/me` — Devolve os dados do utilizador autenticado (`Bearer`).
- `POST /auth/api-key/rotate` — Gera uma nova `api_key` pessoal (`Bearer`).

### Equações (CRUD)
- `GET /equations` — Lista equações públicas e do utilizador autenticado.
- `GET /equations/{equation_id}` — Obtém uma equação (via `Bearer`, `X-API-Key` ou `?api_key=`).
- `POST /equations` — Cria uma nova equação (`Bearer`).
- `PUT` / `PATCH /equations/{equation_id}` — Atualiza expressão, título ou parâmetros (requer autenticação para criar/editar equações de utilizador).
- `DELETE /equations/{equation_id}` — Elimina uma equação do utilizador (`eq_1` não pode ser eliminada).

### Variáveis, Partilha Temporária e Controlo Web
- `POST /equations/{equation_id}/share` — Gera um `share_token` temporário restrito a `allowed_vars` e `expires_in_minutes` (`Bearer`).
- `GET /equations/{equation_id}/variables` — Lê as variáveis atuais da equação.
- `PATCH` / `PUT /equations/{equation_id}/variables` — Atualiza múltiplas variáveis (`Bearer`, `X-API-Key`/`api_key` ou `X-Share-Token`/`share_token`).
- `PATCH` / `PUT /equations/{equation_id}/variables/{var_name}` — Atualiza uma única variável.
- `GET /equations/{equation_id}/control` — Página web interativa com sliders (aceita `?token=...` ou `?api_key=...`).
- Também disponível por nome de utilizador e título da equação em `/{username}/{equation_name}/variables` e `/{username}/{equation_name}/control` (ou com prefixo `/users/{username}/equations/{equation_name}/...`).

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

Resultados *end-to-end* via API (`/admin/ocr/test`, 1 worker / 1 imagem de cada vez, 0 erros HTTP em 30.000 inferências), com tokenização baseada em `vocabulary.json` e comparação exata sem espaços (equivalente ao `predict.py`):

| Configuração | OK/Total | ExpRate | ≤1 err | ≤2 err | TokAcc | Média (ms) | P50 (ms) | P95 (ms) | p/s | Fallback |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Keras (1w, beam=1, TTA=off) | 5000/5000 | 70.90% | 85.92% | 91.20% | 96.12% | 321.0 | 283.3 | 617.7 | 3.11 | 0.0% |
| Keras (1w, beam=6, TTA=off) | 5000/5000 | 71.02% | 86.04% | 91.48% | 96.18% | 357.3 | 319.4 | 670.2 | 2.80 | 0.0% |
| Keras (1w, beam=6, TTA=on) | 5000/5000 | 71.60% | 86.36% | 91.68% | 96.27% | 362.2 | 324.5 | 677.3 | 2.76 | 0.0% |
| Keras (1w, beam=16, TTA=off) | 5000/5000 | 71.00% | 86.02% | 91.40% | 96.10% | 388.8 | 349.9 | 709.8 | 2.57 | 0.0% |
| Keras (1w, beam=16, TTA=on) | 5000/5000 | 71.58% | 86.34% | 91.62% | 96.21% | 397.4 | 356.1 | 738.3 | 2.52 | 0.0% |
| Auto Keras+Qwen (1w, beam=6, TTA=on) | 5000/5000 | **72.00%** | **86.70%** | **91.92%** | **96.40%** | 588.2 | 352.0 | 1982.6 | 1.70 | 4.1% |

### Recursos de Hardware

> Métricas recolhidas via `/admin/stats` numa amostra de **1.000 imagens** por configuração (560–833 amostras/config). A coluna de VRAM reflete o uso **total da GPU** reportado pelo driver (inclui cache/processos residentes).

| Configuração | VRAM Média (MB) | VRAM Pico (MB) | GPU Média (%) | GPU Pico (%) | RAM Pico (GB) | CPU Média (%) | Temp Pico (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Keras (1w, beam=1, TTA=off) | 1465.4 | 1489.0 | 9.4 | 14.0 | 3.46 | 10.2 | 48.0 |
| Keras (1w, beam=6, TTA=off) | 1490.5 | 1620.0 | 12.8 | 19.0 | 3.51 | 10.4 | 54.0 |
| Keras (1w, beam=6, TTA=on) | 1938.1 | 3136.0 | 20.6 | 36.0 | 3.46 | 10.7 | 65.0 |
| Keras (1w, beam=16, TTA=off) | 1619.6 | 2352.0 | 17.5 | 37.0 | 3.44 | 10.6 | 64.0 |
| Keras (1w, beam=16, TTA=on) | 2288.5 | 14088.0 | 35.1 | 78.0 | 3.49 | 10.7 | 62.0 |
| Auto Keras+Qwen (1w, beam=6, TTA=on) | 9410.5 | 10280.0 | 25.1 | 61.0 | 5.31 | 10.7 | 62.0 |

- **Melhor equilíbrio Keras:** `beam=6, TTA=on` (`71.60%` ExpRate, `362.2 ms`, `~1.94 GB` VRAM média / `3.14 GB` pico, `20.6%` GPU média) supera `beam=16, TTA=on` em precisão, velocidade e eficiência — `beam=16, TTA=on` atinge picos de **`14.09 GB` de VRAM** e **`78%` de GPU** em expressões longas.
- **Melhor precisão global:** `Auto Keras+Qwen` (`72.00%` ExpRate, `96.40%` TokAcc, `~9.41 GB` VRAM média / `10.28 GB` pico) com apenas `4.1%` de *fallback* para Qwen e mediana (`P50 = 352.0 ms`) próxima do Keras isolado.
- **Gestão de VRAM:** Qwen corre num subprocesso isolado (`qwen_worker.py`) que liberta 100% da VRAM no `/unload`, e ambos os workers libertam cache CUDA após cada inferência (`torch.cuda.empty_cache()`).
- **Reproduzir:** `python benchmark_ocr.py --num-images 5000` (resultados guardados em `benchmark_outputs/benchmark_summary.{md,csv,json}`).
