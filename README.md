# Projeto Grupo — Servidor API (Equações 3D em RA)

API REST construída em **FastAPI** + **PostgreSQL** (com *fallback* para SQLite em desenvolvimento local), serviço dedicado de **OCR em GPU** (`Qwen2.5-VL-3B-Instruct` + LoRA ou `Keras`), **Caddy** (reverse proxy com HTTPS automático via Let's Encrypt), **DuckDNS** (DNS dinâmico) e **Adminer** (painel de administração da base de dados).

---

## Arquitetura Docker (6 Serviços)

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
        API -->|"HTTP :8001"| ocr
        subgraph ocr["ocr (NVIDIA RTX 5060 Ti)"]
            Qwen["Qwen2.5-VL-3B-Instruct + LoRA (padrão)"]
            Keras["DenseNet121 + Transformer (Keras)"]
        end
        Adminer["adminer (127.0.0.1:8080)"] -->|"PostgreSQL :5432"| DB
    end
```

### Serviços

| Serviço | Imagem / Build | Rede(s) | Portas no Host | Função |
| :--- | :--- | :--- | :--- | :--- |
| **`caddy`** | `caddy:2-alpine` | `frontend` | `8000`, `80`, `443` (TCP/UDP) | Reverse proxy, limite de upload (`15MB`), headers de segurança (HSTS, `nosniff`, `SAMEORIGIN`, remoção de `Server`) e HTTPS automático (Let's Encrypt) |
| **`duckdns`** | `lscr.io/linuxserver/duckdns:latest` | `frontend` | — | Atualiza periodicamente o IP público do subdomínio `<subdomínio>.duckdns.org` |
| **`api`** | `hugo2026137872/projeto_grupo:api` (`Dockerfile`) | `frontend`, `backend` | — *(interno `:8000`)* | API FastAPI *stateless* (autenticação, CRUD de equações, controlo web e proxy OCR) |
| **`db`** | `postgres:16-alpine` | `backend` | — *(interno `:5432`)* | Base de dados PostgreSQL com persistência no volume `pgdata` |
| **`ocr`** | `hugo2026137872/projeto_grupo:ocr` (`model-hme100k`) | `backend` | — *(interno `:8001`)* | Serviço FastAPI de OCR matemático em GPU (`OCR_BACKEND=qwen` com `Qwen2.5-VL-3B-Instruct + LoRA` ou `keras` com `DenseNet121 + Transformer`) |
| **`adminer`** | `adminer:4-standalone` | `backend` | `127.0.0.1:8080` | Interface web de administração da base de dados (apenas acesso local) |

### Decisões de Arquitetura
- **Isolamento de redes (`frontend` e `backend`):** `db` e `ocr` estão apenas na rede `backend` e não expõem portas no host; apenas o `caddy` recebe tráfego externo.
- **API *stateless* e utilizador não-root:** O estado foi movido para o PostgreSQL (`db`), e o container `api` executa como utilizador de sistema `app` (sem privilégios de `root`).
- **Healthchecks e ordem de arranque:** `db`, `ocr`, `api` e `caddy` têm *healthchecks* configurados; `api` e `adminer` aguardam `db` (`condition: service_healthy`), e `caddy` aguarda `api` (`condition: service_healthy`).
- **OCR em instância única com fila de concorrência:** Num PC com uma única GPU (ex.: RTX 5060 Ti), mantém-se 1 container `ocr` para evitar duplicação de pesos na VRAM e contenção de GPU; o endpoint `POST /ocr/recognize` usa `asyncio.Semaphore(1)` na `api` para serializar inferências em GPU.
- **Rotação de logs e Docker Hub:** Todos os serviços usam `json-file` com limite `10m` × `3` ficheiros, e as imagens `api` e `ocr` estão ligadas ao repositório `hugo2026137872/projeto_grupo`.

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
- **Persistência em PostgreSQL (ou SQLite):** Tabelas `users` e `equations` com criação e migração automática no arranque (`lifespan`), incluindo a equação padrão `eq_1`.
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
| `OCR_BACKEND` | Backend de OCR (`qwen` ou `keras`) | `qwen` |
| `HF_HUB_OFFLINE` | `1` para usar cache local do Hugging Face, `0` para descarregar | `1` |
| `OCR_TIMEOUT_SECONDS` | Timeout (segundos) da chamada `api` -> `ocr` | `60` |
| `DATABASE_URL` | URL PostgreSQL (`postgresql://...`). Se omitido, usa SQLite | Definido no Compose |
| `EQUATIONS_DB_PATH` | Caminho para o ficheiro SQLite (apenas sem `DATABASE_URL`) | `equations.db` |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | Credenciais do container PostgreSQL | `projeto_grupo` / `projeto_grupo_secret` / `equations` |
| `JWT_SECRET` | Segredo utilizado para assinar JWTs e *share tokens* | Chave de desenvolvimento (alterar em produção) |
| `DUCKDNS_SUBDOMAIN` / `DUCKDNS_TOKEN` | Subdomínio e token do DuckDNS | *(vazio)* |
| `DUCKDNS_DOMAIN` | Domínio completo para o Caddy emitir TLS | `localhost` |
| `HTTP_PORT` / `ADMINER_PORT` | Portas expostas no host para HTTP local e Adminer | `8000` / `8080` |

---

## Resumo dos Endpoints

### Saúde, OCR e Autenticação
- `GET /health` — Verifica o estado da API e da base de dados (`{"status": "ok", "database": "postgresql"}`).
- `GET /ocr/health` — Verifica a disponibilidade e carregamento do modelo no serviço `ocr`.
- `POST /ocr/recognize` — Recebe uma imagem (`multipart/form-data`, `file`) e devolve o LaTeX reconhecido (requer autenticação `Bearer`; *rate limit* de 15 pedidos/min por utilizador).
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
