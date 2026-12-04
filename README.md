# Projeto Grupo — Servidor API (Equações 3D em RA)

API REST construída em **FastAPI** + **SQLite** para autenticação de utilizadores, gestão de equações matemáticas 3D ($z = f(x, y)$), atualização dinâmica de variáveis, tokens de partilha temporários e página web de controlo remoto em tempo real.

---

## Funcionalidades

- **Autenticação JWT (`Bearer`):** Registo, início de sessão e validação de sessão (`/auth/register`, `/auth/login`, `/auth/me`).
- **API Key Pessoal (`eqk_...`):** Gerada no registo e renovável em `/auth/api-key/rotate` para chamadas externas via cabeçalho `X-API-Key` ou corpo JSON (`api_key`).
- **Persistência em SQLite:** Tabelas `users` e `equations` com criação e migração automática no arranque (`lifespan`), incluindo a equação padrão `eq_1`.
- **Variáveis Dinâmicas:** Deteção automática dos parâmetros não-$(x, y)$ na expressão matemática e atualização parcial ou unitária via `PATCH`/`PUT`.
- **Tokens Temporários Restritos (`Share Tokens`):** Criação de links/QR codes temporários (`POST /equations/{id}/share`) limitados a uma única equação, a um subconjunto de variáveis escolhido pelo utilizador e com prazo de validade (1 a 1440 minutos), sem expor a `api_key` pessoal.
- **Página Web de Controlo (`/control`):** Interface web em HTML/JS com sliders dinâmicos por variável e contagem decrescente em tempo real do tempo restante quando acedida com `?token=...`.
- **Rotas duplas:** Todos os endpoints estão montados em `/` e em `/api`.

---

## Requisitos

- Python 3.12 (ou 3.10+)
- Dependências em `requirements.txt`:
  - `fastapi>=0.115.0`
  - `uvicorn>=0.32.0`
  - `PyJWT>=2.9.0`
  - `pydantic>=2.9.0`

---

## Instalação e Execução

A partir da raiz do ambiente de trabalho (`C:\Users\hugoa\OneDrive\Ambiente de Trabalho\server`):

```powershell
# Criar ambiente virtual (caso ainda não exista)
python -m venv .venv

# Instalar dependências
.\.venv\Scripts\pip.exe install -r server\requirements.txt

# Iniciar o servidor
.\.venv\Scripts\python.exe -m uvicorn server.main:app --host 0.0.0.0 --port 8000 --reload
```

> Em alternativa, no VS Code deste projeto, pode executar diretamente a tarefa **`Run FastAPI Server`** (ou **`Run Server + Android App`** com `Ctrl+Shift+B`).

### Variáveis de Ambiente

| Variável | Descrição | Valor padrão |
| :--- | :--- | :--- |
| `EQUATIONS_DB_PATH` | Caminho para o ficheiro SQLite | `equations.db` na raiz do repositório |
| `JWT_SECRET` | Segredo utilizado para assinar JWTs e *share tokens* | Chave de desenvolvimento (definir em produção) |

---

## Resumo dos Endpoints

### Saúde e Autenticação
- `GET /health` — Verifica o estado do servidor (`{"status": "ok"}`).
- `POST /auth/register` — Cria uma conta e devolve `access_token`, `user` e `api_key`.
- `POST /auth/login` — Autentica por `identifier` (`username` ou `email`) e `password`.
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
