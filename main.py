import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager, closing
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import html
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
from typing import Any, Optional
import uuid

from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import httpx
import jwt
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DB_PATH = os.getenv(
    "EQUATIONS_DB_PATH",
    str(Path(__file__).resolve().parent.parent / "equations.db"),
)
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
USE_POSTGRES = DATABASE_URL.startswith("postgresql://") or DATABASE_URL.startswith("postgres://")
if USE_POSTGRES:
    import psycopg
    from psycopg.rows import dict_row
JWT_SECRET = os.getenv("JWT_SECRET", "change-this-secret-in-production-projeto-grupo")
if not os.getenv("JWT_SECRET"):
    logger.warning("JWT_SECRET is not set; using fallback development secret.")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 72
OCR_SERVICE_URL = os.getenv("OCR_SERVICE_URL", "http://ocr:8001").rstrip("/")
OCR_FALLBACK_URL = os.getenv("OCR_FALLBACK_URL", "").strip().rstrip("/")
OCR_TIMEOUT_SECONDS = float(os.getenv("OCR_TIMEOUT_SECONDS", "60"))
OCR_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
OCR_MAX_CONCURRENCY = max(1, int(os.getenv("OCR_MAX_CONCURRENCY", "4")))
OCR_FALLBACK_CONCURRENCY = max(1, int(os.getenv("OCR_FALLBACK_CONCURRENCY", "1")))
_ocr_semaphore = asyncio.Semaphore(OCR_MAX_CONCURRENCY)
_ocr_fallback_semaphore = asyncio.Semaphore(OCR_FALLBACK_CONCURRENCY)

_rate_limit_lock = threading.Lock()
_rate_limit_buckets: dict[tuple[str, str], deque[float]] = defaultdict(deque)


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(bucket: str, key: str, max_requests: int, window_seconds: int) -> None:
    now = time.monotonic()
    cutoff = now - window_seconds
    with _rate_limit_lock:
        q = _rate_limit_buckets[(bucket, key)]
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= max_requests:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Demasiados pedidos. Tente novamente em breve.",
            )
        q.append(now)

DEFAULT_EQUATION_ID = "eq_1"
DEFAULT_EXPRESSION = "a * cos(b * sqrt(x^2 + y^2)) * exp(-0.35 * (x^2 + y^2)) + c"


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Projeto Grupo — 3D AR Equations API",
    version="1.0.0",
    description="REST API for user authentication and 3D mathematical equation CRUD.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Database Setup & Helpers
# ---------------------------------------------------------------------------

class _PgConnWrapper:
    """Thin wrapper around a psycopg connection supporting sqlite3-style '?' placeholders."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    @staticmethod
    def _translate_sql(sql: str) -> str:
        return sql.replace("?", "%s")

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any:
        return self._conn.execute(self._translate_sql(sql), params)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


def get_connection() -> Any:
    if USE_POSTGRES:
        return _PgConnWrapper(psycopg.connect(DATABASE_URL, row_factory=dict_row))
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def _init_db_once() -> None:
    with closing(get_connection()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                api_key_hash TEXT NULL,
                api_key_prefix TEXT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS equations (
                id TEXT PRIMARY KEY,
                user_id TEXT NULL,
                title TEXT NOT NULL,
                expression TEXT NOT NULL,
                a DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                b DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                c DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                params_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )

        # Safe migration for existing users & equations tables
        if USE_POSTGRES:
            conn.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS api_key_hash TEXT NULL")
            conn.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS api_key_prefix TEXT NULL")
            conn.execute(
                "ALTER TABLE equations ADD COLUMN IF NOT EXISTS params_json TEXT NOT NULL DEFAULT '{}'"
            )
        else:
            user_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(users)").fetchall()
            }
            if "api_key_hash" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN api_key_hash TEXT NULL")
            if "api_key_prefix" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN api_key_prefix TEXT NULL")

            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(equations)").fetchall()
            }
            if "params_json" not in cols:
                conn.execute(
                    "ALTER TABLE equations ADD COLUMN params_json TEXT NOT NULL DEFAULT '{}'"
                )

        # Seed default equation 'eq_1' so EquationApiService.getEquation("eq_1") works immediately
        existing = conn.execute(
            "SELECT id FROM equations WHERE id = ?",
            (DEFAULT_EQUATION_ID,)
        ).fetchone()

        if existing is None:
            now = datetime.now(timezone.utc).isoformat()
            default_params = json.dumps({"a": 1.2, "b": 3.0, "c": 0.0})
            conn.execute(
                """
                INSERT INTO equations (id, user_id, title, expression, a, b, c, params_json, updated_at)
                VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    DEFAULT_EQUATION_ID,
                    f"z = f(x, y) = {DEFAULT_EXPRESSION}",
                    DEFAULT_EXPRESSION,
                    1.2,
                    3.0,
                    0.0,
                    default_params,
                    now,
                ),
            )
        conn.commit()


def init_db() -> None:
    last_exc: Optional[Exception] = None
    for attempt in range(1, 6):
        try:
            _init_db_once()
            return
        except Exception as exc:
            last_exc = exc
            logger.warning("Database init attempt %d/5 failed: %s", attempt, exc)
            time.sleep(1.0)
    if last_exc is not None:
        raise last_exc


# ---------------------------------------------------------------------------
# Password Hashing & JWT Tokens
# ---------------------------------------------------------------------------

def hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    actual_salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        actual_salt.encode("utf-8"),
        200_000,
    )
    return dk.hex(), actual_salt


def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    computed_hash, _ = hash_password(password, salt)
    return hmac.compare_digest(computed_hash, stored_hash)


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    raw_key = f"eqk_{secrets.token_urlsafe(24)}"
    return raw_key, hash_api_key(raw_key), raw_key[:12]


def create_access_token(user_id: str, username: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "username": username,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=JWT_EXPIRE_HOURS)).timestamp()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> dict[str, Any]:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expirado. Inicie sessão novamente.",
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token de autenticação inválido.",
        )
    if payload.get("typ") == "share":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token de autenticação inválido.",
        )
    return payload


def create_share_token(
    equation_id: str,
    allowed_vars: list[str],
    expires_in_minutes: int = 30,
) -> tuple[str, str]:
    clamped_mins = max(1, min(int(expires_in_minutes), 1440))
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=clamped_mins)
    clean_vars = sorted({
        v.strip().lower()
        for v in allowed_vars
        if v.strip() and v.strip().lower() not in RESERVED_IDENTIFIERS
    })
    payload = {
        "typ": "share",
        "eq": equation_id,
        "vars": clean_vars,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
    return token, expires_at.isoformat()


def decode_share_token_info(token: str, expected_equation_id: str) -> tuple[list[str], Optional[int]]:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Link temporário expirado.",
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token de partilha inválido.",
        )
    if payload.get("typ") != "share" or payload.get("eq") != expected_equation_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Token de partilha não autorizado para esta equação.",
        )
    raw_vars = payload.get("vars")
    allowed = (
        [str(v).strip().lower() for v in raw_vars if str(v).strip()]
        if isinstance(raw_vars, list)
        else []
    )
    raw_exp = payload.get("exp")
    exp_ts = int(raw_exp) if isinstance(raw_exp, (int, float)) else None
    return allowed, exp_ts


def decode_share_token(token: str, expected_equation_id: str) -> list[str]:
    allowed, _ = decode_share_token_info(token, expected_equation_id)
    return allowed


def get_optional_user(authorization: Optional[str] = Header(default=None)) -> Optional[dict[str, Any]]:
    if not authorization:
        return None
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Cabeçalho Authorization inválido. Use: Bearer <token>",
        )
    payload = decode_token(parts[1])
    user_id = payload.get("sub")
    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT id, username, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Utilizador não encontrado.",
        )
    return dict(row)


def require_user(user: Optional[dict[str, Any]] = Depends(get_optional_user)) -> dict[str, Any]:
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Autenticação obrigatória para esta operação.",
        )
    return user


# ---------------------------------------------------------------------------
# Pydantic Schemas (Aligned with Android EquationModel & Auth DTOs)
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=40)
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    username: Optional[str] = None
    email: Optional[str] = None
    identifier: Optional[str] = None
    password: str = Field(..., min_length=1)


class UserResponse(BaseModel):
    id: str
    username: str
    email: str
    createdAt: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse
    api_key: Optional[str] = None


class ApiKeyResponse(BaseModel):
    api_key: str
    api_key_prefix: str


RESERVED_IDENTIFIERS = {
    "x", "y", "z", "pi", "e",
    "sin", "cos", "tan", "sqrt", "abs", "exp", "ln", "log",
    "floor", "ceil", "pdx", "pdy", "grad",
}


def extract_variables(expression: str) -> list[str]:
    """Extracts all parameter/variable names other than x, y, z, constants, and math functions."""
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9_]*", expression or "")
    found = {
        tok.lower()
        for tok in tokens
        if tok.lower() not in RESERVED_IDENTIFIERS
    }
    return sorted(found)


def build_effective_params(
    expression: str,
    params: Optional[dict[str, float]] = None,
    a: float = 1.0,
    b: float = 1.0,
    c: float = 0.0,
) -> dict[str, float]:
    normalized = {k.lower(): float(v) for k, v in (params or {}).items()}
    var_names = extract_variables(expression)
    if not var_names:
        return {}
    result: dict[str, float] = {}
    for name in var_names:
        if name in normalized:
            result[name] = normalized[name]
        elif name == "a":
            result[name] = float(a)
        elif name == "b":
            result[name] = float(b)
        elif name == "c":
            result[name] = float(c)
        else:
            result[name] = 1.0
    return result


class CreateEquationRequest(BaseModel):
    title: Optional[str] = None
    expression: str = Field(..., min_length=1)
    a: float = 1.0
    b: float = 1.0
    c: float = 0.0
    params: dict[str, float] = Field(default_factory=dict)


class UpdateEquationRequest(BaseModel):
    title: Optional[str] = None
    expression: str = Field(..., min_length=1)
    a: float = 1.0
    b: float = 1.0
    c: float = 0.0
    params: dict[str, float] = Field(default_factory=dict)


class UpdateVariablesRequest(BaseModel):
    variables: dict[str, float] = Field(default_factory=dict)
    api_key: Optional[str] = None
    share_token: Optional[str] = None


class SingleVariableUpdateRequest(BaseModel):
    value: float
    api_key: Optional[str] = None
    share_token: Optional[str] = None


class CreateShareTokenRequest(BaseModel):
    allowed_vars: Optional[list[str]] = None
    expires_in_minutes: int = Field(default=30, ge=1, le=1440)


class ShareTokenResponse(BaseModel):
    token: str
    equationId: str
    allowedVars: list[str]
    expiresAt: str


class EquationVariablesResponse(BaseModel):
    equationId: str
    title: str
    expression: str
    variables: dict[str, float]
    updatedAt: str


class EquationResponse(BaseModel):
    id: str
    title: str
    expression: str
    a: float
    b: float
    c: float
    params: dict[str, float] = Field(default_factory=dict)
    pointsOfInterest: list[dict[str, Any]] = []
    ownerId: Optional[str] = None
    updatedAt: str


def _parse_params_json(raw: Optional[str]) -> dict[str, float]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return {str(k).lower(): float(v) for k, v in parsed.items()}
    except Exception:
        pass
    return {}


def row_to_equation(row: Any) -> EquationResponse:
    raw_params = _parse_params_json(row["params_json"] if "params_json" in row.keys() else None)
    effective_params = build_effective_params(
        expression=row["expression"],
        params=raw_params,
        a=float(row["a"]),
        b=float(row["b"]),
        c=float(row["c"]),
    )
    return EquationResponse(
        id=row["id"],
        title=row["title"],
        expression=row["expression"],
        a=float(row["a"]),
        b=float(row["b"]),
        c=float(row["c"]),
        params=effective_params,
        pointsOfInterest=[],
        ownerId=row["user_id"],
        updatedAt=row["updated_at"],
    )


# ---------------------------------------------------------------------------
# Routes (Mounted at both "/" and "/api")
# ---------------------------------------------------------------------------

router = APIRouter()


class OcrRecognizeResponse(BaseModel):
    latex: str
    backend: str = ""
    latency_ms: Optional[float] = None
    confidence: Optional[float] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None


@router.get("/health")
def health_check() -> dict[str, str]:
    try:
        with closing(get_connection()) as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Base de dados indisponível: {exc}",
        ) from exc
    return {
        "status": "ok",
        "database": "postgresql" if USE_POSTGRES else "sqlite",
    }


@router.get("/ocr/health")
async def ocr_health_check() -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{OCR_SERVICE_URL}/health")
        if resp.status_code != 200:
            raise HTTPException(
                status_code=503,
                detail=f"Serviço de OCR devolveu estado {resp.status_code}.",
            )
        payload = resp.json()
        payload["reachable"] = True
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Serviço de OCR indisponível: {exc}",
        ) from exc

    if OCR_FALLBACK_URL:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                fb_resp = await client.get(f"{OCR_FALLBACK_URL}/health")
            if fb_resp.status_code == 200:
                fb_payload = fb_resp.json()
                fb_payload["reachable"] = True
            else:
                fb_payload = {"reachable": False, "status_code": fb_resp.status_code}
        except httpx.HTTPError as exc:
            fb_payload = {"reachable": False, "error": str(exc)}
        payload["fallback"] = fb_payload

    return payload


async def _call_ocr_service(
    url: str,
    sem: asyncio.Semaphore,
    filename: str,
    content: bytes,
    content_type: str,
) -> dict[str, Any]:
    try:
        async with sem:
            async with httpx.AsyncClient(timeout=OCR_TIMEOUT_SECONDS) as client:
                resp = await client.post(
                    f"{url}/predict",
                    files={"file": (filename, content, content_type)},
                )
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise HTTPException(
            status_code=503,
            detail="Serviço de OCR indisponível.",
        ) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="Tempo limite excedido no serviço de OCR.",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Erro de comunicação com o serviço de OCR: {exc}",
        ) from exc

    if resp.status_code != 200:
        detail = f"Erro no serviço de OCR ({resp.status_code})."
        try:
            err_json = resp.json()
            if isinstance(err_json, dict) and err_json.get("detail"):
                detail = str(err_json["detail"])
        except Exception:
            pass
        raise HTTPException(status_code=resp.status_code, detail=detail)

    return resp.json()


@router.post("/ocr/recognize", response_model=OcrRecognizeResponse)
async def recognize_equation(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Query("auto", pattern="^(auto|keras|qwen)$"),
    current_user: dict[str, Any] = Depends(require_user),
) -> OcrRecognizeResponse:
    _enforce_rate_limit("ocr", current_user["id"], max_requests=15, window_seconds=60)
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Ficheiro de imagem vazio.")
    if len(content) > OCR_MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Imagem demasiado grande (máx. 10 MB).")

    filename = file.filename or "equation.jpg"
    content_type = file.content_type or "image/jpeg"

    if mode == "qwen" and OCR_FALLBACK_URL:
        fb_data = await _call_ocr_service(
            OCR_FALLBACK_URL, _ocr_fallback_semaphore, filename, content, content_type
        )
        return OcrRecognizeResponse(
            latex=fb_data.get("latex", ""),
            backend=fb_data.get("backend", "qwen"),
            latency_ms=fb_data.get("latency_ms"),
            fallback_used=True,
            fallback_reason="forced_qwen",
        )

    data = await _call_ocr_service(
        OCR_SERVICE_URL, _ocr_semaphore, filename, content, content_type
    )

    if mode == "auto" and data.get("needs_fallback") and OCR_FALLBACK_URL:
        reason = data.get("fallback_reason")
        try:
            fb_data = await _call_ocr_service(
                OCR_FALLBACK_URL, _ocr_fallback_semaphore, filename, content, content_type
            )
            primary_ms = data.get("latency_ms") or 0.0
            fb_ms = fb_data.get("latency_ms") or 0.0
            return OcrRecognizeResponse(
                latex=fb_data.get("latex", ""),
                backend=fb_data.get("backend", "qwen"),
                latency_ms=round(primary_ms + fb_ms, 1),
                confidence=data.get("confidence"),
                fallback_used=True,
                fallback_reason=reason,
            )
        except HTTPException:
            if str(data.get("latex", "")).strip():
                return OcrRecognizeResponse(
                    latex=data.get("latex", ""),
                    backend=data.get("backend", ""),
                    latency_ms=data.get("latency_ms"),
                    confidence=data.get("confidence"),
                    fallback_used=False,
                    fallback_reason=f"fallback_failed:{reason}",
                )
            raise

    return OcrRecognizeResponse(
        latex=data.get("latex", ""),
        backend=data.get("backend", ""),
        latency_ms=data.get("latency_ms"),
        confidence=data.get("confidence"),
        fallback_used=False,
        fallback_reason=data.get("fallback_reason"),
    )


# --- Auth Endpoints ---

@router.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(request: Request, body: RegisterRequest) -> AuthResponse:
    _enforce_rate_limit("register", _get_client_ip(request), max_requests=5, window_seconds=60)
    username = body.username.strip()
    email = body.email.strip().lower()
    if "@" not in email:
        raise HTTPException(status_code=400, detail="Email inválido.")

    pwd_hash, salt = hash_password(body.password)
    raw_api_key, api_key_hash, api_key_prefix = generate_api_key()
    user_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    with closing(get_connection()) as conn:
        conflict = conn.execute(
            "SELECT id FROM users WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)",
            (username, email),
        ).fetchone()
        if conflict is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Nome de utilizador ou email já registado.",
            )

        conn.execute(
            """
            INSERT INTO users (id, username, email, password_hash, salt, api_key_hash, api_key_prefix, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, username, email, pwd_hash, salt, api_key_hash, api_key_prefix, now),
        )
        conn.commit()

    token = create_access_token(user_id=user_id, username=username)
    return AuthResponse(
        access_token=token,
        user=UserResponse(id=user_id, username=username, email=email, createdAt=now),
        api_key=raw_api_key,
    )


@router.post("/auth/login", response_model=AuthResponse)
def login(request: Request, body: LoginRequest) -> AuthResponse:
    _enforce_rate_limit("login", _get_client_ip(request), max_requests=10, window_seconds=60)
    login_id = (body.identifier or body.username or body.email or "").strip()
    if not login_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Forneça o nome de utilizador ou email.",
        )

    with closing(get_connection()) as conn:
        row = conn.execute(
            """
            SELECT id, username, email, password_hash, salt, created_at
            FROM users
            WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)
            """,
            (login_id, login_id),
        ).fetchone()

    if row is None or not verify_password(body.password, row["password_hash"], row["salt"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Credenciais inválidas.",
        )

    token = create_access_token(user_id=row["id"], username=row["username"])
    return AuthResponse(
        access_token=token,
        user=UserResponse(
            id=row["id"],
            username=row["username"],
            email=row["email"],
            createdAt=row["created_at"],
        ),
    )


@router.get("/auth/me", response_model=UserResponse)
def get_me(current_user: dict[str, Any] = Depends(require_user)) -> UserResponse:
    return UserResponse(
        id=current_user["id"],
        username=current_user["username"],
        email=current_user["email"],
        createdAt=current_user["created_at"],
    )


@router.post("/auth/api-key/rotate", response_model=ApiKeyResponse)
def rotate_api_key(current_user: dict[str, Any] = Depends(require_user)) -> ApiKeyResponse:
    raw_api_key, api_key_hash, api_key_prefix = generate_api_key()
    with closing(get_connection()) as conn:
        conn.execute(
            "UPDATE users SET api_key_hash = ?, api_key_prefix = ? WHERE id = ?",
            (api_key_hash, api_key_prefix, current_user["id"]),
        )
        conn.commit()
    return ApiKeyResponse(api_key=raw_api_key, api_key_prefix=api_key_prefix)

# --- Equations CRUD Endpoints ---

@router.get("/equations", response_model=list[EquationResponse])
def list_equations(
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> list[EquationResponse]:
    with closing(get_connection()) as conn:
        if current_user is not None:
            rows = conn.execute(
                """
                SELECT * FROM equations
                WHERE user_id = ? OR user_id IS NULL
                ORDER BY updated_at DESC
                """,
                (current_user["id"],),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM equations WHERE user_id IS NULL ORDER BY updated_at DESC"
            ).fetchall()
    return [row_to_equation(r) for r in rows]


def _verify_owner_or_api_key(
    conn: Any,
    row: Any,
    current_user: Optional[dict[str, Any]],
    api_key: Optional[str],
) -> None:
    if row["user_id"] is None:
        return
    if current_user is not None and row["user_id"] == current_user["id"]:
        return
    cleaned_key = (api_key or "").strip()
    if cleaned_key:
        owner = conn.execute(
            "SELECT api_key_hash FROM users WHERE id = ?",
            (row["user_id"],),
        ).fetchone()
        if owner is not None and owner["api_key_hash"]:
            if hmac.compare_digest(hash_api_key(cleaned_key), owner["api_key_hash"]):
                return
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="API key inválida.",
    )


@router.get("/equations/{equation_id}", response_model=EquationResponse)
def get_equation(
    equation_id: str,
    api_key: Optional[str] = Query(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> EquationResponse:
    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT * FROM equations WHERE id = ?",
            (equation_id,),
        ).fetchone()

        if row is None:
            raise HTTPException(status_code=404, detail="Equação não encontrada.")

        _verify_owner_or_api_key(conn, row, current_user, api_key or x_api_key)

    return row_to_equation(row)


@router.post("/equations", response_model=EquationResponse, status_code=status.HTTP_201_CREATED)
def create_equation(
    body: CreateEquationRequest,
    current_user: dict[str, Any] = Depends(require_user),
) -> EquationResponse:
    expr = body.expression.strip()
    title = (body.title or f"z = f(x, y) = {expr}").strip()
    eq_id = f"eq_{uuid.uuid4().hex[:10]}"
    now = datetime.now(timezone.utc).isoformat()
    effective_params = build_effective_params(expr, body.params, body.a, body.b, body.c)
    a_val = effective_params.get("a", body.a)
    b_val = effective_params.get("b", body.b)
    c_val = effective_params.get("c", body.c)

    with closing(get_connection()) as conn:
        conflict = conn.execute(
            "SELECT id FROM equations WHERE user_id = ? AND LOWER(title) = LOWER(?)",
            (current_user["id"], title),
        ).fetchone()
        if conflict is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Já existe uma equação com o nome '{title}'. Escolha outro nome.",
            )

        conn.execute(
            """
            INSERT INTO equations (id, user_id, title, expression, a, b, c, params_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eq_id,
                current_user["id"],
                title,
                expr,
                a_val,
                b_val,
                c_val,
                json.dumps(effective_params),
                now,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM equations WHERE id = ?", (eq_id,)).fetchone()

    return row_to_equation(row)


@router.put("/equations/{equation_id}", response_model=EquationResponse)
@router.patch("/equations/{equation_id}", response_model=EquationResponse)
def update_equation(
    equation_id: str,
    body: UpdateEquationRequest,
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> EquationResponse:
    expr = body.expression.strip()
    now = datetime.now(timezone.utc).isoformat()
    effective_params = build_effective_params(expr, body.params, body.a, body.b, body.c)
    a_val = effective_params.get("a", body.a)
    b_val = effective_params.get("b", body.b)
    c_val = effective_params.get("c", body.c)

    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT * FROM equations WHERE id = ?",
            (equation_id,),
        ).fetchone()

        if row is None:
            if current_user is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Autenticação obrigatória para criar equações.",
                )
            title = (body.title or f"z = f(x, y) = {expr}").strip()
            conn.execute(
                """
                INSERT INTO equations (id, user_id, title, expression, a, b, c, params_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    equation_id,
                    current_user["id"],
                    title,
                    expr,
                    a_val,
                    b_val,
                    c_val,
                    json.dumps(effective_params),
                    now,
                ),
            )
            conn.commit()
            created = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()
            return row_to_equation(created)

        if row["user_id"] is not None:
            if current_user is None or row["user_id"] != current_user["id"]:
                raise HTTPException(status_code=403, detail="Sem permissão para editar esta equação.")

        title = body.title.strip() if (body.title and body.title.strip()) else row["title"]
        if row["user_id"] is not None:
            conflict = conn.execute(
                "SELECT id FROM equations WHERE user_id = ? AND LOWER(title) = LOWER(?) AND id != ?",
                (row["user_id"], title, equation_id),
            ).fetchone()
            if conflict is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Já existe uma equação com o nome '{title}'. Escolha outro nome.",
                )

        conn.execute(
            """
            UPDATE equations
            SET title = ?, expression = ?, a = ?, b = ?, c = ?, params_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (title, expr, a_val, b_val, c_val, json.dumps(effective_params), now, equation_id),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()

    return row_to_equation(updated)


# --- Dynamic Non-(x, y) Variables Control API ---

def _get_equation_for_variable_access(
    conn: Any,
    equation_id: str,
    current_user: Optional[dict[str, Any]],
    api_key: Optional[str],
) -> Any:
    row = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Equação não encontrada.")
    _verify_owner_or_api_key(conn, row, current_user, api_key)
    return row


@router.get("/equations/{equation_id}/variables", response_model=EquationVariablesResponse)
def get_equation_variables(
    equation_id: str,
    api_key: Optional[str] = Query(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> EquationVariablesResponse:
    with closing(get_connection()) as conn:
        row = _get_equation_for_variable_access(conn, equation_id, current_user, api_key or x_api_key)
    eq = row_to_equation(row)
    return EquationVariablesResponse(
        equationId=eq.id,
        title=eq.title,
        expression=eq.expression,
        variables=eq.params,
        updatedAt=eq.updatedAt,
    )


@router.post("/equations/{equation_id}/share", response_model=ShareTokenResponse)
def create_equation_share_token(
    equation_id: str,
    body: CreateShareTokenRequest,
    current_user: dict[str, Any] = Depends(require_user),
) -> ShareTokenResponse:
    with closing(get_connection()) as conn:
        row = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Equação não encontrada.")
    if row["user_id"] is not None and row["user_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="Sem permissão para partilhar esta equação.")

    eq = row_to_equation(row)
    if body.allowed_vars is not None:
        requested = {v.strip().lower() for v in body.allowed_vars if v.strip()}
        effective_vars = [k for k in eq.params.keys() if k.lower() in requested]
    else:
        effective_vars = list(eq.params.keys())

    token, expires_at = create_share_token(eq.id, effective_vars, body.expires_in_minutes)
    return ShareTokenResponse(
        token=token,
        equationId=eq.id,
        allowedVars=effective_vars,
        expiresAt=expires_at,
    )


def _apply_variable_updates(
    equation_id: str,
    updates: dict[str, float],
    current_user: Optional[dict[str, Any]],
    api_key: Optional[str],
    share_token: Optional[str] = None,
) -> EquationResponse:
    now = datetime.now(timezone.utc).isoformat()
    with closing(get_connection()) as conn:
        row = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Equação não encontrada.")

        cleaned_share = (share_token or "").strip()
        allowed_vars_set: Optional[set[str]] = None
        if cleaned_share:
            allowed_vars_set = set(decode_share_token(cleaned_share, row["id"]))
        else:
            _verify_owner_or_api_key(conn, row, current_user, api_key)

        eq = row_to_equation(row)
        merged = dict(eq.params)
        for k, v in updates.items():
            key = k.strip().lower()
            if not key or key in RESERVED_IDENTIFIERS:
                continue
            if allowed_vars_set is not None and key not in allowed_vars_set:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Sem permissão para alterar a variável '{key}'.",
                )
            val = float(v)
            if not math.isfinite(val):
                raise HTTPException(
                    status_code=400,
                    detail=f"Valor inválido para a variável '{key}'.",
                )
            merged[key] = val

        a_val = merged.get("a", eq.a)
        b_val = merged.get("b", eq.b)
        c_val = merged.get("c", eq.c)
        conn.execute(
            """
            UPDATE equations
            SET a = ?, b = ?, c = ?, params_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (a_val, b_val, c_val, json.dumps(merged), now, equation_id),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()
    return row_to_equation(updated)


@router.patch("/equations/{equation_id}/variables", response_model=EquationResponse)
@router.put("/equations/{equation_id}/variables", response_model=EquationResponse)
def update_equation_variables(
    equation_id: str,
    body: UpdateVariablesRequest,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_share_token: Optional[str] = Header(default=None, alias="X-Share-Token"),
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> EquationResponse:
    return _apply_variable_updates(
        equation_id,
        body.variables,
        current_user,
        body.api_key or x_api_key,
        share_token=body.share_token or x_share_token,
    )


@router.patch("/equations/{equation_id}/variables/{var_name}", response_model=EquationResponse)
@router.put("/equations/{equation_id}/variables/{var_name}", response_model=EquationResponse)
def update_single_equation_variable(
    equation_id: str,
    var_name: str,
    body: SingleVariableUpdateRequest,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_share_token: Optional[str] = Header(default=None, alias="X-Share-Token"),
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> EquationResponse:
    clean_name = var_name.strip().lower()
    if not clean_name or clean_name in RESERVED_IDENTIFIERS:
        raise HTTPException(
            status_code=400,
            detail=f"A variável '{var_name}' não pode ser alterada.",
        )
    if not math.isfinite(body.value):
        raise HTTPException(
            status_code=400,
            detail=f"Valor inválido para a variável '{var_name}'.",
        )
    return _apply_variable_updates(
        equation_id,
        {clean_name: body.value},
        current_user,
        body.api_key or x_api_key,
        share_token=body.share_token or x_share_token,
    )


def _parse_vars_query(vars_param: Optional[str]) -> Optional[list[str]]:
    if vars_param is None:
        return None
    return [v.strip().lower() for v in vars_param.split(",") if v.strip()]


@router.get("/equations/{equation_id}/control", response_class=HTMLResponse)
def equation_variables_control_page(
    equation_id: str,
    token: Optional[str] = Query(default=None),
    api_key: Optional[str] = Query(default=None),
    vars: Optional[str] = Query(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> HTMLResponse:
    cleaned_share = (token or "").strip()
    if cleaned_share:
        with closing(get_connection()) as conn:
            row = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Equação não encontrada.")
        allowed_vars, exp_ts = decode_share_token_info(cleaned_share, row["id"])
        return _render_control_html(
            row_to_equation(row),
            initial_api_key="",
            allowed_vars=allowed_vars,
            share_token=cleaned_share,
            share_exp_ts=exp_ts,
        )

    effective_key = api_key or x_api_key
    with closing(get_connection()) as conn:
        row = _get_equation_for_variable_access(conn, equation_id, current_user, effective_key)
    return _render_control_html(
        row_to_equation(row),
        effective_key or "",
        allowed_vars=_parse_vars_query(vars),
    )


def _render_control_html(
    eq: EquationResponse,
    initial_api_key: str = "",
    allowed_vars: Optional[list[str]] = None,
    share_token: str = "",
    share_exp_ts: Optional[int] = None,
) -> HTMLResponse:
    safe_title = html.escape(eq.title)
    safe_expr = html.escape(eq.expression)
    if allowed_vars is not None:
        allowed_set = {a.lower() for a in allowed_vars}
        filtered_params = {k: v for k, v in eq.params.items() if k.lower() in allowed_set}
    else:
        filtered_params = dict(eq.params)
    vars_json = json.dumps(filtered_params)
    empty_msg = (
        "Nenhuma variável selecionada para controlo remoto."
        if allowed_vars is not None
        else "Esta equação não tem variáveis além de x e y."
    )
    is_shared = bool(share_token)
    auth_box_html = (
        '<div id="expiryBadge" class="status" style="margin-top:.75rem;color:#38bdf8;">Acesso temporário restrito</div>'
        if is_shared
        else f'<input id="apiKeyInput" class="keybox" type="password" placeholder="API Key (eqk_...)" value="{html.escape(initial_api_key)}" />'
    )
    share_exp_ms_js = str(share_exp_ts * 1000) if share_exp_ts is not None else "null"
    server_now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    page = f"""<!DOCTYPE html>
<html lang="pt">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Controlo 3D — {safe_title}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 560px; margin: 2rem auto; padding: 0 1rem; background: #11141a; color: #f1f5f9; }}
    .card {{ background: #1c222d; border-radius: 14px; padding: 1.25rem; box-shadow: 0 6px 20px rgba(0,0,0,.35); }}
    .expr {{ font-family: monospace; background: #0f131a; padding: .65rem .85rem; border-radius: 8px; overflow-x: auto; color: #7dd3fc; }}
    .row {{ display: grid; grid-template-columns: 60px 1fr 84px; gap: .75rem; align-items: center; margin-top: 1rem; }}
    input[type=number], input[type=password] {{ background: #0f131a; color: #fff; border: 1px solid #334155; border-radius: 6px; padding: .4rem; }}
    .keybox {{ width: 100%; box-sizing: border-box; margin-top: .75rem; }}
    .status {{ margin-top: 1rem; font-size: .85rem; color: #94a3b8; }}
  </style>
</head>
<body>
  <div class="card">
    <h2>{safe_title}</h2>
    <div class="expr">z = f(x, y) = {safe_expr}</div>
    {auth_box_html}
    <div id="controls"></div>
    <div id="status" class="status">Pronto</div>
  </div>
  <script>
    const eqId = {json.dumps(eq.id)};
    const vars = {vars_json};
    const shareToken = {json.dumps(share_token)};
    const shareExpMs = {share_exp_ms_js};
    const serverNowMs = {server_now_ms};
    const clockOffsetMs = serverNowMs - Date.now();
    const apiPrefix = window.location.pathname.startsWith('/api/') ? '/api' : '';
    const root = document.getElementById('controls');
    const statusEl = document.getElementById('status');
    const apiKeyInput = document.getElementById('apiKeyInput');
    const expiryBadge = document.getElementById('expiryBadge');
    let countdownTimer = null;
    function formatRemaining(secs) {{
      const h = Math.floor(secs / 3600);
      const m = Math.floor((secs % 3600) / 60);
      const s = secs % 60;
      const pad = (n) => String(n).padStart(2, '0');
      return h > 0 ? `${{pad(h)}}:${{pad(m)}}:${{pad(s)}}` : `${{pad(m)}}:${{pad(s)}}`;
    }}
    function markExpired() {{
      if (expiryBadge) {{
        expiryBadge.textContent = 'Link temporário expirado';
        expiryBadge.style.color = '#f87171';
      }}
      root.querySelectorAll('input').forEach((el) => {{ el.disabled = true; }});
      if (countdownTimer) {{
        clearInterval(countdownTimer);
        countdownTimer = null;
      }}
    }}
    function updateCountdown() {{
      if (!expiryBadge || !shareExpMs) return;
      const remaining = Math.max(0, Math.floor((shareExpMs - (Date.now() + clockOffsetMs)) / 1000));
      if (remaining === 0) {{
        markExpired();
        return;
      }}
      expiryBadge.textContent = 'Acesso temporário restrito — Tempo restante: ' + formatRemaining(remaining);
      expiryBadge.style.color = remaining <= 60 ? '#fbbf24' : '#38bdf8';
    }}
    if (expiryBadge && shareExpMs) {{
      updateCountdown();
      countdownTimer = setInterval(updateCountdown, 1000);
    }}
    let timer = null;
    function pushUpdates() {{
      clearTimeout(timer);
      timer = setTimeout(async () => {{
        statusEl.textContent = 'A atualizar...';
        try {{
          const payload = shareToken
            ? {{ share_token: shareToken, variables: vars }}
            : {{ api_key: apiKeyInput ? apiKeyInput.value.trim() : '', variables: vars }};
          const res = await fetch(apiPrefix + '/equations/' + encodeURIComponent(eqId) + '/variables', {{
            method: 'PATCH',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify(payload)
          }});
          if (res.status === 401 && shareToken) {{
            markExpired();
            statusEl.textContent = 'Link temporário expirado';
          }} else {{
            statusEl.textContent = res.ok ? 'Atualizado (' + new Date().toLocaleTimeString() + ')' : 'Erro: ' + res.status;
          }}
        }} catch (e) {{
          statusEl.textContent = 'Erro de ligação ao servidor';
        }}
      }}, 80);
    }}
    const emptyMsg = {json.dumps(empty_msg)};
    const keys = Object.keys(vars);
    if (keys.length === 0) {{
      const p = document.createElement('p');
      p.className = 'status';
      p.textContent = emptyMsg;
      root.appendChild(p);
    }} else {{
      keys.forEach((k) => {{
        const row = document.createElement('div');
        row.className = 'row';
        const val = Number(vars[k]);
        const range = document.createElement('input');
        range.type = 'range'; range.min = Math.min(-10, val - 5); range.max = Math.max(10, val + 5); range.step = 0.1; range.value = val;
        const num = document.createElement('input');
        num.type = 'number'; num.step = 'any'; num.value = val;
        range.oninput = () => {{ vars[k] = parseFloat(range.value); num.value = range.value; pushUpdates(); }};
        num.oninput = () => {{
          const n = parseFloat(num.value);
          if (!Number.isNaN(n)) {{
            vars[k] = n;
            if (n < Number(range.min)) range.min = n - 5;
            if (n > Number(range.max)) range.max = n + 5;
            range.value = n;
            pushUpdates();
          }}
        }};
        const lbl = document.createElement('strong');
        lbl.textContent = k;
        row.append(lbl, range, num);
        root.appendChild(row);
      }});
    }}
  </script>
</body>
</html>"""
    return HTMLResponse(content=page)


def _get_equation_by_username_and_name(
    conn: Any,
    username: str,
    equation_name: str,
    current_user: Optional[dict[str, Any]],
    api_key: Optional[str],
) -> Any:
    row = conn.execute(
        """
        SELECT e.* FROM equations e
        JOIN users u ON e.user_id = u.id
        WHERE LOWER(u.username) = LOWER(?) AND LOWER(e.title) = LOWER(?)
        """,
        (username.strip(), equation_name.strip()),
    ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Equação '{equation_name}' não encontrada para o utilizador '{username}'.",
        )
    _verify_owner_or_api_key(conn, row, current_user, api_key)
    return row


@router.get("/users/{username}/equations/{equation_name}/variables", response_model=EquationVariablesResponse)
@router.get("/{username}/{equation_name}/variables", response_model=EquationVariablesResponse)
def get_equation_variables_by_name(
    username: str,
    equation_name: str,
    api_key: Optional[str] = Query(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> EquationVariablesResponse:
    with closing(get_connection()) as conn:
        row = _get_equation_by_username_and_name(conn, username, equation_name, current_user, api_key or x_api_key)
    eq = row_to_equation(row)
    return EquationVariablesResponse(
        equationId=eq.id,
        title=eq.title,
        expression=eq.expression,
        variables=eq.params,
        updatedAt=eq.updatedAt,
    )


@router.patch("/users/{username}/equations/{equation_name}/variables", response_model=EquationResponse)
@router.put("/users/{username}/equations/{equation_name}/variables", response_model=EquationResponse)
@router.patch("/{username}/{equation_name}/variables", response_model=EquationResponse)
@router.put("/{username}/{equation_name}/variables", response_model=EquationResponse)
def update_equation_variables_by_name(
    username: str,
    equation_name: str,
    body: UpdateVariablesRequest,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_share_token: Optional[str] = Header(default=None, alias="X-Share-Token"),
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> EquationResponse:
    effective_share = body.share_token or x_share_token
    if (effective_share or "").strip():
        with closing(get_connection()) as conn:
            row = conn.execute(
                """
                SELECT e.* FROM equations e
                JOIN users u ON e.user_id = u.id
                WHERE LOWER(u.username) = LOWER(?) AND LOWER(e.title) = LOWER(?)
                """,
                (username.strip(), equation_name.strip()),
            ).fetchone()
        if row is None:
            raise HTTPException(
                status_code=404,
                detail=f"Equação '{equation_name}' não encontrada para o utilizador '{username}'.",
            )
        return _apply_variable_updates(
            row["id"],
            body.variables,
            current_user,
            None,
            share_token=effective_share,
        )

    effective_key = body.api_key or x_api_key
    with closing(get_connection()) as conn:
        row = _get_equation_by_username_and_name(conn, username, equation_name, current_user, effective_key)
    return _apply_variable_updates(row["id"], body.variables, current_user, effective_key)


@router.patch("/users/{username}/equations/{equation_name}/variables/{var_name}", response_model=EquationResponse)
@router.put("/users/{username}/equations/{equation_name}/variables/{var_name}", response_model=EquationResponse)
@router.patch("/{username}/{equation_name}/variables/{var_name}", response_model=EquationResponse)
@router.put("/{username}/{equation_name}/variables/{var_name}", response_model=EquationResponse)
def update_single_equation_variable_by_name(
    username: str,
    equation_name: str,
    var_name: str,
    body: SingleVariableUpdateRequest,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_share_token: Optional[str] = Header(default=None, alias="X-Share-Token"),
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> EquationResponse:
    clean_name = var_name.strip().lower()
    if not clean_name or clean_name in RESERVED_IDENTIFIERS:
        raise HTTPException(
            status_code=400,
            detail=f"A variável '{var_name}' não pode ser alterada.",
        )
    if not math.isfinite(body.value):
        raise HTTPException(
            status_code=400,
            detail=f"Valor inválido para a variável '{var_name}'.",
        )
    effective_share = body.share_token or x_share_token
    if (effective_share or "").strip():
        with closing(get_connection()) as conn:
            row = conn.execute(
                """
                SELECT e.* FROM equations e
                JOIN users u ON e.user_id = u.id
                WHERE LOWER(u.username) = LOWER(?) AND LOWER(e.title) = LOWER(?)
                """,
                (username.strip(), equation_name.strip()),
            ).fetchone()
        if row is None:
            raise HTTPException(
                status_code=404,
                detail=f"Equação '{equation_name}' não encontrada para o utilizador '{username}'.",
            )
        return _apply_variable_updates(
            row["id"],
            {clean_name: body.value},
            current_user,
            None,
            share_token=effective_share,
        )

    effective_key = body.api_key or x_api_key
    with closing(get_connection()) as conn:
        row = _get_equation_by_username_and_name(conn, username, equation_name, current_user, effective_key)
    return _apply_variable_updates(row["id"], {clean_name: body.value}, current_user, effective_key)


@router.get("/users/{username}/equations/{equation_name}/control", response_class=HTMLResponse)
@router.get("/{username}/{equation_name}/control", response_class=HTMLResponse)
def equation_variables_control_page_by_name(
    username: str,
    equation_name: str,
    token: Optional[str] = Query(default=None),
    api_key: Optional[str] = Query(default=None),
    vars: Optional[str] = Query(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> HTMLResponse:
    cleaned_share = (token or "").strip()
    if cleaned_share:
        with closing(get_connection()) as conn:
            row = conn.execute(
                """
                SELECT e.* FROM equations e
                JOIN users u ON e.user_id = u.id
                WHERE LOWER(u.username) = LOWER(?) AND LOWER(e.title) = LOWER(?)
                """,
                (username.strip(), equation_name.strip()),
            ).fetchone()
        if row is None:
            raise HTTPException(
                status_code=404,
                detail=f"Equação '{equation_name}' não encontrada para o utilizador '{username}'.",
            )
        allowed_vars, exp_ts = decode_share_token_info(cleaned_share, row["id"])
        return _render_control_html(
            row_to_equation(row),
            initial_api_key="",
            allowed_vars=allowed_vars,
            share_token=cleaned_share,
            share_exp_ts=exp_ts,
        )

    effective_key = api_key or x_api_key
    with closing(get_connection()) as conn:
        row = _get_equation_by_username_and_name(conn, username, equation_name, current_user, effective_key)
    return _render_control_html(
        row_to_equation(row),
        effective_key or "",
        allowed_vars=_parse_vars_query(vars),
    )


@router.delete("/equations/{equation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_equation(
    equation_id: str,
    current_user: dict[str, Any] = Depends(require_user),
) -> None:
    if equation_id == DEFAULT_EQUATION_ID:
        raise HTTPException(status_code=400, detail="A equação padrão não pode ser eliminada.")

    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT user_id FROM equations WHERE id = ?",
            (equation_id,),
        ).fetchone()

        if row is None:
            raise HTTPException(status_code=404, detail="Equação não encontrada.")
        if row["user_id"] != current_user["id"]:
            raise HTTPException(status_code=403, detail="Sem permissão para eliminar esta equação.")

        conn.execute("DELETE FROM equations WHERE id = ?", (equation_id,))
        conn.commit()


app.include_router(router)
app.include_router(router, prefix="/api")