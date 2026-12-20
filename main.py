import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager, closing
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import html
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import threading
import time
from typing import Any, Optional
import uuid

try:
    import psutil
    psutil.cpu_percent(interval=None)
except ImportError:
    psutil = None

from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
import httpx
import jwt
from pydantic import BaseModel, Field

from pde_solver import UnsupportedPdeError, detect_and_parse_pde, is_pde_latex, solve_pde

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
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "").strip()
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin").strip()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin")
if USE_POSTGRES and ADMIN_PASSWORD == "admin":
    logger.warning("ADMIN_PASSWORD is set to the default 'admin'; change it in .env for production.")
CORS_ALLOW_ORIGINS_RAW = os.getenv("CORS_ALLOW_ORIGINS", "*").strip()
CORS_ALLOW_ORIGINS = (
    ["*"]
    if not CORS_ALLOW_ORIGINS_RAW or CORS_ALLOW_ORIGINS_RAW == "*"
    else [o.strip() for o in CORS_ALLOW_ORIGINS_RAW.split(",") if o.strip()]
)
_ocr_semaphore = asyncio.Semaphore(max(1, OCR_MAX_CONCURRENCY))
_ocr_fallback_semaphore = asyncio.Semaphore(OCR_FALLBACK_CONCURRENCY)

_rate_limit_lock = threading.Lock()
_rate_limit_buckets: dict[tuple[str, str], deque[float]] = defaultdict(deque)


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        # Use the rightmost IP appended by the trusted reverse proxy (Caddy), never client-spoofed leftmost IPs.
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(bucket: str, key: str, max_requests: int, window_seconds: int) -> None:
    now = time.monotonic()
    cutoff = now - window_seconds
    with _rate_limit_lock:
        if len(_rate_limit_buckets) > 2000:
            stale_cutoff = now - 3600.0
            stale_keys = [
                k for k, dq in _rate_limit_buckets.items()
                if not dq or dq[-1] < stale_cutoff
            ]
            for k in stale_keys:
                del _rate_limit_buckets[k]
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
    allow_origins=CORS_ALLOW_ORIGINS,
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
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS equation_variables (
                equation_id TEXT NOT NULL,
                name TEXT NOT NULL,
                value DOUBLE PRECISION NOT NULL,
                PRIMARY KEY (equation_id, name),
                FOREIGN KEY (equation_id) REFERENCES equations(id) ON DELETE CASCADE
            )
            """
        )

        # Safe migration for existing users & equations tables
        if USE_POSTGRES:
            conn.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS api_key_hash TEXT NULL")
            conn.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS api_key_prefix TEXT NULL")
            eq_cols = {
                row["column_name"]
                for row in conn.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = 'public' AND table_name = 'equations'
                    """
                ).fetchall()
            }
        else:
            user_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(users)").fetchall()
            }
            if "api_key_hash" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN api_key_hash TEXT NULL")
            if "api_key_prefix" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN api_key_prefix TEXT NULL")

            eq_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(equations)").fetchall()
            }

        legacy_cols = [c for c in ("a", "b", "c", "params_json") if c in eq_cols]
        if legacy_cols:
            select_cols = ", ".join(["id", "expression", *legacy_cols])
            legacy_rows = conn.execute(f"SELECT {select_cols} FROM equations").fetchall()
            for r in legacy_rows:
                raw_params = (
                    _parse_params_json(r["params_json"])
                    if "params_json" in legacy_cols
                    else {}
                )
                a_val = float(r["a"]) if "a" in legacy_cols and r["a"] is not None else 1.0
                b_val = float(r["b"]) if "b" in legacy_cols and r["b"] is not None else 1.0
                c_val = float(r["c"]) if "c" in legacy_cols and r["c"] is not None else 0.0
                effective = build_effective_params(
                    r["expression"],
                    raw_params,
                    a_val,
                    b_val,
                    c_val,
                )
                for var_name, var_val in sorted(effective.items()):
                    conn.execute(
                        """
                        INSERT INTO equation_variables (equation_id, name, value)
                        VALUES (?, ?, ?)
                        ON CONFLICT(equation_id, name) DO NOTHING
                        """,
                        (r["id"], str(var_name).lower(), float(var_val)),
                    )
            if USE_POSTGRES:
                drop_clauses = ", ".join(f"DROP COLUMN IF EXISTS {col}" for col in legacy_cols)
                conn.execute(f"ALTER TABLE equations {drop_clauses}")
            else:
                for col in legacy_cols:
                    conn.execute(f"ALTER TABLE equations DROP COLUMN {col}")

        # Seed default equation 'eq_1' so EquationApiService.getEquation("eq_1") works immediately
        existing = conn.execute(
            "SELECT id FROM equations WHERE id = ?",
            (DEFAULT_EQUATION_ID,)
        ).fetchone()

        if existing is None:
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO equations (id, user_id, title, expression, updated_at)
                VALUES (?, NULL, ?, ?, ?)
                """,
                (
                    DEFAULT_EQUATION_ID,
                    f"z = f(x, y) = {DEFAULT_EXPRESSION}",
                    DEFAULT_EXPRESSION,
                    now,
                ),
            )
            _replace_equation_variables(
                conn,
                DEFAULT_EQUATION_ID,
                {"a": 1.2, "b": 3.0, "c": 0.0},
            )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ocr_logs (
                id TEXT PRIMARY KEY,
                user_id TEXT NULL,
                requested_mode TEXT NOT NULL,
                backend TEXT NOT NULL,
                fallback_used INTEGER NOT NULL DEFAULT 0,
                fallback_reason TEXT NULL,
                confidence DOUBLE PRECISION NULL,
                min_token_prob DOUBLE PRECISION NULL,
                latex TEXT NULL,
                latency_ms DOUBLE PRECISION NULL,
                success INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            )
            """
        )
        if USE_POSTGRES:
            conn.execute("ALTER TABLE ocr_logs ADD COLUMN IF NOT EXISTS min_token_prob DOUBLE PRECISION NULL")
            conn.execute("ALTER TABLE ocr_logs ADD COLUMN IF NOT EXISTS latex TEXT NULL")
        else:
            ocr_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(ocr_logs)").fetchall()
            }
            if "min_token_prob" not in ocr_cols:
                conn.execute("ALTER TABLE ocr_logs ADD COLUMN min_token_prob DOUBLE PRECISION NULL")
            if "latex" not in ocr_cols:
                conn.execute("ALTER TABLE ocr_logs ADD COLUMN latex TEXT NULL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS system_config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pipeline_telemetry (
                id TEXT PRIMARY KEY,
                user_id TEXT NULL,
                source TEXT NOT NULL DEFAULT 'android',
                expression_type TEXT NOT NULL DEFAULT 'explicit',
                pde_type TEXT NULL,
                hmer_ms DOUBLE PRECISION NULL,
                pde_solve_ms DOUBLE PRECISION NULL,
                mesh_render_ms DOUBLE PRECISION NULL,
                total_ms DOUBLE PRECISION NULL,
                device_model TEXT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        now_cfg = datetime.now(timezone.utc).isoformat()
        default_cfg = {
            "ocr_default_mode": "auto",
            "keras_fallback_mean_prob": "0.82",
            "keras_fallback_min_prob": "0.30",
            "keras_max_hw_ratio": "0.0",
            "ocr_rate_limit_per_min": "15",
        }
        for cfg_key, cfg_val in default_cfg.items():
            conn.execute(
                """
                INSERT INTO system_config (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO NOTHING
                """,
                (cfg_key, cfg_val, now_cfg),
            )

        conn.commit()


_DEFAULT_SYSTEM_CONFIG: dict[str, Any] = {
    "ocr_default_mode": "auto",
    "keras_fallback_mean_prob": 0.82,
    "keras_fallback_min_prob": 0.30,
    "keras_max_hw_ratio": 0.0,
    "ocr_rate_limit_per_min": 15,
    "keras_beam_size": 6,
    "keras_use_tta": True,
    "keras_clean_rgb": True,
    "keras_min_workers": 1,
    "keras_max_workers": 4,
    "keras_idle_timeout_s": 120,
    "qwen_num_beams": 1,
    "qwen_max_new_tokens": 128,
    "qwen_repetition_penalty": 1.05,
    "qwen_clean_rgb": False,
}


def get_system_config() -> dict[str, Any]:
    cfg = dict(_DEFAULT_SYSTEM_CONFIG)
    try:
        with closing(get_connection()) as conn:
            rows = conn.execute("SELECT key, value FROM system_config").fetchall()
        raw_map = {row["key"]: row["value"] for row in rows}
        if raw_map.get("ocr_default_mode") in {"auto", "keras", "qwen"}:
            cfg["ocr_default_mode"] = raw_map["ocr_default_mode"]
        for fkey in ("keras_fallback_mean_prob", "keras_fallback_min_prob", "keras_max_hw_ratio"):
            if fkey in raw_map:
                cfg[fkey] = float(raw_map[fkey])
        if "ocr_rate_limit_per_min" in raw_map:
            cfg["ocr_rate_limit_per_min"] = max(1, int(float(raw_map["ocr_rate_limit_per_min"])))
        if "keras_beam_size" in raw_map:
            cfg["keras_beam_size"] = max(1, min(16, int(float(raw_map["keras_beam_size"]))))
        if "keras_min_workers" in raw_map:
            cfg["keras_min_workers"] = max(1, min(6, int(float(raw_map["keras_min_workers"]))))
        if "keras_max_workers" in raw_map:
            cfg["keras_max_workers"] = max(cfg["keras_min_workers"], min(6, int(float(raw_map["keras_max_workers"]))))
        elif cfg["keras_max_workers"] < cfg["keras_min_workers"]:
            cfg["keras_max_workers"] = cfg["keras_min_workers"]
        if "keras_idle_timeout_s" in raw_map:
            cfg["keras_idle_timeout_s"] = max(15, min(3600, int(float(raw_map["keras_idle_timeout_s"]))))
        if "qwen_num_beams" in raw_map:
            cfg["qwen_num_beams"] = max(1, min(8, int(float(raw_map["qwen_num_beams"]))))
        if "qwen_max_new_tokens" in raw_map:
            cfg["qwen_max_new_tokens"] = max(16, min(512, int(float(raw_map["qwen_max_new_tokens"]))))
        if "qwen_repetition_penalty" in raw_map:
            cfg["qwen_repetition_penalty"] = max(1.0, min(2.0, float(raw_map["qwen_repetition_penalty"])))
        for bkey in ("keras_use_tta", "keras_clean_rgb", "qwen_clean_rgb"):
            if bkey in raw_map:
                cfg[bkey] = str(raw_map[bkey]).strip().lower() in {"1", "true", "yes", "on"}
    except Exception as exc:
        logger.warning("Failed to load system_config, using defaults: %s", exc)
    return cfg


def update_system_config(updates: dict[str, Any]) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    with closing(get_connection()) as conn:
        for key, value in updates.items():
            if value is None or key not in _DEFAULT_SYSTEM_CONFIG:
                continue
            conn.execute(
                """
                INSERT INTO system_config (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, str(value), now),
            )
        conn.commit()
    return get_system_config()


def log_ocr_event(
    user_id: Optional[str],
    requested_mode: str,
    backend: str,
    fallback_used: bool,
    fallback_reason: Optional[str],
    confidence: Optional[float],
    latency_ms: Optional[float],
    success: bool = True,
    min_token_prob: Optional[float] = None,
    latex: Optional[str] = None,
) -> None:
    clean_latex = (latex[:500] if latex is not None else None)
    try:
        with closing(get_connection()) as conn:
            conn.execute(
                """
                INSERT INTO ocr_logs (
                    id, user_id, requested_mode, backend, fallback_used,
                    fallback_reason, confidence, min_token_prob, latex, latency_ms, success, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"ocr_{uuid.uuid4().hex[:12]}",
                    user_id,
                    requested_mode,
                    backend,
                    1 if fallback_used else 0,
                    fallback_reason,
                    confidence,
                    min_token_prob,
                    clean_latex,
                    latency_ms,
                    1 if success else 0,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
    except Exception as exc:
        logger.warning("Failed to log OCR event: %s", exc)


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
        "typ": "access",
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
    if payload.get("typ") in {"share", "admin"} or payload.get("role") == "admin":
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


def create_admin_token(username: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "typ": "admin",
        "sub": username,
        "role": "admin",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=12)).timestamp()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def require_admin(
    authorization: Optional[str] = Header(default=None),
    x_admin_token: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    if ADMIN_TOKEN and x_admin_token and hmac.compare_digest(x_admin_token.strip(), ADMIN_TOKEN):
        return {"id": "admin_token", "username": "admin"}
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Autenticação de administrador obrigatória.",
        )
    token = authorization.removeprefix("Bearer ").strip()
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token de administrador inválido ou expirado.",
        ) from exc
    if payload.get("role") != "admin" or payload.get("typ") not in {None, "admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Acesso restrito ao administrador.",
        )
    return {"id": "admin", "username": str(payload.get("sub") or ADMIN_USERNAME)}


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
    if is_pde_latex(expression or ""):
        try:
            parsed = detect_and_parse_pde(expression)
            return sorted(str(k).lower() for k in parsed["params"].keys())
        except UnsupportedPdeError:
            return []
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
    normalized = {k.lower(): float(v) for k, v in (params or {}).items() if v is not None and math.isfinite(float(v))}
    if is_pde_latex(expression or ""):
        try:
            parsed = detect_and_parse_pde(expression)
            result: dict[str, float] = {}
            for name, default_val in sorted(parsed["params"].items()):
                key = str(name).lower()
                if key in normalized:
                    result[key] = normalized[key]
                else:
                    result[key] = float(default_val)
            return result
        except UnsupportedPdeError:
            return {}
    var_names = extract_variables(expression)
    if not var_names:
        return {}
    result = {}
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


EQUATION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
MAX_EQUATION_VARS = 32


def _validate_equation_title(title: str) -> str:
    cleaned = title.strip()
    if not cleaned or len(cleaned) > 256:
        raise HTTPException(
            status_code=400,
            detail="O nome da equação deve ter entre 1 e 256 caracteres.",
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise HTTPException(
            status_code=400,
            detail="O nome da equação contém caracteres de controlo inválidos.",
        )
    return cleaned


def _validate_vars_count(mapping: dict[str, float]) -> None:
    if len(mapping) > MAX_EQUATION_VARS:
        raise HTTPException(
            status_code=400,
            detail=f"Número máximo de variáveis excedido (máx. {MAX_EQUATION_VARS}).",
        )


class CreateEquationRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=256)
    expression: str = Field(..., min_length=1, max_length=500)
    a: float = 1.0
    b: float = 1.0
    c: float = 0.0
    params: dict[str, float] = Field(default_factory=dict)


class UpdateEquationRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=256)
    expression: str = Field(..., min_length=1, max_length=500)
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


def _load_equation_variables(conn: Any, equation_id: str) -> dict[str, float]:
    rows = conn.execute(
        """
        SELECT name, value
        FROM equation_variables
        WHERE equation_id = ?
        ORDER BY name ASC
        """,
        (equation_id,),
    ).fetchall()
    return {str(r["name"]).lower(): float(r["value"]) for r in rows}


def _load_variables_for_equations(conn: Any, equation_ids: list[str]) -> dict[str, dict[str, float]]:
    if not equation_ids:
        return {}
    placeholders = ", ".join("?" for _ in equation_ids)
    rows = conn.execute(
        f"""
        SELECT equation_id, name, value
        FROM equation_variables
        WHERE equation_id IN ({placeholders})
        ORDER BY name ASC
        """,
        tuple(equation_ids),
    ).fetchall()
    grouped: dict[str, dict[str, float]] = {}
    for r in rows:
        grouped.setdefault(str(r["equation_id"]), {})[str(r["name"]).lower()] = float(r["value"])
    return grouped


def _replace_equation_variables(
    conn: Any,
    equation_id: str,
    variables: dict[str, float],
) -> None:
    conn.execute("DELETE FROM equation_variables WHERE equation_id = ?", (equation_id,))
    for name, val in sorted(variables.items()):
        conn.execute(
            """
            INSERT INTO equation_variables (equation_id, name, value)
            VALUES (?, ?, ?)
            """,
            (equation_id, str(name).lower(), float(val)),
        )


def row_to_equation(
    row: Any,
    variables: Optional[dict[str, float]] = None,
) -> EquationResponse:
    raw_vars = variables or {}
    effective_params = build_effective_params(
        expression=row["expression"],
        params=raw_vars,
        a=raw_vars.get("a", 1.0),
        b=raw_vars.get("b", 1.0),
        c=raw_vars.get("c", 0.0),
    )
    return EquationResponse(
        id=row["id"],
        title=row["title"],
        expression=row["expression"],
        a=effective_params.get("a", 1.0),
        b=effective_params.get("b", 1.0),
        c=effective_params.get("c", 0.0),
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
    min_token_prob: Optional[float] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None


class AdminLoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class UpdateSystemConfigRequest(BaseModel):
    ocr_default_mode: Optional[str] = Field(default=None, pattern="^(auto|keras|qwen)$")
    keras_fallback_mean_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    keras_fallback_min_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    keras_max_hw_ratio: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    ocr_rate_limit_per_min: Optional[int] = Field(default=None, ge=1, le=300)
    keras_beam_size: Optional[int] = Field(default=None, ge=1, le=16)
    keras_use_tta: Optional[bool] = None
    keras_clean_rgb: Optional[bool] = None
    keras_min_workers: Optional[int] = Field(default=None, ge=1, le=6)
    keras_max_workers: Optional[int] = Field(default=None, ge=1, le=6)
    keras_idle_timeout_s: Optional[int] = Field(default=None, ge=15, le=3600)
    qwen_num_beams: Optional[int] = Field(default=None, ge=1, le=8)
    qwen_max_new_tokens: Optional[int] = Field(default=None, ge=16, le=512)
    qwen_repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    qwen_clean_rgb: Optional[bool] = None


@router.get("/health")
def health_check() -> dict[str, str]:
    try:
        with closing(get_connection()) as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Base de dados indisponível.",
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
        logger.warning("OCR health check failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Serviço de OCR indisponível.",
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
            logger.warning("OCR fallback health check failed: %s", exc)
            fb_payload = {"reachable": False, "status": "unreachable"}
        payload["fallback"] = fb_payload

    return payload


async def _call_ocr_service(
    url: str,
    sem: asyncio.Semaphore,
    filename: str,
    content: bytes,
    content_type: str,
    params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    try:
        async with sem:
            async with httpx.AsyncClient(timeout=OCR_TIMEOUT_SECONDS) as client:
                resp = await client.post(
                    f"{url}/predict",
                    params=params,
                    files={"file": (filename, content, content_type)},
                )
                if resp.status_code == 503 and "not loaded" in resp.text.lower():
                    load_resp = await client.post(f"{url}/load", timeout=120.0)
                    if load_resp.status_code == 200:
                        resp = await client.post(
                            f"{url}/predict",
                            params=params,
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
        logger.warning("OCR communication error: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="Erro de comunicação com o serviço de OCR.",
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


async def _execute_ocr_routing(
    user_id: str,
    file: UploadFile,
    mode: Optional[str],
    cfg: dict[str, Any],
) -> OcrRecognizeResponse:
    effective_mode = mode or cfg["ocr_default_mode"]
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Ficheiro de imagem vazio.")
    if len(content) > OCR_MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Imagem demasiado grande (máx. 10 MB).")

    filename = file.filename or "equation.jpg"
    content_type = file.content_type or "image/jpeg"
    keras_params = {
        "min_mean_prob": cfg["keras_fallback_mean_prob"],
        "min_token_prob": cfg["keras_fallback_min_prob"],
        "max_hw_ratio": cfg["keras_max_hw_ratio"],
        "beam_size": cfg["keras_beam_size"],
        "use_tta": cfg["keras_use_tta"],
        "clean_rgb": cfg["keras_clean_rgb"],
    }
    qwen_params = {
        "num_beams": cfg["qwen_num_beams"],
        "max_new_tokens": cfg["qwen_max_new_tokens"],
        "repetition_penalty": cfg["qwen_repetition_penalty"],
        "clean_rgb": cfg["qwen_clean_rgb"],
    }

    try:
        if effective_mode == "qwen" and OCR_FALLBACK_URL:
            fb_data = await _call_ocr_service(
                OCR_FALLBACK_URL, _ocr_fallback_semaphore, filename, content, content_type, params=qwen_params
            )
            res = OcrRecognizeResponse(
                latex=fb_data.get("latex", ""),
                backend=fb_data.get("backend", "qwen"),
                latency_ms=fb_data.get("latency_ms"),
                fallback_used=True,
                fallback_reason="forced_qwen",
            )
            log_ocr_event(
                user_id, effective_mode, res.backend, True,
                res.fallback_reason, res.confidence, res.latency_ms, success=True,
                latex=res.latex,
            )
            return res

        data = await _call_ocr_service(
            OCR_SERVICE_URL, _ocr_semaphore, filename, content, content_type, params=keras_params
        )

        if effective_mode == "auto" and data.get("needs_fallback") and OCR_FALLBACK_URL:
            reason = data.get("fallback_reason")
            try:
                fb_data = await _call_ocr_service(
                    OCR_FALLBACK_URL, _ocr_fallback_semaphore, filename, content, content_type, params=qwen_params
                )
                primary_ms = data.get("latency_ms") or 0.0
                fb_ms = fb_data.get("latency_ms") or 0.0
                res = OcrRecognizeResponse(
                    latex=fb_data.get("latex", ""),
                    backend=fb_data.get("backend", "qwen"),
                    latency_ms=round(primary_ms + fb_ms, 1),
                    confidence=data.get("confidence"),
                    min_token_prob=data.get("min_token_prob"),
                    fallback_used=True,
                    fallback_reason=reason,
                )
                log_ocr_event(
                    user_id, effective_mode, res.backend, True,
                    res.fallback_reason, res.confidence, res.latency_ms, success=True,
                    min_token_prob=res.min_token_prob, latex=res.latex,
                )
                return res
            except HTTPException:
                if str(data.get("latex", "")).strip():
                    res = OcrRecognizeResponse(
                        latex=data.get("latex", ""),
                        backend=data.get("backend", ""),
                        latency_ms=data.get("latency_ms"),
                        confidence=data.get("confidence"),
                        min_token_prob=data.get("min_token_prob"),
                        fallback_used=False,
                        fallback_reason=f"fallback_failed:{reason}",
                    )
                    log_ocr_event(
                        user_id, effective_mode, res.backend, False,
                        res.fallback_reason, res.confidence, res.latency_ms, success=True,
                        min_token_prob=res.min_token_prob, latex=res.latex,
                    )
                    return res
                raise

        res = OcrRecognizeResponse(
            latex=data.get("latex", ""),
            backend=data.get("backend", ""),
            latency_ms=data.get("latency_ms"),
            confidence=data.get("confidence"),
            min_token_prob=data.get("min_token_prob"),
            fallback_used=False,
            fallback_reason=data.get("fallback_reason"),
        )
        log_ocr_event(
            user_id, effective_mode, res.backend, False,
            res.fallback_reason, res.confidence, res.latency_ms, success=True,
            min_token_prob=res.min_token_prob, latex=res.latex,
        )
        return res
    except HTTPException as exc:
        log_ocr_event(
            user_id, effective_mode, "error", False,
            str(exc.detail), None, None, success=False,
        )
        raise


@router.post("/ocr/recognize", response_model=OcrRecognizeResponse)
async def recognize_equation(
    request: Request,
    file: UploadFile = File(...),
    mode: Optional[str] = Query(None, pattern="^(auto|keras|qwen)$"),
    current_user: dict[str, Any] = Depends(require_user),
) -> OcrRecognizeResponse:
    cfg = get_system_config()
    _enforce_rate_limit(
        "ocr",
        current_user["id"],
        max_requests=cfg["ocr_rate_limit_per_min"],
        window_seconds=60,
    )
    return await _execute_ocr_routing(current_user["id"], file, mode, cfg)


class PdeSolveRequest(BaseModel):
    latex: str = Field(..., min_length=1, max_length=500)
    params: dict[str, float] = Field(default_factory=dict)
    nx: int = Field(default=48, ge=16, le=96)
    ny: int = Field(default=48, ge=16, le=96)
    initial_condition: str = Field(default="sine", max_length=40)
    boundary_condition: str = Field(default="sine_top", max_length=40)
    x_max: Optional[float] = Field(default=None, ge=0.2, le=10.0)
    y_max: Optional[float] = Field(default=None, ge=0.2, le=10.0)


class PdeSolveResponse(BaseModel):
    pde_type: str
    title: str
    latex: str
    method: str
    x_label: str
    y_label: str
    z_label: str
    x_axis: list[float]
    y_axis: list[float]
    z_grid: list[list[float]]
    params: dict[str, float]
    initial_condition: str
    boundary_condition: str
    solve_ms: float


class PipelineTelemetryRequest(BaseModel):
    source: str = Field(default="android", max_length=40)
    expression_type: str = Field(default="explicit", max_length=40)
    pde_type: Optional[str] = Field(default=None, max_length=40)
    hmer_ms: Optional[float] = Field(default=None, ge=0.0, le=600_000.0)
    pde_solve_ms: Optional[float] = Field(default=None, ge=0.0, le=600_000.0)
    mesh_render_ms: Optional[float] = Field(default=None, ge=0.0, le=600_000.0)
    total_ms: Optional[float] = Field(default=None, ge=0.0, le=600_000.0)
    device_model: Optional[str] = Field(default=None, max_length=120)


def _calc_stage_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}
    s = sorted(values)
    n = len(s)

    def _pct(p: float) -> float:
        idx = (n - 1) * (p / 100.0)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return s[lo]
        return s[lo] + (s[hi] - s[lo]) * (idx - lo)

    return {
        "count": n,
        "mean_ms": round(sum(s) / n, 3),
        "p50_ms": round(_pct(50.0), 3),
        "p95_ms": round(_pct(95.0), 3),
    }


@router.post("/pde/solve", response_model=PdeSolveResponse)
def solve_pde_endpoint(body: PdeSolveRequest) -> PdeSolveResponse:
    try:
        result = solve_pde(
            latex=body.latex,
            params=body.params,
            nx=body.nx,
            ny=body.ny,
            initial_condition=body.initial_condition,
            boundary_condition=body.boundary_condition,
            x_max=body.x_max,
            y_max=body.y_max,
        )
    except UnsupportedPdeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.warning("PDE solve error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Não foi possível resolver a EDP: {exc}",
        ) from exc
    return PdeSolveResponse(**result)


@router.post("/telemetry/pipeline")
def record_pipeline_telemetry(
    request: Request,
    body: PipelineTelemetryRequest,
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> dict[str, str]:
    _enforce_rate_limit("telemetry", _get_client_ip(request), max_requests=60, window_seconds=60)
    rec_id = f"tel_{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()
    with closing(get_connection()) as conn:
        conn.execute(
            """
            INSERT INTO pipeline_telemetry (
                id, user_id, source, expression_type, pde_type,
                hmer_ms, pde_solve_ms, mesh_render_ms, total_ms,
                device_model, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec_id,
                current_user["id"] if current_user else None,
                (body.source or "android").strip()[:40],
                (body.expression_type or "explicit").strip()[:40],
                body.pde_type.strip()[:40] if body.pde_type else None,
                body.hmer_ms,
                body.pde_solve_ms,
                body.mesh_render_ms,
                body.total_ms,
                body.device_model.strip()[:120] if body.device_model else None,
                now,
            ),
        )
        conn.commit()
    return {"status": "ok", "id": rec_id}


@router.get("/admin/telemetry/export")
def export_pipeline_telemetry(
    format: str = Query(default="csv", pattern="^(csv|json)$"),
    source: Optional[str] = Query(default=None, max_length=40),
    _admin: dict[str, Any] = Depends(require_admin),
) -> Response:
    with closing(get_connection()) as conn:
        if source:
            rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT id, user_id, source, expression_type, pde_type,
                           hmer_ms, pde_solve_ms, mesh_render_ms, total_ms,
                           device_model, created_at
                    FROM pipeline_telemetry
                    WHERE source = ?
                    ORDER BY created_at DESC
                    """,
                    (source.strip(),),
                ).fetchall()
            ]
        else:
            rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT id, user_id, source, expression_type, pde_type,
                           hmer_ms, pde_solve_ms, mesh_render_ms, total_ms,
                           device_model, created_at
                    FROM pipeline_telemetry
                    ORDER BY created_at DESC
                    """
                ).fetchall()
            ]

    if format == "json":
        summary = {
            "total_records": len(rows),
            "hmer_ms": _calc_stage_stats([float(r["hmer_ms"]) for r in rows if r["hmer_ms"] is not None]),
            "pde_solve_ms": _calc_stage_stats([float(r["pde_solve_ms"]) for r in rows if r["pde_solve_ms"] is not None]),
            "mesh_render_ms": _calc_stage_stats([float(r["mesh_render_ms"]) for r in rows if r["mesh_render_ms"] is not None]),
            "total_ms": _calc_stage_stats([float(r["total_ms"]) for r in rows if r["total_ms"] is not None]),
        }
        return Response(
            content=json.dumps({"summary": summary, "records": rows}, ensure_ascii=False, indent=2),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="pipeline_telemetry.json"'},
        )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "id", "user_id", "source", "expression_type", "pde_type",
        "hmer_ms", "pde_solve_ms", "mesh_render_ms", "total_ms",
        "device_model", "created_at",
    ])
    for r in rows:
        writer.writerow([
            _csv_safe(r["id"]),
            _csv_safe(r["user_id"]),
            _csv_safe(r["source"]),
            _csv_safe(r["expression_type"]),
            _csv_safe(r["pde_type"]),
            _csv_safe(r["hmer_ms"]),
            _csv_safe(r["pde_solve_ms"]),
            _csv_safe(r["mesh_render_ms"]),
            _csv_safe(r["total_ms"]),
            _csv_safe(r["device_model"]),
            _csv_safe(r["created_at"]),
        ])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="pipeline_telemetry.csv"'},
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
        vars_map = _load_variables_for_equations(conn, [r["id"] for r in rows])
    return [row_to_equation(r, vars_map.get(r["id"], {})) for r in rows]


def _verify_owner_or_api_key(
    conn: Any,
    row: Any,
    current_user: Optional[dict[str, Any]],
    api_key: Optional[str],
) -> None:
    if row["user_id"] is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Sem permissão para alterar variáveis de uma equação pública.",
        )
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
        eq_vars = _load_equation_variables(conn, row["id"])

    return row_to_equation(row, eq_vars)


@router.post("/equations", response_model=EquationResponse, status_code=status.HTTP_201_CREATED)
def create_equation(
    body: CreateEquationRequest,
    current_user: dict[str, Any] = Depends(require_user),
) -> EquationResponse:
    _enforce_rate_limit("create_eq", current_user["id"], max_requests=30, window_seconds=60)
    _validate_vars_count(body.params)
    expr = body.expression.strip()
    raw_title = body.title if (body.title and body.title.strip()) else f"z = f(x, y) = {expr}"
    title = _validate_equation_title(raw_title)
    eq_id = f"eq_{uuid.uuid4().hex[:10]}"
    now = datetime.now(timezone.utc).isoformat()
    effective_params = build_effective_params(expr, body.params, body.a, body.b, body.c)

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
            INSERT INTO equations (id, user_id, title, expression, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                eq_id,
                current_user["id"],
                title,
                expr,
                now,
            ),
        )
        _replace_equation_variables(conn, eq_id, effective_params)
        conn.commit()
        row = conn.execute("SELECT * FROM equations WHERE id = ?", (eq_id,)).fetchone()

    return row_to_equation(row, effective_params)


@router.put("/equations/{equation_id}", response_model=EquationResponse)
@router.patch("/equations/{equation_id}", response_model=EquationResponse)
def update_equation(
    equation_id: str,
    body: UpdateEquationRequest,
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> EquationResponse:
    if not EQUATION_ID_RE.match(equation_id):
        raise HTTPException(status_code=400, detail="ID de equação inválido.")
    _validate_vars_count(body.params)
    expr = body.expression.strip()
    now = datetime.now(timezone.utc).isoformat()
    effective_params = build_effective_params(expr, body.params, body.a, body.b, body.c)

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
            _enforce_rate_limit("create_eq", current_user["id"], max_requests=30, window_seconds=60)
            raw_title = body.title if (body.title and body.title.strip()) else f"z = f(x, y) = {expr}"
            title = _validate_equation_title(raw_title)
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
                INSERT INTO equations (id, user_id, title, expression, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    equation_id,
                    current_user["id"],
                    title,
                    expr,
                    now,
                ),
            )
            _replace_equation_variables(conn, equation_id, effective_params)
            conn.commit()
            created = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()
            return row_to_equation(created, effective_params)

        if current_user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Autenticação obrigatória para editar equações.",
            )
        if row["user_id"] is None or row["user_id"] != current_user["id"]:
            raise HTTPException(status_code=403, detail="Sem permissão para editar esta equação.")

        if body.title and body.title.strip():
            title = _validate_equation_title(body.title)
        else:
            title = row["title"]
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
            SET title = ?, expression = ?, updated_at = ?
            WHERE id = ?
            """,
            (title, expr, now, equation_id),
        )
        _replace_equation_variables(conn, equation_id, effective_params)
        conn.commit()
        updated = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()

    return row_to_equation(updated, effective_params)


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
        eq_vars = _load_equation_variables(conn, row["id"])
    eq = row_to_equation(row, eq_vars)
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
        eq_vars = _load_equation_variables(conn, row["id"])

    eq = row_to_equation(row, eq_vars)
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
    _validate_vars_count(updates)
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

        existing_vars = _load_equation_variables(conn, row["id"])
        eq = row_to_equation(row, existing_vars)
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

        _validate_vars_count(merged)
        conn.execute(
            """
            UPDATE equations
            SET updated_at = ?
            WHERE id = ?
            """,
            (now, equation_id),
        )
        _replace_equation_variables(conn, equation_id, merged)
        conn.commit()
        updated = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()
    return row_to_equation(updated, merged)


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
            eq_vars = _load_equation_variables(conn, row["id"])
        allowed_vars, exp_ts = decode_share_token_info(cleaned_share, row["id"])
        return _render_control_html(
            row_to_equation(row, eq_vars),
            initial_api_key="",
            allowed_vars=allowed_vars,
            share_token=cleaned_share,
            share_exp_ts=exp_ts,
        )

    effective_key = api_key or x_api_key
    with closing(get_connection()) as conn:
        row = _get_equation_for_variable_access(conn, equation_id, current_user, effective_key)
        eq_vars = _load_equation_variables(conn, row["id"])
    return _render_control_html(
        row_to_equation(row, eq_vars),
        effective_key or "",
        allowed_vars=_parse_vars_query(vars),
    )


def _safe_json_for_script(value: Any) -> str:
    return (
        json.dumps(value)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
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
    vars_json = _safe_json_for_script(filtered_params)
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
<html lang="pt-PT">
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
    const eqId = {_safe_json_for_script(eq.id)};
    const vars = {vars_json};
    const shareToken = {_safe_json_for_script(share_token)};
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
        eq_vars = _load_equation_variables(conn, row["id"])
    eq = row_to_equation(row, eq_vars)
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
            eq_vars = _load_equation_variables(conn, row["id"])
        allowed_vars, exp_ts = decode_share_token_info(cleaned_share, row["id"])
        return _render_control_html(
            row_to_equation(row, eq_vars),
            initial_api_key="",
            allowed_vars=allowed_vars,
            share_token=cleaned_share,
            share_exp_ts=exp_ts,
        )

    effective_key = api_key or x_api_key
    with closing(get_connection()) as conn:
        row = _get_equation_by_username_and_name(conn, username, equation_name, current_user, effective_key)
        eq_vars = _load_equation_variables(conn, row["id"])
    return _render_control_html(
        row_to_equation(row, eq_vars),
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


# ---------------------------------------------------------------------------
# Remote Configuration & Administration / Monitoring Dashboard (/config, /admin)
# ---------------------------------------------------------------------------

@router.get("/config")
def get_public_runtime_config() -> dict[str, Any]:
    cfg = get_system_config()
    cfg["ocr_max_concurrency"] = OCR_MAX_CONCURRENCY
    cfg["ocr_fallback_concurrency"] = OCR_FALLBACK_CONCURRENCY
    return cfg


@router.post("/admin/login")
def admin_login(request: Request, body: AdminLoginRequest) -> dict[str, str]:
    _enforce_rate_limit("admin_login", _get_client_ip(request), max_requests=10, window_seconds=60)
    _enforce_rate_limit("admin_login_global", "all", max_requests=25, window_seconds=60)
    ok_user = hmac.compare_digest(body.username.strip(), ADMIN_USERNAME)
    ok_pass = hmac.compare_digest(body.password, ADMIN_PASSWORD)
    if not (ok_user and ok_pass):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Credenciais de administrador inválidas.",
        )
    return {
        "access_token": create_admin_token(ADMIN_USERNAME),
        "token_type": "bearer",
        "username": ADMIN_USERNAME,
    }


_hardware_history_lock = threading.Lock()
_hardware_history: deque[dict[str, Any]] = deque(maxlen=120)
_last_hw_sample_mono = 0.0


def _get_hardware_stats(ocr_health: dict[str, Any], fb_health: dict[str, Any]) -> dict[str, Any]:
    cpu_pct: Optional[float] = None
    cpu_cores = os.cpu_count() or 1
    ram_used_gb: Optional[float] = None
    ram_total_gb: Optional[float] = None
    ram_pct: Optional[float] = None

    if psutil is not None:
        try:
            cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
            mem = psutil.virtual_memory()
            ram_used_gb = round(mem.used / (1024 ** 3), 2)
            ram_total_gb = round(mem.total / (1024 ** 3), 2)
            ram_pct = round(float(mem.percent), 1)
        except Exception:
            pass

    disk_used_gb: Optional[float] = None
    disk_total_gb: Optional[float] = None
    disk_pct: Optional[float] = None
    try:
        du = shutil.disk_usage("/")
        disk_used_gb = round(du.used / (1024 ** 3), 1)
        disk_total_gb = round(du.total / (1024 ** 3), 1)
        disk_pct = round((du.used / du.total) * 100.0, 1) if du.total else None
    except Exception:
        pass

    gpu: Optional[dict[str, Any]] = None
    for candidate in (fb_health.get("gpu"), ocr_health.get("gpu")):
        if isinstance(candidate, dict) and candidate.get("available"):
            gpu = candidate
            break

    vram_pct: Optional[float] = None
    gpu_pct: Optional[float] = None
    temp_c: Optional[float] = None
    if gpu is not None:
        gpu_pct = gpu.get("utilization_pct")
        temp_c = gpu.get("temperature_c")
        if gpu.get("vram_pct") is not None:
            vram_pct = gpu.get("vram_pct")
        else:
            used_mb = gpu.get("vram_used_mb") if gpu.get("vram_used_mb") is not None else gpu.get("allocated_mb")
            tot_mb = gpu.get("vram_total_mb") if gpu.get("vram_total_mb") is not None else gpu.get("total_mb")
            if used_mb is not None and tot_mb:
                vram_pct = round((float(used_mb) / float(tot_mb)) * 100.0, 1)

    global _last_hw_sample_mono
    now_mono = time.monotonic()
    with _hardware_history_lock:
        if not _hardware_history or (now_mono - _last_hw_sample_mono) >= 1.5:
            _hardware_history.append({
                "ts": datetime.now(timezone.utc).isoformat(),
                "cpu_pct": cpu_pct,
                "ram_pct": ram_pct,
                "gpu_pct": gpu_pct,
                "vram_pct": vram_pct,
                "temp_c": temp_c,
            })
            _last_hw_sample_mono = now_mono
        history = list(_hardware_history)

    return {
        "cpu": {"percent": cpu_pct, "cores": cpu_cores},
        "ram": {"used_gb": ram_used_gb, "total_gb": ram_total_gb, "percent": ram_pct},
        "disk": {"used_gb": disk_used_gb, "total_gb": disk_total_gb, "percent": disk_pct},
        "gpu": gpu,
        "history": history,
    }


@router.get("/admin/stats")
async def get_admin_stats(
    limit: int = Query(25, ge=1, le=200),
    _admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    db_status = "ok"
    try:
        with closing(get_connection()) as conn:
            conn.execute("SELECT 1").fetchone()
            total_users = int(conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"])
            total_equations = int(conn.execute("SELECT COUNT(*) AS c FROM equations").fetchone()["c"])
            logs = conn.execute(
                """
                SELECT id, user_id, requested_mode, backend, fallback_used,
                       fallback_reason, confidence, min_token_prob, latex, latency_ms, success, created_at
                FROM ocr_logs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_req,
                    SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) AS ok_req,
                    SUM(CASE WHEN backend = 'keras' THEN 1 ELSE 0 END) AS keras_cnt,
                    SUM(CASE WHEN backend = 'qwen' THEN 1 ELSE 0 END) AS qwen_cnt,
                    SUM(CASE WHEN fallback_used = 1 THEN 1 ELSE 0 END) AS fb_cnt,
                    AVG(latency_ms) AS avg_lat,
                    AVG(CASE WHEN backend = 'keras' THEN latency_ms END) AS avg_keras_lat,
                    AVG(CASE WHEN backend = 'qwen' THEN latency_ms END) AS avg_qwen_lat,
                    AVG(confidence) AS avg_conf
                FROM ocr_logs
                """
            ).fetchone()
            reason_rows = conn.execute(
                """
                SELECT fallback_reason, COUNT(*) AS c
                FROM ocr_logs
                WHERE fallback_reason IS NOT NULL AND fallback_reason != ''
                GROUP BY fallback_reason
                ORDER BY c DESC
                LIMIT 10
                """
            ).fetchall()
            users_rows = conn.execute(
                """
                SELECT u.id, u.username, u.email, u.created_at, COUNT(e.id) AS eq_count
                FROM users u
                LEFT JOIN equations e ON e.user_id = u.id
                GROUP BY u.id, u.username, u.email, u.created_at
                ORDER BY u.created_at DESC
                LIMIT 50
                """
            ).fetchall()
            eq_rows = conn.execute(
                """
                SELECT e.id, e.title, e.expression, e.updated_at, u.username AS owner_username
                FROM equations e
                LEFT JOIN users u ON u.id = e.user_id
                ORDER BY e.updated_at DESC
                LIMIT 50
                """
            ).fetchall()
            lat_rows = conn.execute(
                """
                SELECT backend, latency_ms, confidence, min_token_prob,
                       fallback_used, fallback_reason, requested_mode, success, created_at
                FROM ocr_logs
                WHERE latency_ms IS NOT NULL
                ORDER BY created_at DESC
                LIMIT 100
                """
            ).fetchall()
    except Exception as exc:
        db_status = f"error: {exc}"
        total_users = 0
        total_equations = 0
        logs = []
        agg = None
        reason_rows = []
        users_rows = []
        eq_rows = []
        lat_rows = []

    async def _probe_health(url: str) -> dict[str, Any]:
        if not url:
            return {"reachable": False, "status": "disabled"}
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{url}/health")
            if r.status_code == 200:
                d = r.json()
                d["reachable"] = True
                return d
            return {"reachable": False, "status": f"http_{r.status_code}"}
        except Exception as exc:
            return {"reachable": False, "status": "unreachable", "error": str(exc)}

    ocr_health, fb_health = await asyncio.gather(
        _probe_health(OCR_SERVICE_URL),
        _probe_health(OCR_FALLBACK_URL),
    )

    sys_cfg = get_system_config()
    ocr_pool = ocr_health.get("pool") if isinstance(ocr_health, dict) else None
    if (
        ocr_health.get("reachable")
        and sys_cfg["ocr_default_mode"] in {"auto", "keras"}
        and ocr_health.get("model_loaded")
        and isinstance(ocr_pool, dict)
        and (
            ocr_pool.get("min_workers"),
            ocr_pool.get("max_workers"),
            ocr_pool.get("idle_timeout_s"),
        )
        != (
            sys_cfg["keras_min_workers"],
            sys_cfg["keras_max_workers"],
            sys_cfg["keras_idle_timeout_s"],
        )
    ):
        asyncio.create_task(_push_keras_pool_config(sys_cfg))

    total_req = int(agg["total_req"] or 0) if agg else 0
    ok_req = int(agg["ok_req"] or 0) if agg else 0
    fb_cnt = int(agg["fb_cnt"] or 0) if agg else 0

    all_lats = [float(r["latency_ms"]) for r in lat_rows if r["latency_ms"] is not None]
    keras_lats = [float(r["latency_ms"]) for r in lat_rows if r["backend"] == "keras" and r["latency_ms"] is not None]
    qwen_lats = [float(r["latency_ms"]) for r in lat_rows if r["backend"] == "qwen" and r["latency_ms"] is not None]

    active_req_per_s: Optional[float] = None
    active_burst_count = 0
    active_burst_running = False
    parsed_burst: list[tuple[datetime, Optional[float]]] = []
    for row in lat_rows:
        raw_ts = row.get("created_at") if isinstance(row, dict) else row["created_at"]
        try:
            dt = datetime.fromisoformat(str(raw_ts))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        except Exception:
            continue
        if parsed_burst and (parsed_burst[-1][0] - dt).total_seconds() > 15.0:
            break
        lat_val = row.get("latency_ms") if isinstance(row, dict) else row["latency_ms"]
        parsed_burst.append((dt, float(lat_val) if lat_val is not None else None))

    if parsed_burst:
        active_burst_count = len(parsed_burst)
        newest_dt = parsed_burst[0][0]
        oldest_dt = parsed_burst[-1][0]
        active_burst_running = (datetime.now(timezone.utc) - newest_dt).total_seconds() <= 10.0
        span_s = (newest_dt - oldest_dt).total_seconds()
        if active_burst_count >= 2 and span_s >= 0.5:
            active_req_per_s = round(active_burst_count / span_s, 2)
        elif parsed_burst[0][1] and parsed_burst[0][1] > 0:
            active_req_per_s = round(1000.0 / parsed_burst[0][1], 2)

    return {
        "services": {
            "api": {"status": "ok"},
            "database": {"status": db_status, "engine": "postgresql" if USE_POSTGRES else "sqlite"},
            "ocr": ocr_health,
            "ocr_fallback": fb_health,
        },
        "summary": {
            "total_users": total_users,
            "total_equations": total_equations,
            "total_ocr_requests": total_req,
            "successful_ocr": ok_req,
            "failed_ocr": max(0, total_req - ok_req),
            "keras_count": int(agg["keras_cnt"] or 0) if agg else 0,
            "qwen_count": int(agg["qwen_cnt"] or 0) if agg else 0,
            "fallback_count": fb_cnt,
            "fallback_rate_pct": round((fb_cnt / total_req * 100.0), 1) if total_req else 0.0,
            "active_req_per_s": active_req_per_s,
            "active_burst_count": active_burst_count,
            "active_burst_running": active_burst_running,
            "avg_latency_ms": round(sum(all_lats) / len(all_lats), 1) if all_lats else None,
            "avg_keras_latency_ms": round(sum(keras_lats) / len(keras_lats), 1) if keras_lats else None,
            "avg_qwen_latency_ms": round(sum(qwen_lats) / len(qwen_lats), 1) if qwen_lats else None,
            "avg_confidence": round(float(agg["avg_conf"]), 4) if agg and agg["avg_conf"] is not None else None,
        },
        "fallback_reasons": {row["fallback_reason"]: int(row["c"]) for row in reason_rows},
        "recent_logs": [dict(r) for r in logs],
        "latency_series": [dict(r) for r in lat_rows],
        "users": [dict(r) for r in users_rows],
        "equations": [dict(r) for r in eq_rows],
        "config": sys_cfg,
        "hardware": _get_hardware_stats(ocr_health, fb_health),
    }


_mode_sync_lock = asyncio.Lock()


async def _push_keras_pool_config(cfg: dict[str, Any]) -> None:
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.patch(
                f"{OCR_SERVICE_URL}/config",
                json={
                    "min_workers": cfg["keras_min_workers"],
                    "max_workers": cfg["keras_max_workers"],
                    "idle_timeout_s": cfg["keras_idle_timeout_s"],
                },
            )
        if resp.status_code != 200:
            logger.warning("Failed to push Keras pool config (%s): %s", resp.status_code, resp.text)
    except Exception as exc:
        logger.warning("Failed to reach OCR service for pool config update: %s", exc)


async def _sync_ocr_backends_for_mode(cfg: dict[str, Any]) -> None:
    mode = cfg.get("ocr_default_mode", "auto")
    want_keras = mode in {"auto", "keras"}
    want_qwen = mode in {"auto", "qwen"}
    async with _mode_sync_lock:
        async with httpx.AsyncClient() as client:
            if not want_keras:
                try:
                    await client.post(f"{OCR_SERVICE_URL}/unload", timeout=30.0)
                except Exception as exc:
                    logger.warning("Failed to unload Keras OCR: %s", exc)
            if not want_qwen and OCR_FALLBACK_URL:
                try:
                    await client.post(f"{OCR_FALLBACK_URL}/unload", timeout=30.0)
                except Exception as exc:
                    logger.warning("Failed to unload Qwen OCR: %s", exc)
            if want_keras:
                try:
                    await client.post(f"{OCR_SERVICE_URL}/load", timeout=120.0)
                    await _push_keras_pool_config(cfg)
                except Exception as exc:
                    logger.warning("Failed to load Keras OCR: %s", exc)
            if want_qwen and OCR_FALLBACK_URL:
                try:
                    await client.post(f"{OCR_FALLBACK_URL}/load", timeout=180.0)
                except Exception as exc:
                    logger.warning("Failed to load Qwen OCR: %s", exc)


@router.patch("/admin/config")
async def patch_admin_config(
    body: UpdateSystemConfigRequest,
    _admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    updates = body.model_dump(exclude_none=True)
    if "keras_min_workers" in updates or "keras_max_workers" in updates:
        curr = get_system_config()
        eff_min = updates.get("keras_min_workers", curr["keras_min_workers"])
        eff_max = updates.get("keras_max_workers", curr["keras_max_workers"])
        if eff_min > eff_max:
            raise HTTPException(
                status_code=400,
                detail="keras_min_workers não pode ser maior do que keras_max_workers.",
            )
    updated = update_system_config(updates)
    if "ocr_default_mode" in updates:
        asyncio.create_task(_sync_ocr_backends_for_mode(updated))
    elif any(k in updates for k in ("keras_min_workers", "keras_max_workers", "keras_idle_timeout_s")) and updated["ocr_default_mode"] in {"auto", "keras"}:
        await _push_keras_pool_config(updated)
    return updated


@router.delete("/admin/logs")
def clear_admin_logs(
    _admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, str]:
    with closing(get_connection()) as conn:
        conn.execute("DELETE FROM ocr_logs")
        conn.commit()
    return {"status": "cleared"}


def _csv_safe(val: Any) -> Any:
    if isinstance(val, str) and val[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + val
    return val


@router.get("/admin/logs/export")
def export_admin_logs_csv(
    _admin: dict[str, Any] = Depends(require_admin),
) -> Response:
    with closing(get_connection()) as conn:
        rows = conn.execute(
            """
            SELECT id, user_id, requested_mode, backend, fallback_used,
                   fallback_reason, confidence, min_token_prob, latex, latency_ms, success, created_at
            FROM ocr_logs
            ORDER BY created_at DESC
            """
        ).fetchall()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "id", "user_id", "requested_mode", "backend", "fallback_used",
        "fallback_reason", "confidence", "min_token_prob", "latex", "latency_ms", "success", "created_at",
    ])
    for r in rows:
        writer.writerow([
            _csv_safe(r["id"]),
            _csv_safe(r["user_id"]),
            _csv_safe(r["requested_mode"]),
            _csv_safe(r["backend"]),
            r["fallback_used"],
            _csv_safe(r["fallback_reason"]),
            r["confidence"],
            r["min_token_prob"],
            _csv_safe(r["latex"]),
            r["latency_ms"],
            r["success"],
            _csv_safe(r["created_at"]),
        ])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="ocr_logs.csv"'},
    )


@router.get("/admin/backup")
def export_admin_backup_json(
    _admin: dict[str, Any] = Depends(require_admin),
) -> Response:
    with closing(get_connection()) as conn:
        users = [
            dict(r)
            for r in conn.execute(
                "SELECT id, username, email, created_at FROM users ORDER BY created_at DESC"
            ).fetchall()
        ]
        equations = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, user_id, title, expression, updated_at
                FROM equations
                ORDER BY updated_at DESC
                """
            ).fetchall()
        ]
        vars_map = _load_variables_for_equations(conn, [e["id"] for e in equations])
        for eq_item in equations:
            eq_item["variables"] = vars_map.get(eq_item["id"], {})
    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "database_engine": "postgresql" if USE_POSTGRES else "sqlite",
        "system_config": get_system_config(),
        "users": users,
        "equations": equations,
    }
    return Response(
        content=json.dumps(payload, ensure_ascii=False, indent=2),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="projeto_grupo_backup.json"'},
    )


@router.delete("/admin/equations/{equation_id}", status_code=status.HTTP_204_NO_CONTENT)
def admin_delete_equation(
    equation_id: str,
    _admin: dict[str, Any] = Depends(require_admin),
) -> None:
    if equation_id == DEFAULT_EQUATION_ID:
        raise HTTPException(status_code=400, detail="A equação padrão não pode ser eliminada.")
    with closing(get_connection()) as conn:
        row = conn.execute("SELECT id FROM equations WHERE id = ?", (equation_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Equação não encontrada.")
        conn.execute("DELETE FROM equations WHERE id = ?", (equation_id,))
        conn.commit()


@router.delete("/admin/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def admin_delete_user(
    user_id: str,
    _admin: dict[str, Any] = Depends(require_admin),
) -> None:
    with closing(get_connection()) as conn:
        row = conn.execute("SELECT id FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Utilizador não encontrado.")
        conn.execute("DELETE FROM equations WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()


@router.post("/admin/ocr/test", response_model=OcrRecognizeResponse)
async def admin_test_ocr(
    file: UploadFile = File(...),
    mode: Optional[str] = Query(None, pattern="^(auto|keras|qwen)$"),
    _admin: dict[str, Any] = Depends(require_admin),
) -> OcrRecognizeResponse:
    cfg = get_system_config()
    return await _execute_ocr_routing("admin", file, mode, cfg)


@router.get("/admin", response_class=HTMLResponse)
def admin_dashboard_page() -> HTMLResponse:
    html_content = """<!DOCTYPE html>
<html lang="pt-PT">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Administração &amp; Monitorização — Equações 3D RA</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f8fafc; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); padding:20px; }
  .wrap { max-width:1160px; margin:0 auto; }
  header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:20px; }
  h1 { margin:0; font-size:1.4rem; }
  .muted { color:var(--muted); font-size:0.88rem; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:16px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-bottom:16px; }
  .kpi { font-size:1.6rem; font-weight:700; margin-top:6px; }
  .badge { display:inline-block; padding:3px 9px; border-radius:999px; font-size:0.75rem; font-weight:600; }
  .ok { background:rgba(34,197,94,.18); color:var(--ok); }
  .warn { background:rgba(245,158,11,.18); color:var(--warn); }
  .err { background:rgba(239,68,68,.18); color:var(--err); }
  label { display:block; font-size:0.82rem; color:var(--muted); margin-bottom:4px; }
  input, select { width:100%; padding:8px 10px; border-radius:8px; border:1px solid var(--border); background:#0b1220; color:var(--text); }
  button { background:var(--accent); color:#082f49; border:none; border-radius:8px; padding:9px 14px; font-weight:700; cursor:pointer; }
  button:disabled { opacity:.55; cursor:not-allowed; }
  button.sec { background:#334155; color:var(--text); }
  button.danger { background:rgba(239,68,68,.2); color:var(--err); border:1px solid rgba(239,68,68,.35); padding:5px 10px; font-size:0.78rem; }
  .banner { background:rgba(239,68,68,.15); border:1px solid rgba(239,68,68,.4); color:#fecaca; padding:10px 14px; border-radius:10px; margin-bottom:14px; font-size:0.88rem; }
  .bar-row { display:flex; align-items:center; gap:10px; margin:7px 0; font-size:0.84rem; }
  .bar-track { flex:1; height:10px; background:#0b1220; border-radius:999px; overflow:hidden; }
  .bar-fill { height:100%; background:var(--warn); border-radius:999px; }
  .mono { font-family:ui-monospace,monospace; background:#0b1220; padding:8px 10px; border-radius:8px; border:1px solid var(--border); overflow-x:auto; }
  .chart-wrap { position:relative; }
  .chart-tip { position:absolute; top:4px; pointer-events:none; background:#0b1220; border:1px solid var(--accent); border-radius:8px; padding:8px 10px; font-size:0.78rem; line-height:1.45; box-shadow:0 8px 20px rgba(0,0,0,.45); z-index:20; white-space:nowrap; }
  .row { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; align-items:end; }
  table { width:100%; border-collapse:collapse; font-size:0.84rem; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }
  th { color:var(--muted); font-weight:600; }
  .hidden { display:none; }
  .dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:var(--ok); margin-right:6px; animation:pulse 1.8s infinite; }
  .dot.paused { background:var(--muted); animation:none; }
  .tabs { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px; border-bottom:1px solid var(--border); padding-bottom:10px; }
  .tab-btn { background:transparent; color:var(--muted); border:1px solid var(--border); border-radius:8px; padding:8px 14px; font-weight:600; cursor:pointer; }
  .tab-btn:hover { color:var(--text); border-color:var(--accent); }
  .tab-btn.active { background:var(--accent); color:#082f49; border-color:var(--accent); }
  .legend { display:flex; gap:14px; flex-wrap:wrap; margin-top:8px; font-size:0.8rem; color:var(--muted); }
  .legend-item { display:inline-flex; align-items:center; gap:6px; }
  .legend-swatch { width:10px; height:10px; border-radius:2px; display:inline-block; }
  .math-cell { max-width:260px; overflow-x:auto; white-space:nowrap; }
  .math-preview { font-size:1.25rem; background:#0b1220; padding:10px 12px; border-radius:8px; border:1px solid var(--border); overflow-x:auto; margin-bottom:6px; }
  @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.35; } }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Painel de Administração &amp; Analítica</h1>
      <div class="muted">Monitorização de serviços, telemetria OCR (Keras &rarr; Qwen) e configuração remota</div>
    </div>
    <div id="hdrActions" class="hidden" style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <span class="muted"><span id="liveDot" class="dot"></span><span id="lastUpdate"></span></span>
      <select id="refreshSel" onchange="restartTimer()" style="width:auto;padding:7px 10px;">
        <option value="2000">Automático: 2s</option>
        <option value="3000" selected>Automático: 3s</option>
        <option value="5000">Automático: 5s</option>
        <option value="10000">Automático: 10s</option>
        <option value="0">Automático: Pausa</option>
      </select>
      <button class="sec" onclick="loadStats(true)">Atualizar</button>
      <button class="sec" onclick="logout()">Sair</button>
    </div>
  </header>

  <form id="loginBox" class="card" style="max-width:420px;margin:40px auto;" onsubmit="event.preventDefault(); login();">
    <h2 style="margin-top:0;font-size:1.1rem;">Iniciar Sessão (Administrador)</h2>
    <div style="margin-bottom:10px;"><label>Utilizador de Administração</label><input id="uId" placeholder="utilizador" /></div>
    <div style="margin-bottom:14px;"><label>Palavra-passe</label><input id="uPw" type="password" placeholder="••••••••" /></div>
    <button id="loginBtn" type="submit" style="width:100%;">Entrar</button>
    <div id="loginErr" class="muted" style="color:var(--err);margin-top:8px;"></div>
  </form>

  <div id="dash" class="hidden">
    <div id="connBanner" class="banner hidden"></div>
    <div class="tabs" role="tablist">
      <button type="button" class="tab-btn active" data-tab="overview" onclick="switchTab('overview')">Visão Geral</button>
      <button type="button" class="tab-btn" data-tab="hardware" onclick="switchTab('hardware')">Recursos &amp; GPU</button>
      <button type="button" class="tab-btn" data-tab="ocr" onclick="switchTab('ocr')">OCR &amp; Modelos</button>
      <button type="button" class="tab-btn" data-tab="mgmt" onclick="switchTab('mgmt')">Utilizadores &amp; Equações</button>
    </div>

    <div id="tab-overview" class="tab-panel">
      <div class="grid" id="healthGrid"></div>
      <div class="grid" id="kpiGrid"></div>
      <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(380px,1fr));">
        <div class="card">
          <h2 style="margin-top:0;font-size:1.05rem;">Latência Recente — Últimos 100 (Keras vs. Qwen)</h2>
          <div id="latencyChart" class="muted">Sem registos para gráfico.</div>
        </div>
        <div class="card">
          <h2 style="margin-top:0;font-size:1.05rem;">Análise de Motivos de Alternância</h2>
          <div id="reasonBars" class="muted">Sem eventos de alternância registados.</div>
        </div>
      </div>
    </div>

    <div id="tab-hardware" class="tab-panel hidden">
      <div class="card" id="hwCard">
        <h2 style="margin-top:0;font-size:1.05rem;">Recursos do Servidor (CPU · RAM · GPU)</h2>
        <div class="grid" id="hwGrid" style="margin-bottom:0;"></div>
      </div>
      <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(340px,1fr));">
        <div class="card">
          <h2 style="margin-top:0;font-size:1.05rem;">Histórico de CPU (%)</h2>
          <div id="hwChartCpu" class="muted">A recolher amostras...</div>
        </div>
        <div class="card">
          <h2 style="margin-top:0;font-size:1.05rem;">Histórico de Memória RAM (%)</h2>
          <div id="hwChartRam" class="muted">A recolher amostras...</div>
        </div>
        <div class="card">
          <h2 style="margin-top:0;font-size:1.05rem;">Histórico de GPU &amp; VRAM (%)</h2>
          <div id="hwChartGpu" class="muted">A recolher amostras...</div>
        </div>
      </div>
    </div>

    <div id="tab-ocr" class="tab-panel hidden">
      <div class="card">
      <h2 style="margin-top:0;font-size:1.05rem;">Configuração Remota do OCR</h2>
      <div class="row">
        <div>
          <label>Modo Padrão</label>
          <select id="cfgMode">
            <option value="auto">Automático (Keras + Alternância Qwen)</option>
            <option value="keras">Apenas Keras</option>
            <option value="qwen">Apenas Qwen</option>
          </select>
        </div>
        <div><label>Limite de Pedidos OCR (/min)</label><input id="cfgRate" type="number" step="1" min="1" max="300" /></div>
        <div style="display:flex;gap:8px;">
          <button id="saveCfgBtn" onclick="saveConfig()">Guardar Configuração</button>
          <button type="button" class="sec" onclick="resetDefaults()">Repor Padrões</button>
        </div>
      </div>

      <div id="kerasPoolRow" style="background:#0f172a;border:1px solid var(--border);border-radius:10px;padding:12px;margin-top:12px;">
        <div style="font-size:0.86rem;font-weight:700;color:#cbd5e1;margin-bottom:10px;">Gestão Elástica de Instâncias Keras</div>
        <div class="row">
          <div><label>Mín. Instâncias Ativas (1–6)</label><input id="cfgKerasMinW" type="number" step="1" min="1" max="6" /></div>
          <div><label>Máx. Instâncias Elásticas (1–6)</label><input id="cfgKerasMaxW" type="number" step="1" min="1" max="6" /></div>
          <div><label>Descarregar após Inatividade (seg, 15–3600)</label><input id="cfgKerasIdleS" type="number" step="15" min="15" max="3600" /></div>
        </div>
      </div>

      <div id="kerasParamsRow" style="background:#0f172a;border:1px solid var(--border);border-radius:10px;padding:12px;margin-top:12px;">
        <div style="font-size:0.86rem;font-weight:700;color:var(--accent);margin-bottom:10px;">Modelo Keras (DenseNet121 + Transformer)</div>
        <div class="row">
          <div><label>Pesquisa em Feixe (1–16)</label><input id="cfgKerasBeam" type="number" step="1" min="1" max="16" /></div>
          <div><label>TTA (Múltiplas Vistas)</label><select id="cfgKerasTta"><option value="true">Sim (3 vistas)</option><option value="false">Não (1 vista)</option></select></div>
          <div><label>Limpeza de Imagem RGB</label><select id="cfgKerasClean"><option value="true">Sim</option><option value="false">Não</option></select></div>
        </div>
        <div class="row" style="margin-top:10px;">
          <div id="cfgMeanWrap"><label>Confiança Média Mín. (Alternância)</label><input id="cfgMean" type="number" step="0.01" min="0" max="1" /></div>
          <div id="cfgMinWrap"><label>Confiança Mín. por Símbolo (Alternância)</label><input id="cfgMin" type="number" step="0.01" min="0" max="1" /></div>
          <div id="cfgHwWrap"><label>Proporção Máx. Altura/Largura (0=desativado)</label><input id="cfgHw" type="number" step="0.05" min="0" max="5" /></div>
        </div>
      </div>

      <div id="qwenParamsRow" style="background:#0f172a;border:1px solid var(--border);border-radius:10px;padding:12px;margin-top:12px;">
        <div style="font-size:0.86rem;font-weight:700;color:#22c55e;margin-bottom:10px;">Modelo Qwen2.5-VL-3B + LoRA</div>
        <div class="row">
          <div><label>Pesquisa em Feixe (1–8)</label><input id="cfgQwenBeams" type="number" step="1" min="1" max="8" /></div>
          <div><label>Máx. de Tokens (16–512)</label><input id="cfgQwenMaxTok" type="number" step="8" min="16" max="512" /></div>
          <div><label>Penalização de Repetição (1.0–2.0)</label><input id="cfgQwenRepPen" type="number" step="0.05" min="1.0" max="2.0" /></div>
          <div><label>Limpeza de Imagem RGB</label><select id="cfgQwenClean"><option value="false">Não</option><option value="true">Sim</option></select></div>
        </div>
      </div>
      <div id="cfgMsg" class="muted" style="margin-top:8px;"></div>
    </div>

    <div class="card">
      <h2 style="margin-top:0;font-size:1.05rem;">Testar OCR em Direto</h2>
      <div class="row">
        <div><label>Imagem da Equação</label><input id="ocrTestFile" type="file" accept="image/*" /></div>
        <div>
          <label>Modo de Teste</label>
          <select id="ocrTestMode">
            <option value="auto">Automático (2 Níveis)</option>
            <option value="keras">Apenas Keras</option>
            <option value="qwen">Apenas Qwen</option>
          </select>
        </div>
        <div><button id="ocrTestBtn" onclick="runOcrTest()">Testar OCR</button></div>
      </div>
      <div id="ocrTestOut" class="muted" style="margin-top:10px;"></div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <h2 style="margin:0;font-size:1.05rem;">Registos Recentes de OCR</h2>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <select id="fBackend" onchange="renderLogs()" style="width:auto;padding:6px 8px;">
            <option value="">Motor: Todos</option><option value="keras">keras</option><option value="qwen">qwen</option>
          </select>
          <select id="fFallback" onchange="renderLogs()" style="width:auto;padding:6px 8px;">
            <option value="">Alternância: Todas</option><option value="1">SIM</option><option value="0">não</option>
          </select>
          <select id="fStatus" onchange="renderLogs()" style="width:auto;padding:6px 8px;">
            <option value="">Estado: Todos</option><option value="1">OK</option><option value="0">ERRO</option>
          </select>
          <select id="fLimit" onchange="loadStats(true)" style="width:auto;padding:6px 8px;">
            <option value="25" selected>25</option><option value="50">50</option><option value="100">100</option>
          </select>
          <button class="sec" onclick="exportLogsCsv()">Exportar CSV</button>
          <button id="clearLogsBtn" class="danger" onclick="clearLogs()">Limpar Registos</button>
        </div>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>Hora (UTC)</th><th>Modo</th><th>Motor</th><th>Alternância</th><th>Motivo</th><th>LaTeX</th><th>Confiança Keras (Méd / Mín)</th><th>Latência</th><th>Estado</th></tr></thead>
          <tbody id="logsBody"></tbody>
        </table>
      </div>
    </div>
    </div>

    <div id="tab-mgmt" class="tab-panel hidden">
      <div class="card" style="padding:12px 16px;">
      <div class="row" style="grid-template-columns:1fr auto;">
        <div><label>Pesquisar Utilizadores ou Equações</label><input id="mgmtSearch" oninput="renderMgmt()" placeholder="Filtrar por utilizador, email, título ou expressão..." /></div>
        <div><button class="sec" onclick="exportBackupJson()">Exportar Cópia de Segurança (JSON)</button></div>
      </div>
    </div>

    <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(420px,1fr));">
      <div class="card">
        <h2 style="margin-top:0;font-size:1.05rem;">Gestão Remota — Utilizadores</h2>
        <div style="overflow-x:auto;">
          <table>
            <thead><tr><th>Utilizador</th><th>Email</th><th>Equações</th><th>Criado (UTC)</th><th>Ação</th></tr></thead>
            <tbody id="usersBody"></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2 style="margin-top:0;font-size:1.05rem;">Gestão Remota — Equações</h2>
        <div style="overflow-x:auto;">
          <table>
            <thead><tr><th>Título</th><th>Expressão</th><th>Dono</th><th>Ação</th></tr></thead>
            <tbody id="eqsBody"></tbody>
          </table>
        </div>
      </div>
    </div>
    </div>
  </div>
</div>

<script>
const BASE = location.pathname.startsWith('/api') ? '/api' : '';
let timer = null;
let inFlight = false;
let cfgDirty = false;
let lastStats = null;
const tok = () => sessionStorage.getItem('admin_jwt') || '';

function switchTab(tabName) {
  const valid = ['overview', 'hardware', 'ocr', 'mgmt'];
  const target = valid.includes(tabName) ? tabName : 'overview';
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.tab === target);
  });
  document.querySelectorAll('.tab-panel').forEach(panel => {
    panel.classList.toggle('hidden', panel.id !== 'tab-' + target);
  });
  sessionStorage.setItem('admin_tab', target);
}

function updateConfigVisibility() {
  const mode = (document.getElementById('cfgMode') || {}).value || 'auto';
  const showKeras = mode === 'auto' || mode === 'keras';
  const showQwen = mode === 'auto' || mode === 'qwen';
  const showFallback = mode === 'auto';
  const toggle = (id, show) => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle('hidden', !show);
  };
  toggle('kerasPoolRow', showKeras);
  toggle('kerasParamsRow', showKeras);
  toggle('qwenParamsRow', showQwen);
  toggle('cfgMeanWrap', showFallback);
  toggle('cfgMinWrap', showFallback);
  toggle('cfgHwWrap', showFallback);
}

['cfgMode', 'cfgMean', 'cfgMin', 'cfgHw', 'cfgRate', 'cfgKerasBeam', 'cfgKerasTta', 'cfgKerasClean', 'cfgKerasMinW', 'cfgKerasMaxW', 'cfgKerasIdleS', 'cfgQwenBeams', 'cfgQwenMaxTok', 'cfgQwenRepPen', 'cfgQwenClean'].forEach(id => {
  const el = document.getElementById(id);
  if (el) {
    el.addEventListener('input', () => { cfgDirty = true; });
    el.addEventListener('change', () => {
      cfgDirty = true;
      if (id === 'cfgMode') updateConfigVisibility();
    });
  }
});
updateConfigVisibility();

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function normalizeLatexForRender(tex) {
  const bs = String.fromCharCode(92);
  const s = String(tex ?? '').split(String.fromCharCode(0x2212)).join('-');
  const cmds = 'sinh|cosh|tanh|arcsin|arccos|arctan|simeq|triangleleft|triangleright|triangleq|angle|triangle|perp|parallel|sim|cong|approx|equiv|neq|leq|geq|pm|mp|times|div|cdot|circ|sin|cos|tan|cot|sec|csc|log|ln|lim|sum|prod|sqrt|infty|alpha|beta|gamma|delta|theta|lambda|mu|sigma|omega|phi|psi|rho|tau|pi|Delta|Sigma|Omega|Gamma|Theta|Lambda|Phi|Psi|Pi';
  return s.replace(new RegExp(bs + bs + '(' + cmds + ')(?=[A-Za-z])', 'g'), bs + '$1 ');
}

function renderMath(tex, displayMode = false) {
  if (!tex) return '—';
  const norm = normalizeLatexForRender(tex);
  if (window.katex && typeof window.katex.renderToString === 'function') {
    try {
      return window.katex.renderToString(norm, { throwOnError: false, displayMode: !!displayMode });
    } catch (e) {}
  }
  return `<span style="font-family:ui-monospace,monospace;">${esc(norm)}</span>`;
}

function formatError(detail, fallback) {
  if (!detail) return fallback;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail.map(e => (e && typeof e === 'object' ? (e.msg || JSON.stringify(e)) : String(e))).join('; ');
  }
  if (typeof detail === 'object') return detail.msg || detail.message || JSON.stringify(detail);
  return String(detail);
}

async function login() {
  document.getElementById('loginErr').textContent = '';
  const username = document.getElementById('uId').value.trim();
  const password = document.getElementById('uPw').value;
  if (!username || !password) {
    document.getElementById('loginErr').textContent = 'Preencha o utilizador e a palavra-passe.';
    return;
  }
  const r = await fetch(BASE + '/admin/login', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({username, password})
  });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) { document.getElementById('loginErr').textContent = formatError(d.detail, 'Credenciais inválidas.'); return; }
  sessionStorage.setItem('admin_jwt', d.access_token);
  showDash();
}

function logout() {
  sessionStorage.removeItem('admin_jwt');
  if (timer) clearInterval(timer);
  document.getElementById('dash').classList.add('hidden');
  document.getElementById('hdrActions').classList.add('hidden');
  document.getElementById('loginBox').classList.remove('hidden');
}

function svcBadge(ok, label) {
  return `<span class="badge ${ok ? 'ok' : 'err'}">${label}</span>`;
}

async function loadStats(force = false) {
  if (inFlight || (!force && document.hidden)) return;
  inFlight = true;
  const banner = document.getElementById('connBanner');
  try {
    const lim = parseInt((document.getElementById('fLimit') || {}).value || '25', 10);
    const r = await fetch(BASE + '/admin/stats?limit=' + lim, { headers: {'Authorization': 'Bearer ' + tok()} });
    if (r.status === 401 || r.status === 403) { logout(); return; }
    if (!r.ok) {
      banner.textContent = 'Erro ao atualizar métricas (' + r.status + '). A tentar novamente...';
      banner.classList.remove('hidden');
      return;
    }
    banner.classList.add('hidden');
    const d = await r.json();
    lastStats = d;
    const s = d.services, sum = d.summary, cfg = d.config;

    const ocrOk = !!(s.ocr && s.ocr.reachable && s.ocr.model_loaded);
    const fbOk = !!(s.ocr_fallback && s.ocr_fallback.reachable && s.ocr_fallback.model_loaded);
    const gpuLine = g => {
      if (!g || !g.available) return '';
      const used = (g.vram_used_mb !== null && g.vram_used_mb !== undefined) ? g.vram_used_mb : g.allocated_mb;
      const tot = (g.vram_total_mb !== null && g.vram_total_mb !== undefined) ? g.vram_total_mb : g.total_mb;
      return `<div class="muted" style="font-size:.75rem;margin-top:4px;">VRAM: ${used} / ${tot} MB</div>`;
    };
    const poolLine = p => {
      if (!p) return '';
      return `<div class="muted" style="font-size:.75rem;margin-top:4px;">Instâncias: ${p.loaded}/${p.max_workers} carregadas · ${p.busy} ocupadas · mín. ${p.min_workers}</div>`;
    };
    const ocrBadge = (svc, defName) => {
      if (!svc || !svc.reachable) return svcBadge(false, 'INATIVO');
      if (svc.model_loaded) return svcBadge(true, 'PRONTO · ' + esc(svc.device || ''));
      return '<span class="badge warn">EM ESPERA</span>';
    };
    document.getElementById('healthGrid').innerHTML = `
      <div class="card"><div class="muted">API FastAPI</div><div class="kpi">${svcBadge(true, 'ATIVO')}</div></div>
      <div class="card"><div class="muted">Base de Dados (${esc(s.database.engine)})</div><div class="kpi">${svcBadge(s.database.status==='ok', s.database.status==='ok' ? 'ATIVO' : esc(s.database.status.toUpperCase()))}</div></div>
      <div class="card"><div class="muted">OCR Primário (${esc(s.ocr.backend || 'keras')})</div><div class="kpi">${ocrBadge(s.ocr, 'keras')}</div>${poolLine(s.ocr.pool)}${gpuLine(s.ocr.gpu)}</div>
      <div class="card"><div class="muted">OCR Alternativo (${esc(s.ocr_fallback.backend || 'qwen')})</div><div class="kpi">${ocrBadge(s.ocr_fallback, 'qwen')}</div>${gpuLine(s.ocr_fallback.gpu)}</div>
    `;

    const kLat = sum.avg_keras_latency_ms !== null && sum.avg_keras_latency_ms !== undefined ? sum.avg_keras_latency_ms + 'ms' : '—';
    const qLat = sum.avg_qwen_latency_ms !== null && sum.avg_qwen_latency_ms !== undefined ? sum.avg_qwen_latency_ms + 'ms' : '—';
    const rpsStr = (sum.active_req_per_s !== null && sum.active_req_per_s !== undefined) ? `${Number(sum.active_req_per_s).toFixed(2)} p/s` : '—';
    document.getElementById('kpiGrid').innerHTML = `
      <div class="card"><div class="muted">Utilizadores / Equações</div><div class="kpi">${sum.total_users} / ${sum.total_equations}</div></div>
      <div class="card"><div class="muted">Pedidos OCR (Keras / Qwen)</div><div class="kpi">${sum.total_ocr_requests} <span class="muted">(${sum.keras_count} / ${sum.qwen_count})</span></div></div>
      <div class="card"><div class="muted">Pedidos / seg</div><div class="kpi">${rpsStr}</div></div>
      <div class="card"><div class="muted">Latência (Keras / Qwen)</div><div class="kpi">${kLat} <span class="muted">/ ${qLat}</span></div></div>
      <div class="card"><div class="muted">Confiança Média Keras</div><div class="kpi">${sum.avg_confidence !== null ? (sum.avg_confidence*100).toFixed(1)+'%' : '—'}</div></div>
    `;

    const hw = d.hardware || {};
    const barCol = pct => (pct === null || pct === undefined) ? 'var(--accent)' : (pct >= 90 ? 'var(--err)' : (pct >= 75 ? 'var(--warn)' : 'var(--ok)'));
    const hwMeter = (title, mainVal, pct, sub) => `
      <div style="background:#0f172a;border:1px solid var(--border);border-radius:10px;padding:12px;">
        <div class="muted">${esc(title)}</div>
        <div class="kpi" style="font-size:1.2rem;margin-top:4px;">${esc(mainVal)}</div>
        ${pct !== null && pct !== undefined ? `<div class="bar-track" style="margin-top:8px;"><div class="bar-fill" style="width:${Math.min(100, Math.max(0, pct))}%;background:${barCol(pct)};"></div></div>` : ''}
        <div class="muted" style="font-size:.75rem;margin-top:6px;">${esc(sub)}</div>
      </div>
    `;
    const cpu = hw.cpu || {}, ram = hw.ram || {}, disk = hw.disk || {}, gpu = hw.gpu || null;
    let gpuHtml = hwMeter('GPU', 'Indisponível', null, 'Sem telemetria CUDA');
    if (gpu && gpu.available) {
      const gVramUsed = (gpu.vram_used_mb !== null && gpu.vram_used_mb !== undefined) ? gpu.vram_used_mb : gpu.allocated_mb;
      const gVramTot = (gpu.vram_total_mb !== null && gpu.vram_total_mb !== undefined) ? gpu.vram_total_mb : gpu.total_mb;
      const gPct = (gpu.vram_pct !== null && gpu.vram_pct !== undefined) ? gpu.vram_pct : (gVramTot ? Math.round(gVramUsed / gVramTot * 1000) / 10 : null);
      const loadStr = (gpu.utilization_pct !== null && gpu.utilization_pct !== undefined) ? `Carga ${gpu.utilization_pct}%` : 'CUDA ativo';
      const tempStr = (gpu.temperature_c !== null && gpu.temperature_c !== undefined) ? ` · ${gpu.temperature_c}°C` : '';
      const pwrStr = (gpu.power_w !== null && gpu.power_w !== undefined) ? ` · ${gpu.power_w}W` : '';
      gpuHtml = hwMeter(
        gpu.device_name || 'GPU',
        `${gVramUsed} / ${gVramTot} MB`,
        gPct,
        `${loadStr}${tempStr}${pwrStr}`
      );
    }
    document.getElementById('hwGrid').innerHTML =
      hwMeter('CPU', cpu.percent !== null && cpu.percent !== undefined ? `${cpu.percent}%` : '—', cpu.percent, `${cpu.cores || 1} vCPUs`) +
      hwMeter('Memória RAM', ram.used_gb !== null && ram.used_gb !== undefined ? `${ram.used_gb} / ${ram.total_gb} GB` : '—', ram.percent, ram.percent !== null && ram.percent !== undefined ? `${ram.percent}% em uso` : 'psutil indisponível') +
      gpuHtml;

    renderHardwareChart(hw.history || []);
    renderLatencyChart(d.latency_series || []);

    const reasons = Object.entries(d.fallback_reasons || {});
    const maxR = reasons.reduce((m, [, c]) => Math.max(m, c), 1);
    document.getElementById('reasonBars').innerHTML = reasons.length ? reasons.map(([r, c]) => `
      <div class="bar-row">
        <span style="min-width:170px;">${esc(r)}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(c / maxR * 100).toFixed(1)}%"></div></div>
        <b style="min-width:34px;text-align:right;">${c}</b>
      </div>
    `).join('') : '<span class="muted">Sem eventos de alternância registados.</span>';

    if (!cfgDirty) {
      document.getElementById('cfgMode').value = cfg.ocr_default_mode;
      document.getElementById('cfgMean').value = cfg.keras_fallback_mean_prob;
      document.getElementById('cfgMin').value = cfg.keras_fallback_min_prob;
      document.getElementById('cfgHw').value = cfg.keras_max_hw_ratio;
      document.getElementById('cfgRate').value = cfg.ocr_rate_limit_per_min;
      document.getElementById('cfgKerasBeam').value = cfg.keras_beam_size;
      document.getElementById('cfgKerasTta').value = String(!!cfg.keras_use_tta);
      document.getElementById('cfgKerasClean').value = String(!!cfg.keras_clean_rgb);
      document.getElementById('cfgKerasMinW').value = cfg.keras_min_workers;
      document.getElementById('cfgKerasMaxW').value = cfg.keras_max_workers;
      document.getElementById('cfgKerasIdleS').value = cfg.keras_idle_timeout_s;
      document.getElementById('cfgQwenBeams').value = cfg.qwen_num_beams;
      document.getElementById('cfgQwenMaxTok').value = cfg.qwen_max_new_tokens;
      document.getElementById('cfgQwenRepPen').value = cfg.qwen_repetition_penalty;
      document.getElementById('cfgQwenClean').value = String(!!cfg.qwen_clean_rgb);
      updateConfigVisibility();
    }

    renderLogs();
    renderMgmt();
    document.getElementById('lastUpdate').textContent = 'Atualizado às ' + new Date().toLocaleTimeString();
  } catch (e) {
    banner.textContent = 'Ligação perdida com o servidor. A tentar reconectar...';
    banner.classList.remove('hidden');
  } finally {
    inFlight = false;
  }
}

window._hwCharts = window._hwCharts || {};

function renderHwSvgChart(elId, history, seriesList, showTemp) {
  const el = document.getElementById(elId);
  if (!el) return;
  const pts = history || [];
  window._hwCharts[elId] = { pts, seriesList, showTemp };
  if (!pts.length) { el.innerHTML = '<span class="muted">A recolher amostras...</span>'; return; }
  const w = 600, h = 160, padL = 34, padR = 10, padT = 10, padB = 22;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const xFor = i => pts.length === 1 ? padL + plotW / 2 : padL + (i / (pts.length - 1)) * plotW;
  const yFor = pct => padT + (1 - Math.min(100, Math.max(0, pct)) / 100) * plotH;

  const gridLines = [0, 25, 50, 75, 100].map(v => {
    const y = yFor(v).toFixed(1);
    return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#334155" stroke-dasharray="3,3" stroke-width="1" />` +
           `<text x="${padL - 5}" y="${parseFloat(y) + 3}" text-anchor="end" fill="#94a3b8" font-size="10">${v}%</text>`;
  }).join('');

  const buildPoly = (key, color) => {
    const segments = [];
    let cur = [];
    pts.forEach((p, i) => {
      const val = p[key];
      if (val !== null && val !== undefined) {
        cur.push(`${xFor(i).toFixed(1)},${yFor(val).toFixed(1)}`);
      } else if (cur.length) {
        segments.push(cur);
        cur = [];
      }
    });
    if (cur.length) segments.push(cur);
    return segments.map(seg => {
      if (seg.length === 1) {
        const [cx, cy] = seg[0].split(',');
        return `<circle cx="${cx}" cy="${cy}" r="3" fill="${color}" />`;
      }
      return `<polyline fill="none" stroke="${color}" stroke-width="2" points="${seg.join(' ')}" />`;
    }).join('');
  };

  const firstTs = (pts[0].ts || '').slice(11, 19);
  const lastTs = (pts[pts.length - 1].ts || '').slice(11, 19);
  const legendHtml = seriesList.map(s => `<span class="legend-item"><span class="legend-swatch" style="background:${s.color};"></span>${esc(s.label)} %</span>`).join('');
  el.innerHTML = `<div class="chart-wrap">
    <svg id="${elId}_svg" viewBox="0 0 ${w} ${h}" style="width:100%;height:170px;display:block;cursor:crosshair;"
         onmousemove="onHwChartMove(event,'${elId}')" ontouchmove="onHwChartMove(event,'${elId}')"
         onmouseleave="hideHwChartTip('${elId}')" ontouchend="hideHwChartTip('${elId}')">
      ${gridLines}
      ${seriesList.map(s => buildPoly(s.key, s.color)).join('')}
      <line id="${elId}_guide" x1="0" y1="${padT}" x2="0" y2="${h - padB}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,3" style="display:none;" />
      <text x="${padL}" y="${h - 4}" fill="#94a3b8" font-size="10">${esc(firstTs)}</text>
      <text x="${w - padR}" y="${h - 4}" text-anchor="end" fill="#94a3b8" font-size="10">${esc(lastTs)} (${pts.length})</text>
    </svg>
    <div id="${elId}_tip" class="chart-tip hidden"></div>
    <div class="legend">${legendHtml}</div>
  </div>`;
}

function renderHardwareChart(history) {
  renderHwSvgChart('hwChartCpu', history, [{key: 'cpu_pct', label: 'CPU', color: '#38bdf8'}], false);
  renderHwSvgChart('hwChartRam', history, [{key: 'ram_pct', label: 'RAM', color: '#a855f7'}], false);
  renderHwSvgChart('hwChartGpu', history, [{key: 'gpu_pct', label: 'Carga GPU', color: '#22c55e'}, {key: 'vram_pct', label: 'VRAM', color: '#f59e0b'}], true);
}

function onHwChartMove(evt, elId) {
  const meta = (window._hwCharts || {})[elId];
  const svg = document.getElementById(elId + '_svg');
  const tip = document.getElementById(elId + '_tip');
  const guide = document.getElementById(elId + '_guide');
  if (!meta || !meta.pts.length || !svg || !tip) return;
  const pts = meta.pts;
  const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
  const rect = svg.getBoundingClientRect();
  const relX = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(rect.width, 1)));
  const idx = Math.min(pts.length - 1, Math.max(0, Math.round(relX * (pts.length - 1))));
  const p = pts[idx];
  const padL = 34, padR = 10, plotW = 600 - padL - padR;
  const gx = pts.length === 1 ? padL + plotW / 2 : padL + (idx / (pts.length - 1)) * plotW;
  if (guide) {
    guide.setAttribute('x1', gx.toFixed(1));
    guide.setAttribute('x2', gx.toFixed(1));
    guide.style.display = 'block';
  }
  const fmt = v => (v !== null && v !== undefined) ? v + '%' : '—';
  const valsHtml = meta.seriesList.map(s => `${esc(s.label)}: <b>${fmt(p[s.key])}</b>`).join(' · ');
  const temp = (meta.showTemp && p.temp_c !== null && p.temp_c !== undefined) ? ` · ${p.temp_c}°C` : '';
  tip.innerHTML = `<b>${esc((p.ts || '').replace('T', ' ').slice(0, 19))} UTC</b><br>${valsHtml}${esc(temp)}`;
  tip.classList.remove('hidden');
  const tipLeft = Math.min(Math.max(8, clientX - rect.left + 12), Math.max(8, rect.width - 190));
  tip.style.left = tipLeft + 'px';
}

function hideHwChartTip(elId) {
  const tip = document.getElementById(elId + '_tip');
  const guide = document.getElementById(elId + '_guide');
  if (tip) tip.classList.add('hidden');
  if (guide) guide.style.display = 'none';
}

function renderLatencyChart(series) {
  const el = document.getElementById('latencyChart');
  const pts = (series || []).filter(l => l.latency_ms !== null && l.latency_ms !== undefined).slice(0, 100).reverse();
  window._latPts = pts;
  if (!pts.length) { el.innerHTML = '<span class="muted">Sem registos para gráfico.</span>'; return; }
  const maxMs = Math.max(...pts.map(p => p.latency_ms), 1);
  const w = 1000, h = 100;
  const step = w / pts.length;
  const bw = Math.max(0.8, step * 0.85);
  const bars = pts.map((p, i) => {
    const bh = Math.max(2, (p.latency_ms / maxMs) * (h - 10));
    const x = (i * step).toFixed(2);
    const y = (h - bh).toFixed(2);
    const fill = p.backend === 'qwen' ? '#f59e0b' : '#38bdf8';
    return `<rect x="${x}" y="${y}" width="${bw.toFixed(2)}" height="${bh.toFixed(2)}" fill="${fill}"/>`;
  }).join('');
  el.innerHTML = `<div class="chart-wrap"><svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" onmousemove="onLatHover(event, this)" onmouseleave="onLatLeave()" style="width:100%;height:105px;display:block;cursor:crosshair;">${bars}<line id="latCross" x1="0" y1="0" x2="0" y2="${h}" stroke="#f8fafc" stroke-width="1.5" opacity="0"/></svg><div id="latTip" class="chart-tip hidden"></div></div><div class="muted" style="display:flex;justify-content:space-between;margin-top:4px;"><span><span style="color:#38bdf8;">&#9632;</span> keras &nbsp;<span style="color:#f59e0b;">&#9632;</span> qwen</span><span>N=${pts.length} · Máx: ${maxMs.toFixed(0)} ms</span></div>`;
}

function onLatHover(ev, svg) {
  const pts = window._latPts || [];
  const tip = document.getElementById('latTip');
  const cross = document.getElementById('latCross');
  if (!pts.length || !tip) return;
  const rect = svg.getBoundingClientRect();
  const relX = Math.max(0, Math.min(rect.width - 1, ev.clientX - rect.left));
  const idx = Math.min(pts.length - 1, Math.max(0, Math.floor((relX / rect.width) * pts.length)));
  const p = pts[idx];
  if (cross) {
    const cx = ((idx + 0.5) * (1000 / pts.length)).toFixed(2);
    cross.setAttribute('x1', cx);
    cross.setAttribute('x2', cx);
    cross.setAttribute('opacity', '0.75');
  }
  const conf = p.confidence !== null && p.confidence !== undefined
    ? (p.confidence * 100).toFixed(1) + '%' + (p.min_token_prob !== null && p.min_token_prob !== undefined ? ' (mín ' + (p.min_token_prob * 100).toFixed(1) + '%)' : '')
    : '—';
  const fb = p.fallback_used ? ('SIM' + (p.fallback_reason ? ' · ' + esc(p.fallback_reason) : '')) : 'não';
  tip.innerHTML = `<div><b>#${idx + 1}</b> · ${(p.created_at || '').slice(0, 19).replace('T', ' ')} UTC</div><div>Motor: <b>${esc(p.backend)}</b> (${esc(p.requested_mode || 'auto')}) · <b>${p.latency_ms} ms</b></div><div>Confiança Keras: ${conf}</div><div>Alternância: ${fb} · Estado: ${p.success ? 'OK' : 'ERRO'}</div>`;
  tip.classList.remove('hidden');
  const flipLeft = relX > rect.width * 0.6;
  tip.style.left = flipLeft ? 'auto' : Math.min(rect.width - 20, relX + 12) + 'px';
  tip.style.right = flipLeft ? Math.max(8, rect.width - relX + 12) + 'px' : 'auto';
}

function onLatLeave() {
  const tip = document.getElementById('latTip');
  const cross = document.getElementById('latCross');
  if (tip) tip.classList.add('hidden');
  if (cross) cross.setAttribute('opacity', '0');
}

function renderLogs() {
  if (!lastStats) return;
  const fb = document.getElementById('fBackend').value;
  const ff = document.getElementById('fFallback').value;
  const fs = document.getElementById('fStatus').value;
  const rows = (lastStats.recent_logs || []).filter(l => {
    if (fb && l.backend !== fb) return false;
    if (ff !== '' && String(l.fallback_used ? 1 : 0) !== ff) return false;
    if (fs !== '' && String(l.success ? 1 : 0) !== fs) return false;
    return true;
  });
  document.getElementById('logsBody').innerHTML = rows.map(l => `
    <tr>
      <td>${(l.created_at||'').slice(11,19)}</td>
      <td>${esc(l.requested_mode)}</td>
      <td><b>${esc(l.backend)}</b></td>
      <td>${l.fallback_used ? '<span class="badge warn">SIM</span>' : 'não'}</td>
      <td class="muted">${esc(l.fallback_reason || '—')}</td>
      <td class="math-cell" title="${esc(l.latex || '')}">${renderMath(l.latex, false)}</td>
      <td>${l.confidence !== null && l.confidence !== undefined ? ((l.confidence*100).toFixed(1)+'%' + (l.min_token_prob !== null && l.min_token_prob !== undefined ? ' <span class="muted">(mín '+(l.min_token_prob*100).toFixed(1)+'%)</span>' : '')) : '—'}</td>
      <td>${l.latency_ms !== null && l.latency_ms !== undefined ? l.latency_ms+' ms' : '—'}</td>
      <td>${l.success ? '<span class="badge ok">OK</span>' : '<span class="badge err">ERRO</span>'}</td>
    </tr>
  `).join('') || '<tr><td colspan="9" class="muted">Sem registos correspondentes.</td></tr>';
}

function renderMgmt() {
  if (!lastStats) return;
  const q = (document.getElementById('mgmtSearch').value || '').trim().toLowerCase();
  const users = (lastStats.users || []).filter(u => !q || (u.username||'').toLowerCase().includes(q) || (u.email||'').toLowerCase().includes(q));
  const eqs = (lastStats.equations || []).filter(e => !q || (e.title||'').toLowerCase().includes(q) || (e.expression||'').toLowerCase().includes(q) || (e.owner_username||'').toLowerCase().includes(q));

  document.getElementById('usersBody').innerHTML = users.map(u => `
    <tr>
      <td><b>${esc(u.username)}</b></td>
      <td class="muted">${esc(u.email)}</td>
      <td>${u.eq_count}</td>
      <td class="muted">${(u.created_at||'').slice(0,10)}</td>
      <td><button class="danger" data-user-id="${esc(u.id)}" onclick="deleteUser(this.dataset.userId, this)">Eliminar</button></td>
    </tr>
  `).join('') || '<tr><td colspan="5" class="muted">Sem utilizadores.</td></tr>';

  document.getElementById('eqsBody').innerHTML = eqs.map(e => `
    <tr>
      <td><b>${esc(e.title)}</b></td>
      <td class="muted" style="max-width:180px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(e.expression)}</td>
      <td class="muted">${esc(e.owner_username || 'pública')}</td>
      <td>${e.id === 'eq_1' ? '<span class="muted">padrão</span>' : `<button class="danger" data-eq-id="${esc(e.id)}" onclick="deleteEq(this.dataset.eqId, this)">Eliminar</button>`}</td>
    </tr>
  `).join('') || '<tr><td colspan="4" class="muted">Sem equações.</td></tr>';
}

async function clearLogs() {
  if (!confirm('Limpar todos os registos de OCR?')) return;
  const btn = document.getElementById('clearLogsBtn');
  btn.disabled = true;
  try {
    const r = await fetch(BASE + '/admin/logs', { method: 'DELETE', headers: {'Authorization': 'Bearer ' + tok()} });
    if (r.ok) loadStats(true);
  } finally { btn.disabled = false; }
}

async function exportLogsCsv() {
  const r = await fetch(BASE + '/admin/logs/export', { headers: {'Authorization': 'Bearer ' + tok()} });
  if (!r.ok) return;
  const blob = await r.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'ocr_logs.csv'; a.click();
  URL.revokeObjectURL(url);
}

async function exportBackupJson() {
  const r = await fetch(BASE + '/admin/backup', { headers: {'Authorization': 'Bearer ' + tok()} });
  if (!r.ok) return;
  const blob = await r.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'projeto_grupo_backup.json'; a.click();
  URL.revokeObjectURL(url);
}

async function deleteEq(id, btn) {
  if (!confirm('Eliminar a equação ' + id + '?')) return;
  if (btn) btn.disabled = true;
  try {
    const r = await fetch(BASE + '/admin/equations/' + encodeURIComponent(id), {
      method: 'DELETE', headers: {'Authorization': 'Bearer ' + tok()}
    });
    if (r.ok) loadStats(true);
  } finally { if (btn) btn.disabled = false; }
}

async function deleteUser(id, btn) {
  if (!confirm('Eliminar utilizador ' + id + ' e todas as suas equações?')) return;
  if (btn) btn.disabled = true;
  try {
    const r = await fetch(BASE + '/admin/users/' + encodeURIComponent(id), {
      method: 'DELETE', headers: {'Authorization': 'Bearer ' + tok()}
    });
    if (r.ok) loadStats(true);
  } finally { if (btn) btn.disabled = false; }
}

async function runOcrTest() {
  const fileEl = document.getElementById('ocrTestFile');
  const outEl = document.getElementById('ocrTestOut');
  const btn = document.getElementById('ocrTestBtn');
  if (!fileEl.files || !fileEl.files[0]) { outEl.textContent = 'Selecione uma imagem primeiro.'; return; }
  const mode = document.getElementById('ocrTestMode').value;
  const fd = new FormData();
  fd.append('file', fileEl.files[0]);
  btn.disabled = true;
  outEl.textContent = 'A processar OCR...';
  try {
    const r = await fetch(BASE + '/admin/ocr/test?mode=' + encodeURIComponent(mode), {
      method: 'POST', headers: {'Authorization': 'Bearer ' + tok()}, body: fd
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) { outEl.innerHTML = `<span style="color:var(--err);">${esc(formatError(d.detail, 'Erro no OCR'))}</span>`; return; }
    const confStr = d.confidence !== null && d.confidence !== undefined ? `${(d.confidence*100).toFixed(1)}%` + (d.min_token_prob !== null && d.min_token_prob !== undefined ? ` (mín ${(d.min_token_prob*100).toFixed(1)}%)` : '') : '—';
    outEl.innerHTML = `<div class="math-preview">${renderMath(d.latex, true)}</div><div class="mono" style="font-size:.8rem;">${esc(d.latex)}</div><div class="muted" style="margin-top:6px;">Motor: <b>${esc(d.backend)}</b> · Alternância: ${d.fallback_used ? esc(d.fallback_reason || 'sim') : 'não'} · Confiança: ${confStr} · Latência: ${d.latency_ms ?? '—'} ms</div>`;
    loadStats(true);
  } finally { btn.disabled = false; }
}

function resetDefaults() {
  document.getElementById('cfgMode').value = 'auto';
  document.getElementById('cfgMean').value = '0.82';
  document.getElementById('cfgMin').value = '0.30';
  document.getElementById('cfgHw').value = '0.0';
  document.getElementById('cfgRate').value = '15';
  document.getElementById('cfgKerasBeam').value = '6';
  document.getElementById('cfgKerasTta').value = 'true';
  document.getElementById('cfgKerasClean').value = 'true';
  document.getElementById('cfgKerasMinW').value = '1';
  document.getElementById('cfgKerasMaxW').value = '4';
  document.getElementById('cfgKerasIdleS').value = '120';
  document.getElementById('cfgQwenBeams').value = '1';
  document.getElementById('cfgQwenMaxTok').value = '128';
  document.getElementById('cfgQwenRepPen').value = '1.05';
  document.getElementById('cfgQwenClean').value = 'false';
  updateConfigVisibility();
  cfgDirty = true;
  document.getElementById('cfgMsg').textContent = 'Valores padrão preenchidos. Clique em Guardar Configuração para aplicar.';
}

async function saveConfig() {
  const mean = parseFloat(document.getElementById('cfgMean').value);
  const minP = parseFloat(document.getElementById('cfgMin').value);
  const hw = parseFloat(document.getElementById('cfgHw').value);
  const rate = parseInt(document.getElementById('cfgRate').value, 10);
  const kBeam = parseInt(document.getElementById('cfgKerasBeam').value, 10);
  const kMinW = parseInt(document.getElementById('cfgKerasMinW').value, 10);
  const kMaxW = parseInt(document.getElementById('cfgKerasMaxW').value, 10);
  const kIdleS = parseInt(document.getElementById('cfgKerasIdleS').value, 10);
  const qBeams = parseInt(document.getElementById('cfgQwenBeams').value, 10);
  const qMaxTok = parseInt(document.getElementById('cfgQwenMaxTok').value, 10);
  const qRepPen = parseFloat(document.getElementById('cfgQwenRepPen').value);
  const msgEl = document.getElementById('cfgMsg');
  if (Number.isNaN(mean) || mean < 0 || mean > 1 || Number.isNaN(minP) || minP < 0 || minP > 1) {
    msgEl.textContent = 'As confianças devem estar entre 0 e 1.'; return;
  }
  if (Number.isNaN(hw) || hw < 0 || hw > 5 || Number.isNaN(rate) || rate < 1 || rate > 300) {
    msgEl.textContent = 'Proporção (0–5) ou limite de pedidos (1–300) inválido.'; return;
  }
  if (Number.isNaN(kBeam) || kBeam < 1 || kBeam > 16 || Number.isNaN(qBeams) || qBeams < 1 || qBeams > 8) {
    msgEl.textContent = 'Pesquisa em feixe inválida (Keras 1–16, Qwen 1–8).'; return;
  }
  if (Number.isNaN(kMinW) || kMinW < 1 || kMinW > 6 || Number.isNaN(kMaxW) || kMaxW < kMinW || kMaxW > 6 || Number.isNaN(kIdleS) || kIdleS < 15 || kIdleS > 3600) {
    msgEl.textContent = 'Instâncias Keras inválidas (1 <= Mín <= Máx <= 6, Inatividade 15–3600s).'; return;
  }
  if (Number.isNaN(qMaxTok) || qMaxTok < 16 || qMaxTok > 512 || Number.isNaN(qRepPen) || qRepPen < 1.0 || qRepPen > 2.0) {
    msgEl.textContent = 'Máx. de tokens (16–512) ou penalização de repetição (1.0–2.0) inválida.'; return;
  }
  const btn = document.getElementById('saveCfgBtn');
  btn.disabled = true;
  try {
    const payload = {
      ocr_default_mode: document.getElementById('cfgMode').value,
      keras_fallback_mean_prob: mean,
      keras_fallback_min_prob: minP,
      keras_max_hw_ratio: hw,
      ocr_rate_limit_per_min: rate,
      keras_beam_size: kBeam,
      keras_use_tta: document.getElementById('cfgKerasTta').value === 'true',
      keras_clean_rgb: document.getElementById('cfgKerasClean').value === 'true',
      keras_min_workers: kMinW,
      keras_max_workers: kMaxW,
      keras_idle_timeout_s: kIdleS,
      qwen_num_beams: qBeams,
      qwen_max_new_tokens: qMaxTok,
      qwen_repetition_penalty: qRepPen,
      qwen_clean_rgb: document.getElementById('cfgQwenClean').value === 'true',
    };
    const r = await fetch(BASE + '/admin/config', {
      method: 'PATCH',
      headers: {'Content-Type':'application/json', 'Authorization':'Bearer ' + tok()},
      body: JSON.stringify(payload)
    });
    const d = await r.json().catch(() => ({}));
    msgEl.textContent = r.ok ? 'Configuração guardada e aplicada em tempo real.' : formatError(d.detail, 'Erro ao guardar.');
    if (r.ok) { cfgDirty = false; loadStats(true); }
  } finally { btn.disabled = false; }
}

function restartTimer() {
  if (timer) clearInterval(timer);
  timer = null;
  const ms = parseInt((document.getElementById('refreshSel') || {}).value || '3000', 10);
  const dot = document.getElementById('liveDot');
  if (dot) dot.classList.toggle('paused', ms <= 0);
  if (ms > 0) timer = setInterval(() => loadStats(false), ms);
}

function showDash() {
  document.getElementById('loginBox').classList.add('hidden');
  document.getElementById('dash').classList.remove('hidden');
  document.getElementById('hdrActions').classList.remove('hidden');
  switchTab(sessionStorage.getItem('admin_tab') || 'overview');
  loadStats(true);
  restartTimer();
}

document.addEventListener('visibilitychange', () => {
  if (!document.hidden && tok()) loadStats(true);
});

if (tok()) showDash();
</script>
</body>
</html>"""
    return HTMLResponse(content=html_content)


app.include_router(router)
app.include_router(router, prefix="/api")