from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import secrets
import sqlite3
from typing import Any, Optional
import uuid

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
import jwt
from pydantic import BaseModel, Field

DB_PATH = os.getenv("EQUATIONS_DB_PATH", "equations.db")
JWT_SECRET = os.getenv("JWT_SECRET", "change-this-secret-in-production-projeto-grupo")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 72

DEFAULT_EQUATION_ID = "eq_1"
DEFAULT_EXPRESSION = "a * cos(b * sqrt(x^2 + y^2)) * exp(-0.35 * (x^2 + y^2)) + c"

app = FastAPI(
    title="Projeto Grupo — 3D AR Equations API",
    version="1.0.0",
    description="REST API for user authentication and 3D mathematical equation CRUD."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Database Setup & Helpers
# ---------------------------------------------------------------------------

def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    with closing(get_connection()) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS equations (
                id TEXT PRIMARY KEY,
                user_id TEXT NULL,
                title TEXT NOT NULL,
                expression TEXT NOT NULL,
                a REAL NOT NULL DEFAULT 1.0,
                b REAL NOT NULL DEFAULT 1.0,
                c REAL NOT NULL DEFAULT 0.0,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )

        # Seed default equation 'eq_1' so EquationApiService.getEquation("eq_1") works immediately
        existing = conn.execute(
            "SELECT id FROM equations WHERE id = ?",
            (DEFAULT_EQUATION_ID,)
        ).fetchone()

        if existing is None:
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO equations (id, user_id, title, expression, a, b, c, updated_at)
                VALUES (?, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    DEFAULT_EQUATION_ID,
                    f"z = f(x, y) = {DEFAULT_EXPRESSION}",
                    DEFAULT_EXPRESSION,
                    1.2,
                    3.0,
                    0.0,
                    now,
                ),
            )
        conn.commit()


@app.on_event("startup")
def on_startup() -> None:
    init_db()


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
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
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


class CreateEquationRequest(BaseModel):
    title: Optional[str] = None
    expression: str = Field(..., min_length=1)
    a: float = 1.0
    b: float = 1.0
    c: float = 0.0


class UpdateEquationRequest(BaseModel):
    title: Optional[str] = None
    expression: str = Field(..., min_length=1)
    a: float = 1.0
    b: float = 1.0
    c: float = 0.0


class EquationResponse(BaseModel):
    id: str
    title: str
    expression: str
    a: float
    b: float
    c: float
    pointsOfInterest: list[dict[str, Any]] = []
    ownerId: Optional[str] = None
    updatedAt: str


def row_to_equation(row: sqlite3.Row) -> EquationResponse:
    return EquationResponse(
        id=row["id"],
        title=row["title"],
        expression=row["expression"],
        a=float(row["a"]),
        b=float(row["b"]),
        c=float(row["c"]),
        pointsOfInterest=[],
        ownerId=row["user_id"],
        updatedAt=row["updated_at"],
    )


# ---------------------------------------------------------------------------
# Routes (Mounted at both "/" and "/api")
# ---------------------------------------------------------------------------

router = APIRouter()


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


# --- Auth Endpoints ---

@router.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest) -> AuthResponse:
    username = body.username.strip()
    email = body.email.strip().lower()
    if "@" not in email:
        raise HTTPException(status_code=400, detail="Email inválido.")

    pwd_hash, salt = hash_password(body.password)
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
            INSERT INTO users (id, username, email, password_hash, salt, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, username, email, pwd_hash, salt, now),
        )
        conn.commit()

    token = create_access_token(user_id=user_id, username=username)
    return AuthResponse(
        access_token=token,
        user=UserResponse(id=user_id, username=username, email=email, createdAt=now),
    )


@router.post("/auth/login", response_model=AuthResponse)
def login(body: LoginRequest) -> AuthResponse:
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


@router.get("/equations/{equation_id}", response_model=EquationResponse)
def get_equation(
    equation_id: str,
    current_user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> EquationResponse:
    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT * FROM equations WHERE id = ?",
            (equation_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Equação não encontrada.")

    if row["user_id"] is not None:
        if current_user is None or row["user_id"] != current_user["id"]:
            raise HTTPException(status_code=403, detail="Sem permissão para aceder a esta equação.")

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

    with closing(get_connection()) as conn:
        conn.execute(
            """
            INSERT INTO equations (id, user_id, title, expression, a, b, c, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (eq_id, current_user["id"], title, expr, body.a, body.b, body.c, now),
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

    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT * FROM equations WHERE id = ?",
            (equation_id,),
        ).fetchone()

        if row is None:
            # Auto-create if updating a known slot like 'eq_1'
            owner_id = current_user["id"] if (current_user and equation_id != DEFAULT_EQUATION_ID) else None
            title = (body.title or f"z = f(x, y) = {expr}").strip()
            conn.execute(
                """
                INSERT INTO equations (id, user_id, title, expression, a, b, c, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (equation_id, owner_id, title, expr, body.a, body.b, body.c, now),
            )
            conn.commit()
            created = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()
            return row_to_equation(created)

        if row["user_id"] is not None:
            if current_user is None or row["user_id"] != current_user["id"]:
                raise HTTPException(status_code=403, detail="Sem permissão para editar esta equação.")

        title = (body.title or f"z = f(x, y) = {expr}").strip()
        conn.execute(
            """
            UPDATE equations
            SET title = ?, expression = ?, a = ?, b = ?, c = ?, updated_at = ?
            WHERE id = ?
            """,
            (title, expr, body.a, body.b, body.c, now, equation_id),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM equations WHERE id = ?", (equation_id,)).fetchone()

    return row_to_equation(updated)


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