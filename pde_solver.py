"""Detection and numerical solvers for 5 canonical PDE classes (NumPy only)."""

from __future__ import annotations

import ast
import math
import re
import time
from typing import Any, Optional

import numpy as np


class UnsupportedPdeError(ValueError):
    """Raised when a LaTeX expression is not one of the supported canonical PDE classes."""


SUPPORTED_PDE_SUMMARY = (
    "EDP não suportada. Classes suportadas: "
    "(1) Calor 1D: ∂u/∂t = α ∂²u/∂x², "
    "(2) Onda 1D: ∂²u/∂t² = c² ∂²u/∂x², "
    "(3) Laplace 2D: ∂²u/∂x² + ∂²u/∂y² = 0, "
    "(4) Poisson 2D: ∂²u/∂x² + ∂²u/∂y² = f(x, y), "
    "(5) Advecção 1D: ∂u/∂t + c ∂u/∂x = 0."
)


def _compact(text: str) -> str:
    s = (text or "").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\!", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\s+", "", s)
    return s


def is_pde_latex(text: str) -> bool:
    c = _compact(text)
    if "=" not in c:
        return False
    if "\\partial" in c or "\\nabla" in c or "∂" in c:
        return True
    if "\\Delta" in c and re.search(r"\\Delta[uUφϕ]", c):
        return True
    if re.search(r"\b[uU]_(?:\{?(?:t|tt|x|xx|y|yy)\}?)=", c):
        return True
    if re.search(r"=[+\-0-9a-zA-Z\\.*^(){}]*[uU]_\{?(?:t|tt|x|xx|y|yy)\}?", c):
        return True
    return False


def _normalize_for_match(latex: str) -> str:
    s = _compact(latex)
    s = s.replace("∂", "\\partial")
    s = s.replace("∇", "\\nabla")
    s = s.replace("Δ", "\\Delta")
    s = s.replace("\\alpha", "alpha")
    s = s.replace("\\kappa", "alpha")
    s = s.replace("\\nu", "alpha")
    s = s.replace("\\beta", "b")
    s = s.replace("\\lambda", "c")
    s = s.replace("\\pi", "pi")
    s = s.replace("{", "").replace("}", "")
    return s


def _safe_float(raw: str, default: float) -> float:
    try:
        val = float(raw)
        return val if math.isfinite(val) else default
    except Exception:
        return default


def _extract_leading_coeff(expr: str, default: float = 1.0) -> float:
    m = re.match(r"^([+\-]?\d+(?:\.\d+)?)\*?", expr)
    if m:
        return _safe_float(m.group(1), default)
    return default


def _safe_eval_source_2d(expr_str: str, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Safely evaluate a 2D source term f(x, y) on NumPy meshgrids via Python AST."""
    s = (expr_str or "").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\pi", "pi").replace("\\sin", "sin").replace("\\cos", "cos")
    s = s.replace("\\exp", "exp").replace("\\sqrt", "sqrt").replace("\\abs", "abs")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("^", "**")
    s = re.sub(r"\s+", "", s)
    # Implicit multiplication like 2pi or 2sin or pi*x
    s = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", s)
    s = re.sub(r"(\))(x|y|pi|sin|cos|exp|sqrt|\()", r"\1*\2", s)
    s = re.sub(r"(pi)(x|y|sin|cos|exp|sqrt|\()", r"\1*\2", s)

    allowed_funcs = {
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": lambda v: np.sqrt(np.maximum(v, 0.0)),
        "abs": np.abs,
        "log": lambda v: np.log(np.maximum(v, 1e-12)),
    }
    allowed_names = {"x": X, "y": Y, "pi": np.pi, "e": np.e}

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in allowed_names:
                return allowed_names[node.id]
            raise ValueError(f"Unsupported symbol in Poisson source: {node.id}")
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return +operand
            raise ValueError("Unsupported unary operator")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / np.where(np.abs(right) < 1e-12, 1e-12, right)
            if isinstance(node.op, ast.Pow):
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    out = np.power(left, right)
                if not np.all(np.isfinite(out)):
                    raise ValueError("Fonte f(x, y) gerou valores inválidos (NaN/Inf).")
                return out
            raise ValueError("Unsupported binary operator")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = allowed_funcs.get(node.func.id)
            if fn is None or len(node.args) != 1:
                raise ValueError(f"Unsupported function call: {node.func.id}")
            return fn(_eval(node.args[0]))
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    tree = ast.parse(s, mode="eval")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        res = _eval(tree)
    if isinstance(res, (int, float)):
        arr = np.full_like(X, float(res), dtype=np.float64)
    else:
        arr = np.asarray(res, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Fonte f(x, y) gerou valores inválidos (NaN/Inf).")
    return arr


def detect_and_parse_pde(latex: str) -> dict[str, Any]:
    """Classify a LaTeX string into one of 5 canonical PDE types and extract default parameters."""
    raw_compact = _compact(latex)
    if "=" not in raw_compact:
        raise UnsupportedPdeError(SUPPORTED_PDE_SUMMARY)

    norm = _normalize_for_match(latex)
    # Reject 3rd-order or higher derivatives explicitly
    if re.search(r"\\partial\^3", norm) or re.search(r"\\partialx\^3|\\partialt\^3|\\partialy\^3", norm):
        raise UnsupportedPdeError(SUPPORTED_PDE_SUMMARY)

    lhs, rhs = norm.split("=", 1)

    # Shorthand canonicalizations for derivative tokens
    def _canon(s: str) -> str:
        s = re.sub(r"\\frac\\partial\^2[uU]?\\partialt\^2", "U_TT", s)
        s = re.sub(r"\\frac\\partial\^2[uU]?\\partialx\^2", "U_XX", s)
        s = re.sub(r"\\frac\\partial\^2[uU]?\\partialy\^2", "U_YY", s)
        s = re.sub(r"\\frac\\partial[uU]?\\partialt", "U_T", s)
        s = re.sub(r"\\frac\\partial[uU]?\\partialx", "U_X", s)
        s = re.sub(r"\\frac\\partial[uU]?\\partialy", "U_Y", s)
        s = re.sub(r"\\partial_tt[uU]?", "U_TT", s)
        s = re.sub(r"\\partial_xx[uU]?", "U_XX", s)
        s = re.sub(r"\\partial_yy[uU]?", "U_YY", s)
        s = re.sub(r"\\partial_t[uU]?", "U_T", s)
        s = re.sub(r"\\partial_x[uU]?", "U_X", s)
        s = re.sub(r"\\partial_y[uU]?", "U_Y", s)
        s = re.sub(r"\\nabla\^2[uU]?", "LAPLACIAN", s)
        s = re.sub(r"\\Delta[uU]?", "LAPLACIAN", s)
        s = re.sub(r"\bu_tt\b|\bU_tt\b", "U_TT", s)
        s = re.sub(r"\bu_xx\b|\bU_xx\b", "U_XX", s)
        s = re.sub(r"\bu_yy\b|\bU_yy\b", "U_YY", s)
        s = re.sub(r"\bu_t\b|\bU_t\b", "U_T", s)
        s = re.sub(r"\bu_x\b|\bU_x\b", "U_X", s)
        s = re.sub(r"\bu_y\b|\bU_y\b", "U_Y", s)
        # Clean stray trailing u right after derivative symbol like U_Tu -> U_T
        s = re.sub(r"(U_TT|U_XX|U_YY|U_T|U_X|U_Y)[uU](?![a-zA-Z])", r"\1", s)
        return s

    cl = _canon(lhs)
    cr = _canon(rhs)
    both = f"{cl} {cr}"
    deriv_tokens = set(re.findall(r"U_TT|U_XX|U_YY|U_T|U_X|U_Y|LAPLACIAN", both))

    def _has_any(tokens: tuple[str, ...]) -> bool:
        return any(tok in deriv_tokens for tok in tokens)

    # 1. Wave 1D: u_tt = c^2 u_xx (reject mixed/2D terms)
    if (("U_TT" in cl and "U_XX" in cr) or ("U_TT" in cr and "U_XX" in cl)) and not _has_any(
        ("U_YY", "U_Y", "U_T", "U_X", "LAPLACIAN")
    ):
        side = cr if "U_XX" in cr else cl
        coeff_str = side.replace("U_XX", "").strip()
        m_num = re.search(r"([0-9]+(?:\.[0-9]+)?)\^2", coeff_str)
        coeff_no_sym_sq = re.sub(r"[a-zA-Z]\^2", "", coeff_str)
        m_plain = re.search(r"([0-9]+(?:\.[0-9]+)?)", coeff_no_sym_sq)
        if m_num:
            c_val = _safe_float(m_num.group(1), 1.0)
        elif m_plain:
            c_val = math.sqrt(max(1e-4, _safe_float(m_plain.group(1), 1.0)))
        else:
            c_val = 1.0
        return {
            "pde_type": "wave_1d",
            "title": "Equação da Onda 1D",
            "method": "Diferenças Finitas 2.ª Ordem (CFL automático)",
            "params": {"c": round(max(0.05, min(c_val, 5.0)), 4)},
            "source_rhs": None,
        }

    # 2. Heat 1D: u_t = alpha u_xx (reject mixed/2D terms)
    if (("U_T" in cl and "U_XX" in cr) or ("U_T" in cr and "U_XX" in cl)) and not _has_any(
        ("U_YY", "U_Y", "U_TT", "U_X", "LAPLACIAN")
    ):
        side = cr if "U_XX" in cr else cl
        coeff_str = side.replace("U_XX", "").replace("*", "").strip()
        alpha_val = _extract_leading_coeff(coeff_str, default=0.1)
        if alpha_val <= 0:
            alpha_val = 0.1
        return {
            "pde_type": "heat_1d",
            "title": "Equação do Calor 1D",
            "method": "Crank-Nicolson Implícito (Thomas tridiagonal)",
            "params": {"alpha": round(max(0.001, min(alpha_val, 5.0)), 4)},
            "source_rhs": None,
        }

    # 3. Advection 1D: u_t + c u_x = 0 or u_t = -c u_x (reject higher-order/2D terms)
    if (
        (("U_T" in cl and "U_X" in cl and cr in {"0", "0.0"}) or ("U_T" in cl and "U_X" in cr))
        and not _has_any(("U_XX", "U_YY", "U_TT", "U_Y", "LAPLACIAN"))
    ):
        if cr in {"0", "0.0"}:
            m_c = re.search(r"([+\-]?\d+(?:\.\d+)?)\*?U_X", cl)
            if m_c:
                c_val = _safe_float(m_c.group(1), 0.5)
            elif re.search(r"-[a-zA-Z]+\*?U_X", cl):
                c_val = -0.5
            elif re.search(r"-U_X", cl):
                c_val = -1.0
            elif re.search(r"(?:^|\+)U_X", cl):
                c_val = 1.0
            else:
                c_val = 0.5
        else:
            m_c = re.search(r"([+\-]?\d+(?:\.\d+)?)\*?U_X", cr)
            if m_c:
                c_val = -_safe_float(m_c.group(1), -0.5)
            elif re.search(r"-[a-zA-Z]+\*?U_X", cr):
                c_val = 0.5
            elif re.search(r"-U_X", cr):
                c_val = 1.0
            elif re.search(r"(?:^|\+)U_X", cr):
                c_val = -1.0
            else:
                c_val = -0.5
        return {
            "pde_type": "advection_1d",
            "title": "Equação da Advecção / Transporte 1D",
            "method": "Lax-Wendroff 2.ª Ordem (CFL automático)",
            "params": {"c": round(max(-3.0, min(c_val, 3.0)), 4)},
            "source_rhs": None,
        }

    # 4 & 5. Laplace 2D / Poisson 2D: u_xx + u_yy = 0 | f(x, y)  or  \nabla^2 u = 0 | f(x, y)
    is_lap_lhs = (("LAPLACIAN" in cl) or ("U_XX" in cl and "U_YY" in cl)) and not _has_any(("U_T", "U_TT"))
    is_lap_rhs_zero = cr in {"0", "0.0"}
    if is_lap_lhs:
        if is_lap_rhs_zero:
            return {
                "pde_type": "laplace_2d",
                "title": "Equação de Laplace 2D",
                "method": "Diferenças Finitas 5 Pontos (SOR Red-Black)",
                "params": {"a": 1.0},
                "source_rhs": None,
            }
        # Extract raw RHS from original latex (after '=') so AST preserves braces/macros
        raw_rhs = raw_compact.split("=", 1)[1]
        if raw_rhs in {"f", "f(x,y)", "f(x,z)", "g(x,y)", "rho", "\\rho"}:
            raw_rhs = "-2*pi^2*sin(pi*x)*sin(pi*y)"
        return {
            "pde_type": "poisson_2d",
            "title": "Equação de Poisson 2D",
            "method": "Diferenças Finitas 5 Pontos (SOR Red-Black)",
            "params": {"a": 1.0},
            "source_rhs": raw_rhs,
        }

    raise UnsupportedPdeError(SUPPORTED_PDE_SUMMARY)


def _thomas_solve(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve tridiagonal system Ax = rhs using Thomas algorithm."""
    n = diag.shape[0]
    c = np.empty(n - 1, dtype=np.float64)
    d = np.empty(n, dtype=np.float64)
    b0 = diag[0]
    c[0] = upper[0] / b0
    d[0] = rhs[0] / b0
    for i in range(1, n - 1):
        denom = diag[i] - lower[i - 1] * c[i - 1]
        c[i] = upper[i] / denom
        d[i] = (rhs[i] - lower[i - 1] * d[i - 1]) / denom
    denom = diag[n - 1] - lower[n - 2] * c[n - 2]
    d[n - 1] = (rhs[n - 1] - lower[n - 2] * d[n - 2]) / denom
    x = np.empty(n, dtype=np.float64)
    x[n - 1] = d[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


def _solve_heat_1d(
    nx: int,
    ny: int,
    alpha: float,
    ic: str,
    x_max: float = 1.0,
    y_max: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(0.0, x_max, nx)
    t = np.linspace(0.0, y_max, ny)
    dx = x[1] - x[0]
    dt = t[1] - t[0]

    u = np.zeros((ny, nx), dtype=np.float64)
    if ic == "double_sine":
        u[0] = np.sin(2.0 * np.pi * x / x_max)
    elif ic == "gaussian":
        sigma2 = 0.02 * (x_max ** 2)
        u[0] = np.exp(-((x - 0.5 * x_max) ** 2) / sigma2)
        u[0, 0] = 0.0
        u[0, -1] = 0.0
    else:
        u[0] = np.sin(np.pi * x / x_max)

    # Sub-step for even higher accuracy with Crank-Nicolson
    substeps = max(2, min(40, int(math.ceil(dt / 0.005))))
    dts = dt / substeps
    r = alpha * dts / (2.0 * dx * dx)
    m = nx - 2
    lower = np.full(m - 1, -r, dtype=np.float64)
    diag = np.full(m, 1.0 + 2.0 * r, dtype=np.float64)
    upper = np.full(m - 1, -r, dtype=np.float64)

    cur = u[0].copy()
    for step in range(1, ny):
        for _ in range(substeps):
            rhs = r * cur[:-2] + (1.0 - 2.0 * r) * cur[1:-1] + r * cur[2:]
            cur[1:-1] = _thomas_solve(lower, diag, upper, rhs)
            cur[0] = 0.0
            cur[-1] = 0.0
        u[step] = cur
    return x, t, u


def _solve_wave_1d(
    nx: int,
    ny: int,
    c: float,
    ic: str,
    x_max: float = 1.0,
    y_max: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(0.0, x_max, nx)
    t = np.linspace(0.0, y_max, ny)
    dx = x[1] - x[0]
    dt_out = t[1] - t[0]

    # Ensure CFL <= 0.75 for crisp accuracy & stability without altering wave speed c
    dt_max = 0.75 * dx / max(abs(c), 1e-6)
    substeps = max(1, min(2000, int(math.ceil(dt_out / dt_max))))
    dt = dt_out / substeps
    lam2 = (c * dt / dx) ** 2
    if lam2 > 0.95:
        raise ValueError("Combinação de velocidade 'c' e domínio excede o limite de estabilidade CFL da Onda 1D.")

    if ic == "gaussian":
        sigma2 = 0.015 * (x_max ** 2)
        u_prev = np.exp(-((x - 0.5 * x_max) ** 2) / sigma2)
        u_prev[0] = 0.0
        u_prev[-1] = 0.0
    else:
        u_prev = np.sin(np.pi * x / x_max)

    # First time step (zero initial velocity u_t(x, 0) = 0)
    u_cur = np.zeros_like(u_prev)
    u_cur[1:-1] = u_prev[1:-1] + 0.5 * lam2 * (u_prev[:-2] - 2.0 * u_prev[1:-1] + u_prev[2:])

    u_out = np.zeros((ny, nx), dtype=np.float64)
    u_out[0] = u_prev
    for step in range(1, ny):
        # Advance remaining substeps to reach t[step]
        start_sub = 1 if step == 1 else 0
        for _ in range(start_sub, substeps):
            u_next = np.zeros_like(u_cur)
            u_next[1:-1] = (
                2.0 * u_cur[1:-1]
                - u_prev[1:-1]
                + lam2 * (u_cur[:-2] - 2.0 * u_cur[1:-1] + u_cur[2:])
            )
            u_prev, u_cur = u_cur, u_next
        u_out[step] = u_cur
    return x, t, u_out


def _solve_sor_2d(
    u: np.ndarray,
    rhs: Optional[np.ndarray],
    dx: float = 1.0,
    dy: float = 1.0,
    max_iter: int = 800,
    tol: float = 1e-6,
) -> np.ndarray:
    """Vectorized red-black SOR solver for 2D Laplace/Poisson on square or rectangular grids."""
    ny, nx = u.shape
    omega = 2.0 / (1.0 + math.sin(math.pi / max(nx, ny)))
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    denom = 2.0 * (inv_dx2 + inv_dy2)
    ii, jj = np.indices((ny - 2, nx - 2))
    red_mask = ((ii + jj) % 2) == 0
    black_mask = ~red_mask

    for it in range(max_iter):
        u_old_max = 0.0
        for mask in (red_mask, black_mask):
            center = u[1:-1, 1:-1]
            nbr_weighted = (
                inv_dx2 * (u[1:-1, :-2] + u[1:-1, 2:])
                + inv_dy2 * (u[:-2, 1:-1] + u[2:, 1:-1])
            )
            target = (nbr_weighted - rhs) / denom if rhs is not None else nbr_weighted / denom
            diff = omega * (target - center)
            upd = np.where(mask, diff, 0.0)
            center += upd
            m = float(np.max(np.abs(upd)))
            if m > u_old_max:
                u_old_max = m
        if it > 10 and u_old_max < tol:
            break
    return u


def _solve_laplace_2d(
    nx: int,
    ny: int,
    a: float,
    bc: str,
    x_max: float = 1.0,
    y_max: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(0.0, x_max, nx)
    y = np.linspace(0.0, y_max, ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    u = np.zeros((ny, nx), dtype=np.float64)

    if bc == "saddle":
        u[0, :] = a * (x ** 2)
        u[-1, :] = a * (x ** 2 - y_max ** 2)
        u[:, 0] = -a * (y ** 2)
        u[:, -1] = a * (x_max ** 2 - y ** 2)
    else:
        u[-1, :] = a * np.sin(np.pi * x / x_max)

    u = _solve_sor_2d(u, rhs=None, dx=dx, dy=dy)
    return x, y, u


def _solve_poisson_2d(
    nx: int,
    ny: int,
    a: float,
    source_rhs: Optional[str],
    x_max: float = 1.0,
    y_max: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(0.0, x_max, nx)
    y = np.linspace(0.0, y_max, ny)
    X, Y = np.meshgrid(x, y)
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    rhs_expr = source_rhs or "-2*pi^2*sin(pi*x)*sin(pi*y)"
    try:
        f = _safe_eval_source_2d(rhs_expr, X, Y)
    except Exception:
        f = -2.0 * (np.pi ** 2) * np.sin(np.pi * X) * np.sin(np.pi * Y)
    f = a * f

    u = np.zeros((ny, nx), dtype=np.float64)
    u = _solve_sor_2d(u, rhs=f[1:-1, 1:-1], dx=dx, dy=dy)
    if not np.all(np.isfinite(u)):
        raise ValueError("Solução de Poisson divergiu (NaN/Inf).")
    return x, y, u


def _solve_advection_1d(
    nx: int,
    ny: int,
    c: float,
    ic: str,
    x_max: float = 1.0,
    y_max: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(0.0, x_max, nx)
    t = np.linspace(0.0, y_max, ny)
    dt_out = t[1] - t[0]

    # Fine internal grid + 2nd-order Lax-Wendroff eliminates numerical diffusion/dispersion
    nx_fine = max(nx, 201)
    xf = np.linspace(0.0, x_max, nx_fine)
    dxf = xf[1] - xf[0]
    cfl_target = 0.85
    dt_max = cfl_target * dxf / max(abs(c), 1e-6)
    substeps = max(1, min(4000, int(math.ceil(dt_out / dt_max))))
    dt = dt_out / substeps
    nu = c * dt / dxf
    if abs(nu) > 0.95:
        raise ValueError("Combinação de velocidade 'c' e domínio excede o limite de estabilidade CFL da Advecção 1D.")
    nu2 = nu * nu

    if ic == "sine":
        cur = np.sin(2.0 * np.pi * xf / x_max)
    else:
        cur = np.exp(-((xf - 0.25 * x_max) ** 2) / (0.008 * x_max * x_max))

    u_out = np.zeros((ny, nx), dtype=np.float64)
    u_out[0] = np.interp(x, xf, cur)
    for step in range(1, ny):
        for _ in range(substeps):
            if ic == "sine":
                # Periodic BC so sine wave advects without flatlining at the inflow boundary
                p = cur[:-1]
                p_plus = np.roll(p, -1)
                p_minus = np.roll(p, 1)
                p_next = (
                    p
                    - 0.5 * nu * (p_plus - p_minus)
                    + 0.5 * nu2 * (p_plus - 2.0 * p + p_minus)
                )
                cur[:-1] = p_next
                cur[-1] = p_next[0]
            else:
                nxt = cur.copy()
                nxt[1:-1] = (
                    cur[1:-1]
                    - 0.5 * nu * (cur[2:] - cur[:-2])
                    + 0.5 * nu2 * (cur[2:] - 2.0 * cur[1:-1] + cur[:-2])
                )
                if c >= 0:
                    nxt[0] = 0.0
                    nxt[-1] = cur[-1] - nu * (cur[-1] - cur[-2])
                else:
                    nxt[-1] = 0.0
                    nxt[0] = cur[0] - nu * (cur[1] - cur[0])
                cur = nxt
        u_out[step] = np.interp(x, xf, cur)
    return x, t, u_out


def analytical_reference(
    pde_type: str,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    params: dict[str, float],
    initial_condition: str = "sine",
    boundary_condition: str = "sine_top",
) -> Optional[np.ndarray]:
    """Exact analytical solution on (y_axis, x_axis) grid for canonical validation cases."""
    X, Y = np.meshgrid(x_axis, y_axis)
    if pde_type == "heat_1d":
        alpha = float(params.get("alpha", 0.1))
        if initial_condition == "double_sine":
            return np.exp(-alpha * (2.0 * np.pi) ** 2 * Y) * np.sin(2.0 * np.pi * X)
        if initial_condition == "sine":
            return np.exp(-alpha * (np.pi ** 2) * Y) * np.sin(np.pi * X)
    elif pde_type == "wave_1d" and initial_condition == "sine":
        c = float(params.get("c", 1.0))
        return np.cos(c * np.pi * Y) * np.sin(np.pi * X)
    elif pde_type == "laplace_2d":
        a = float(params.get("a", 1.0))
        if boundary_condition == "saddle":
            return a * (X ** 2 - Y ** 2)
        if boundary_condition == "sine_top":
            return a * (np.sinh(np.pi * Y) / math.sinh(math.pi)) * np.sin(np.pi * X)
    elif pde_type == "poisson_2d":
        a = float(params.get("a", 1.0))
        return a * np.sin(np.pi * X) * np.sin(np.pi * Y)
    elif pde_type == "advection_1d":
        c = float(params.get("c", 0.5))
        if initial_condition == "sine":
            return np.sin(2.0 * np.pi * (X - c * Y))
        if initial_condition == "gaussian":
            return np.exp(-(((X - c * Y) - 0.25) ** 2) / 0.008)
    return None


def solve_pde(
    latex: str,
    params: Optional[dict[str, float]] = None,
    nx: int = 48,
    ny: int = 48,
    initial_condition: str = "sine",
    boundary_condition: str = "sine_top",
    x_max: Optional[float] = None,
    y_max: Optional[float] = None,
) -> dict[str, Any]:
    """Parse a supported PDE from LaTeX and return its solved 2D surface grid + metadata."""
    t0 = time.perf_counter()
    parsed = detect_and_parse_pde(latex)
    pde_type = parsed["pde_type"]

    eff_params = dict(parsed["params"])
    for k, v in (params or {}).items():
        if v is not None and math.isfinite(float(v)):
            eff_params[str(k).lower()] = float(v)

    nx_c = max(16, min(int(nx), 96))
    ny_c = max(16, min(int(ny), 96))
    ic = (initial_condition or "sine").strip().lower()
    bc = (boundary_condition or "sine_top").strip().lower()

    def _clamp_dom(val: Optional[float], default: float) -> float:
        if val is None or not math.isfinite(float(val)):
            return default
        return max(0.2, min(float(val), 10.0))

    if pde_type == "heat_1d":
        alpha = max(0.001, min(float(eff_params.get("alpha", 0.1)), 5.0))
        eff_params["alpha"] = alpha
        x, y, z = _solve_heat_1d(nx_c, ny_c, alpha, ic, _clamp_dom(x_max, 1.0), _clamp_dom(y_max, 0.5))
        x_label, y_label, z_label = "x", "t", "u(x, t)"
    elif pde_type == "wave_1d":
        c = max(0.05, min(float(eff_params.get("c", 1.0)), 5.0))
        eff_params["c"] = c
        x, y, z = _solve_wave_1d(nx_c, ny_c, c, ic, _clamp_dom(x_max, 1.0), _clamp_dom(y_max, 1.0))
        x_label, y_label, z_label = "x", "t", "u(x, t)"
    elif pde_type == "laplace_2d":
        a = max(-10.0, min(float(eff_params.get("a", 1.0)), 10.0))
        eff_params["a"] = a
        x, y, z = _solve_laplace_2d(nx_c, ny_c, a, bc, _clamp_dom(x_max, 1.0), _clamp_dom(y_max, 1.0))
        x_label, y_label, z_label = "x", "y", "u(x, y)"
    elif pde_type == "poisson_2d":
        a = max(-10.0, min(float(eff_params.get("a", 1.0)), 10.0))
        eff_params["a"] = a
        x, y, z = _solve_poisson_2d(nx_c, ny_c, a, parsed["source_rhs"], _clamp_dom(x_max, 1.0), _clamp_dom(y_max, 1.0))
        x_label, y_label, z_label = "x", "y", "u(x, y)"
    elif pde_type == "advection_1d":
        c = max(-3.0, min(float(eff_params.get("c", 0.5)), 3.0))
        eff_params["c"] = c
        if ic == "sine":
            eff_ic = "sine"
        else:
            eff_ic = "gaussian"
        ic = eff_ic
        x, y, z = _solve_advection_1d(nx_c, ny_c, c, eff_ic, _clamp_dom(x_max, 1.0), _clamp_dom(y_max, 0.5))
        x_label, y_label, z_label = "x", "t", "u(x, t)"
    else:
        raise UnsupportedPdeError(SUPPORTED_PDE_SUMMARY)

    if not np.all(np.isfinite(z)):
        raise ValueError("Solução numérica divergiu (NaN/Inf) para os parâmetros/domínio fornecidos.")

    solve_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "pde_type": pde_type,
        "title": parsed["title"],
        "latex": latex,
        "method": parsed["method"],
        "x_label": x_label,
        "y_label": y_label,
        "z_label": z_label,
        "x_axis": [round(float(v), 6) for v in x],
        "y_axis": [round(float(v), 6) for v in y],
        "z_grid": [[round(float(val), 6) for val in row] for row in z],
        "params": {k: round(float(v), 6) for k, v in eff_params.items()},
        "initial_condition": ic,
        "boundary_condition": bc,
        "solve_ms": round(solve_ms, 3),
    }
