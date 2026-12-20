"""1,000-run PDE numerical validation and pipeline latency benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from pde_solver import analytical_reference


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    token: str | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"detail": raw[:300]}
        return exc.code, body


def build_cases(runs_per_class: int) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    alphas = np.linspace(0.02, 0.40, runs_per_class)
    wave_cs = np.linspace(0.30, 2.00, runs_per_class)
    amps = np.linspace(0.50, 2.50, runs_per_class)
    adv_cs = np.linspace(0.20, 1.40, runs_per_class)

    for i in range(runs_per_class):
        cases.append({
            "pde_type": "heat_1d",
            "latex": r"\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}",
            "params": {"alpha": round(float(alphas[i]), 5)},
            "initial_condition": "sine",
            "boundary_condition": "sine_top",
        })
        cases.append({
            "pde_type": "wave_1d",
            "latex": r"\frac{\partial^2 u}{\partial t^2} = c^2 \frac{\partial^2 u}{\partial x^2}",
            "params": {"c": round(float(wave_cs[i]), 5)},
            "initial_condition": "sine",
            "boundary_condition": "sine_top",
        })
        cases.append({
            "pde_type": "laplace_2d",
            "latex": r"\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} = 0",
            "params": {"a": round(float(amps[i]), 5)},
            "initial_condition": "sine",
            "boundary_condition": "sine_top",
        })
        cases.append({
            "pde_type": "poisson_2d",
            "latex": r"\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} = -2\pi^2 \sin(\pi x)\sin(\pi y)",
            "params": {"a": round(float(amps[i]), 5)},
            "initial_condition": "sine",
            "boundary_condition": "sine_top",
        })
        cases.append({
            "pde_type": "advection_1d",
            "latex": r"\frac{\partial u}{\partial t} + c \frac{\partial u}{\partial x} = 0",
            "params": {"c": round(float(adv_cs[i]), 5)},
            "initial_condition": "gaussian",
            "boundary_condition": "sine_top",
        })
    return cases


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Classe de EDP",
        "OK/Total",
        "MAE Médio",
        "RMSE Médio",
        "L∞ Máx.",
        "Solve Médio (ms)",
        "Solve P95 (ms)",
        "E2E Médio (ms)",
        "E2E P95 (ms)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join([
                str(r["pde_type"]),
                f"{r['ok']}/{r['total']}",
                f"{r['mae_mean']:.2e}",
                f"{r['rmse_mean']:.2e}",
                f"{r['linf_max']:.2e}",
                f"{r['solve_mean_ms']:.2f}",
                f"{r['solve_p95_ms']:.2f}",
                f"{r['e2e_mean_ms']:.2f}",
                f"{r['e2e_p95_ms']:.2f}",
            ])
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    default_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Validate 5 PDE classes across 1,000 runs and log telemetry.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--env-file", type=Path, default=default_dir / ".env")
    parser.add_argument("--runs-per-class", type=int, default=200)
    parser.add_argument("--nx", type=int, default=48)
    parser.add_argument("--ny", type=int, default=48)
    parser.add_argument("--no-telemetry", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=default_dir / "benchmark_outputs")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    cases = build_cases(args.runs_per_class)
    total_cases = len(cases)
    print(f"Running {total_cases} PDE solves ({args.runs_per_class}/class, grid={args.nx}x{args.ny}) against {base_url}...")

    # Test unsupported PDE rejection (HTTP 422)
    bad_status, bad_body = http_json(
        "POST",
        f"{base_url}/pde/solve",
        payload={"latex": r"\frac{\partial^3 u}{\partial x^3} + u \frac{\partial u}{\partial x} = 0"},
    )
    assert bad_status == 422, f"Expected HTTP 422 for unsupported PDE, got {bad_status}: {bad_body}"
    print(f"Unsupported PDE rejection check: HTTP {bad_status} OK")

    by_class: dict[str, dict[str, list[float]]] = {}
    ok_counts: dict[str, int] = {}
    total_counts: dict[str, int] = {}
    errors: list[str] = []

    t_all = time.perf_counter()
    for idx, case in enumerate(cases, start=1):
        ptype = case["pde_type"]
        total_counts[ptype] = total_counts.get(ptype, 0) + 1
        bucket = by_class.setdefault(
            ptype,
            {"mae": [], "rmse": [], "linf": [], "solve_ms": [], "e2e_ms": []},
        )

        payload = {
            "latex": case["latex"],
            "params": case["params"],
            "nx": args.nx,
            "ny": args.ny,
            "initial_condition": case["initial_condition"],
            "boundary_condition": case["boundary_condition"],
        }
        t0 = time.perf_counter()
        status, resp = http_json("POST", f"{base_url}/pde/solve", payload=payload, timeout=30.0)
        e2e_ms = (time.perf_counter() - t0) * 1000.0

        if status != 200:
            errors.append(f"{ptype} #{idx}: HTTP {status} {resp}")
            continue

        z_num = np.asarray(resp["z_grid"], dtype=np.float64)
        x_ax = np.asarray(resp["x_axis"], dtype=np.float64)
        y_ax = np.asarray(resp["y_axis"], dtype=np.float64)
        z_ref = analytical_reference(
            ptype,
            x_ax,
            y_ax,
            resp["params"],
            initial_condition=case["initial_condition"],
            boundary_condition=case["boundary_condition"],
        )
        assert z_ref is not None, f"Missing analytical reference for {ptype}"
        diff = np.abs(z_num - z_ref)
        mae = float(np.mean(diff))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        linf = float(np.max(diff))
        solve_ms = float(resp["solve_ms"])

        bucket["mae"].append(mae)
        bucket["rmse"].append(rmse)
        bucket["linf"].append(linf)
        bucket["solve_ms"].append(solve_ms)
        bucket["e2e_ms"].append(e2e_ms)
        ok_counts[ptype] = ok_counts.get(ptype, 0) + 1

        if not args.no_telemetry:
            http_json(
                "POST",
                f"{base_url}/telemetry/pipeline",
                payload={
                    "source": "benchmark_1000",
                    "expression_type": "pde",
                    "pde_type": ptype,
                    "pde_solve_ms": round(solve_ms, 3),
                    "total_ms": round(e2e_ms, 3),
                    "device_model": "server_benchmark",
                },
                timeout=10.0,
            )

        if idx % 100 == 0 or idx == total_cases:
            print(f"  Progress: {idx}/{total_cases} (errors={len(errors)})")

    elapsed_s = time.perf_counter() - t_all
    summary_rows: list[dict[str, Any]] = []
    for ptype in ("heat_1d", "wave_1d", "laplace_2d", "poisson_2d", "advection_1d"):
        b = by_class.get(ptype, {"mae": [], "rmse": [], "linf": [], "solve_ms": [], "e2e_ms": []})
        summary_rows.append({
            "pde_type": ptype,
            "ok": ok_counts.get(ptype, 0),
            "total": total_counts.get(ptype, 0),
            "mae_mean": statistics.fmean(b["mae"]) if b["mae"] else 0.0,
            "rmse_mean": statistics.fmean(b["rmse"]) if b["rmse"] else 0.0,
            "linf_max": max(b["linf"]) if b["linf"] else 0.0,
            "solve_mean_ms": round(statistics.fmean(b["solve_ms"]), 3) if b["solve_ms"] else 0.0,
            "solve_p50_ms": round(percentile(b["solve_ms"], 50.0), 3) if b["solve_ms"] else 0.0,
            "solve_p95_ms": round(percentile(b["solve_ms"], 95.0), 3) if b["solve_ms"] else 0.0,
            "e2e_mean_ms": round(statistics.fmean(b["e2e_ms"]), 3) if b["e2e_ms"] else 0.0,
            "e2e_p50_ms": round(percentile(b["e2e_ms"], 50.0), 3) if b["e2e_ms"] else 0.0,
            "e2e_p95_ms": round(percentile(b["e2e_ms"], 95.0), 3) if b["e2e_ms"] else 0.0,
        })

    # Optional telemetry summary check (includes any Android samples if present)
    env = load_env(args.env_file)
    android_summary: dict[str, Any] | None = None
    login_status, login_body = http_json(
        "POST",
        f"{base_url}/admin/login",
        payload={
            "username": env.get("ADMIN_USERNAME", "admin"),
            "password": env.get("ADMIN_PASSWORD", "admin"),
        },
    )
    if login_status == 200 and login_body.get("access_token"):
        tok = str(login_body["access_token"])
        tel_status, tel_body = http_json(
            "GET",
            f"{base_url}/admin/telemetry/export?format=json",
            token=tok,
        )
        if tel_status == 200:
            android_summary = tel_body.get("summary")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    md_table = format_markdown_table(summary_rows)
    md_path = args.output_dir / "pde_validation_summary.md"
    csv_path = args.output_dir / "pde_validation_summary.csv"
    json_path = args.output_dir / "pde_validation_summary.json"

    md_lines = [
        "# Validação Numérica de EDPs e Telemetria (1.000 execuções)",
        "",
        f"- **Execuções:** {total_cases} ({args.runs_per_class}/classe, grelha `{args.nx}×{args.ny}`)",
        f"- **Erros HTTP:** {len(errors)}",
        f"- **Tempo total:** {elapsed_s:.2f}s",
        f"- **Rejeição de EDP não suportada:** HTTP `{bad_status}`",
        "",
        md_table,
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    csv_fields = [
        "pde_type", "ok", "total", "mae_mean", "rmse_mean", "linf_max",
        "solve_mean_ms", "solve_p50_ms", "solve_p95_ms",
        "e2e_mean_ms", "e2e_p50_ms", "e2e_p95_ms",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path.write_text(
        json.dumps(
            {
                "meta": {
                    "total_runs": total_cases,
                    "runs_per_class": args.runs_per_class,
                    "nx": args.nx,
                    "ny": args.ny,
                    "errors": len(errors),
                    "elapsed_s": round(elapsed_s, 2),
                    "unsupported_check_status": bad_status,
                },
                "results": summary_rows,
                "telemetry_summary": android_summary,
                "sample_errors": errors[:5],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + md_table)
    print(f"\nSaved outputs:\n  - {md_path}\n  - {csv_path}\n  - {json_path}")
    if android_summary:
        print(f"Telemetry table total records: {android_summary.get('total_records')}")


if __name__ == "__main__":
    main()
