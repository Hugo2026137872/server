"""Benchmark multiple OCR configurations (speed + accuracy) against the FastAPI server using HME100K."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

def _default_model_repo_path(env_file: Path) -> Path:
    env_val = os.getenv("MODEL_REPO_PATH", "").strip()
    if env_val:
        return Path(env_val)
    env_map = load_env(env_file)
    if env_map.get("MODEL_REPO_PATH"):
        return Path(env_map["MODEL_REPO_PATH"])
    return Path.home() / "Downloads" / "model-hme100k"


TOKEN_PATTERN = re.compile(r"\\[a-zA-Z]+|\\[^\s]|[^\s]")

PRESET_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "keras_b1_notta",
        "label": "Keras (1w, beam=1, TTA=off)",
        "concurrency": 1,
        "config": {
            "ocr_default_mode": "keras",
            "keras_min_workers": 1,
            "keras_max_workers": 1,
            "keras_beam_size": 1,
            "keras_use_tta": False,
        },
    },
    {
        "name": "keras_b6_notta",
        "label": "Keras (1w, beam=6, TTA=off)",
        "concurrency": 1,
        "config": {
            "ocr_default_mode": "keras",
            "keras_min_workers": 1,
            "keras_max_workers": 1,
            "keras_beam_size": 6,
            "keras_use_tta": False,
        },
    },
    {
        "name": "keras_b6_tta",
        "label": "Keras (1w, beam=6, TTA=on)",
        "concurrency": 1,
        "config": {
            "ocr_default_mode": "keras",
            "keras_min_workers": 1,
            "keras_max_workers": 1,
            "keras_beam_size": 6,
            "keras_use_tta": True,
        },
    },
    {
        "name": "keras_b16_notta",
        "label": "Keras (1w, beam=16, TTA=off)",
        "concurrency": 1,
        "config": {
            "ocr_default_mode": "keras",
            "keras_min_workers": 1,
            "keras_max_workers": 1,
            "keras_beam_size": 16,
            "keras_use_tta": False,
        },
    },
    {
        "name": "keras_b16_tta",
        "label": "Keras (1w, beam=16, TTA=on)",
        "concurrency": 1,
        "config": {
            "ocr_default_mode": "keras",
            "keras_min_workers": 1,
            "keras_max_workers": 1,
            "keras_beam_size": 16,
            "keras_use_tta": True,
        },
    },
    {
        "name": "auto_b6_tta",
        "label": "Auto Keras+Qwen (1w, beam=6, TTA=on)",
        "concurrency": 1,
        "config": {
            "ocr_default_mode": "auto",
            "keras_min_workers": 1,
            "keras_max_workers": 1,
            "keras_beam_size": 6,
            "keras_use_tta": True,
        },
    },
]


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        env[key.strip()] = val.strip().strip('"').strip("'")
    return env


def edit_distance(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n]


def build_token_pattern(vocab_path: Path | None) -> re.Pattern[str]:
    if not vocab_path or not vocab_path.exists():
        return TOKEN_PATTERN
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    special = {"<PAD>", "<UNK>", "<BOS>", "<EOS>"}
    cmd_tokens = sorted(
        (k for k in vocab.keys() if k not in special and k.startswith("\\")),
        key=len,
        reverse=True,
    )
    if not cmd_tokens:
        return TOKEN_PATTERN
    cmd_alt = "|".join(re.escape(t) for t in cmd_tokens)
    return re.compile(rf"(?:{cmd_alt})|\\[a-zA-Z]+|\\[^\s]|[^\s]")


def tokenize_latex(text: str, pattern: re.Pattern[str] = TOKEN_PATTERN) -> list[str]:
    return pattern.findall(text or "")


def compute_sample_metrics(
    pred: str,
    gt: str,
    pattern: re.Pattern[str] = TOKEN_PATTERN,
) -> dict[str, Any]:
    exact = "".join((pred or "").split()) == "".join((gt or "").split())
    pred_toks = tokenize_latex(pred, pattern)
    gt_toks = tokenize_latex(gt, pattern)
    ed = 0 if exact else edit_distance(pred_toks, gt_toks)
    denom = max(len(pred_toks), len(gt_toks), 1)
    return {
        "edit_distance": ed,
        "exact": exact,
        "le1": ed <= 1,
        "le2": ed <= 2,
        "tok_acc": 100.0 if exact else (1.0 - ed / denom) * 100.0,
    }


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


def load_dataset(data_dir: Path, start_index: int, num_images: int) -> list[tuple[int, bytes, str]]:
    import numpy as np
    from PIL import Image

    meta_path = data_dir / "meta.json"
    labels_path = data_dir / "test_labels.jsonl"
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    shard_size = 250
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        shard_size = int(meta.get("shard_size", 250))

    labels: list[str] = []
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            labels.append(str(json.loads(line)["label"]))

    end_index = min(start_index + num_images, len(labels))
    if start_index >= end_index:
        raise ValueError(f"Invalid range: start_index={start_index}, available={len(labels)}")

    samples: list[tuple[int, bytes, str]] = []
    loaded_shards: dict[int, Any] = {}
    for global_idx in range(start_index, end_index):
        shard_idx = global_idx // shard_size
        offset = global_idx % shard_size
        if shard_idx not in loaded_shards:
            shard_path = data_dir / f"test_shard_{shard_idx:04d}.npz"
            if not shard_path.exists():
                raise FileNotFoundError(f"Shard file not found: {shard_path}")
            with np.load(shard_path) as data:
                loaded_shards[shard_idx] = data["images"]
        arr = loaded_shards[shard_idx][offset]
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        samples.append((global_idx, buf.getvalue(), labels[global_idx]))

    return samples


def http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    token: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def post_ocr_image(
    base_url: str,
    token: str,
    image_bytes: bytes,
    filename: str,
    mode: str | None,
    timeout: float,
) -> dict[str, Any]:
    boundary = f"----BenchBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8") + image_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    url = f"{base_url}/admin/ocr/test"
    if mode:
        url = f"{url}?mode={mode}"
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def admin_login(base_url: str, username: str, password: str) -> str:
    res = http_json(
        "POST",
        f"{base_url}/admin/login",
        payload={"username": username, "password": password},
        timeout=30.0,
    )
    token = res.get("access_token")
    if not token:
        raise RuntimeError(f"Admin login succeeded without access_token: {res}")
    return str(token)


def get_stats(base_url: str, token: str) -> dict[str, Any]:
    return http_json("GET", f"{base_url}/admin/stats?limit=1", token=token, timeout=30.0)


class ResourceMonitor:
    """Polls /admin/stats hardware metrics in a background thread while a config runs."""

    def __init__(self, base_url: str, token: str, interval_s: float = 0.5) -> None:
        self._base_url = base_url
        self._token = token
        self._interval_s = interval_s
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cpu_pcts: list[float] = []
        self._ram_used_gbs: list[float] = []
        self._gpu_pcts: list[float] = []
        self._vram_used_mbs: list[float] = []
        self._vram_total_mb: float | None = None
        self._temps_c: list[float] = []

    def _sample_once(self) -> None:
        try:
            stats = get_stats(self._base_url, self._token)
            hw = stats.get("hardware") or {}
            cpu = hw.get("cpu") or {}
            ram = hw.get("ram") or {}
            gpu = hw.get("gpu") or {}

            if cpu.get("percent") is not None:
                self._cpu_pcts.append(float(cpu["percent"]))
            if ram.get("used_gb") is not None:
                self._ram_used_gbs.append(float(ram["used_gb"]))
            if isinstance(gpu, dict):
                if gpu.get("utilization_pct") is not None:
                    self._gpu_pcts.append(float(gpu["utilization_pct"]))
                used_mb = (
                    gpu.get("vram_used_mb")
                    if gpu.get("vram_used_mb") is not None
                    else gpu.get("allocated_mb")
                )
                tot_mb = (
                    gpu.get("vram_total_mb")
                    if gpu.get("vram_total_mb") is not None
                    else gpu.get("total_mb")
                )
                if used_mb is not None:
                    self._vram_used_mbs.append(float(used_mb))
                if tot_mb is not None:
                    self._vram_total_mb = float(tot_mb)
                if gpu.get("temperature_c") is not None:
                    self._temps_c.append(float(gpu["temperature_c"]))
        except Exception:
            pass

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._sample_once()
            self._stop_event.wait(self._interval_s)

    def start(self) -> None:
        self._stop_event.clear()
        self._sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        hw_samples = max(
            len(self._cpu_pcts),
            len(self._ram_used_gbs),
            len(self._gpu_pcts),
            len(self._vram_used_mbs),
        )
        return {
            "hw_samples": hw_samples,
            "vram_mean_mb": round(statistics.fmean(self._vram_used_mbs), 1) if self._vram_used_mbs else None,
            "vram_peak_mb": round(max(self._vram_used_mbs), 1) if self._vram_used_mbs else None,
            "vram_total_mb": round(self._vram_total_mb, 1) if self._vram_total_mb is not None else None,
            "gpu_mean_pct": round(statistics.fmean(self._gpu_pcts), 1) if self._gpu_pcts else None,
            "gpu_peak_pct": round(max(self._gpu_pcts), 1) if self._gpu_pcts else None,
            "ram_mean_gb": round(statistics.fmean(self._ram_used_gbs), 2) if self._ram_used_gbs else None,
            "ram_peak_gb": round(max(self._ram_used_gbs), 2) if self._ram_used_gbs else None,
            "cpu_mean_pct": round(statistics.fmean(self._cpu_pcts), 1) if self._cpu_pcts else None,
            "cpu_peak_pct": round(max(self._cpu_pcts), 1) if self._cpu_pcts else None,
            "gpu_temp_peak_c": round(max(self._temps_c), 1) if self._temps_c else None,
        }


def apply_config(base_url: str, token: str, cfg: dict[str, Any]) -> dict[str, Any]:
    return http_json("PATCH", f"{base_url}/admin/config", payload=cfg, token=token, timeout=60.0)


def wait_for_backends(
    base_url: str,
    token: str,
    mode: str,
    max_wait_s: float = 240.0,
) -> None:
    want_keras = mode in {"auto", "keras"}
    want_qwen = mode in {"auto", "qwen"}
    deadline = time.monotonic() + max_wait_s
    last_status = ""

    while time.monotonic() < deadline:
        try:
            stats = get_stats(base_url, token)
            services = stats.get("services", {})
            ocr_info = services.get("ocr", {}) or {}
            fb_info = services.get("ocr_fallback", {}) or {}

            keras_ok = (
                bool(ocr_info.get("reachable")) and bool(ocr_info.get("model_loaded"))
                if want_keras
                else not bool(ocr_info.get("model_loaded"))
            )
            qwen_ok = (
                bool(fb_info.get("reachable")) and bool(fb_info.get("model_loaded"))
                if want_qwen
                else not bool(fb_info.get("model_loaded"))
            )
            last_status = (
                f"keras(reachable={ocr_info.get('reachable')}, loaded={ocr_info.get('model_loaded')}), "
                f"qwen(reachable={fb_info.get('reachable')}, loaded={fb_info.get('model_loaded')})"
            )
            if keras_ok and qwen_ok:
                time.sleep(1.0)
                return
        except Exception as exc:
            last_status = str(exc)
        time.sleep(2.0)

    raise TimeoutError(f"Timed out waiting for backends (mode={mode}). Last status: {last_status}")


def run_single_config(
    preset: dict[str, Any],
    samples: list[tuple[int, bytes, str]],
    base_url: str,
    token: str,
    warmup: int,
    timeout: float,
    token_pattern: re.Pattern[str] = TOKEN_PATTERN,
) -> dict[str, Any]:
    name = preset["name"]
    label = preset["label"]
    cfg = preset["config"]
    mode = cfg["ocr_default_mode"]
    concurrency = int(preset.get("concurrency", 1))

    print(f"\n=== [{name}] {label} ===")
    print(f"Applying config: {json.dumps(cfg)}")
    apply_config(base_url, token, cfg)
    print(f"Waiting for backends (mode={mode})...")
    wait_for_backends(base_url, token, mode, max_wait_s=240.0)
    print("Backends ready.")

    warmup_count = min(warmup, len(samples))
    if warmup_count > 0:
        print(f"Running {warmup_count} warmup image(s)...")
        for global_idx, img_bytes, _ in samples[:warmup_count]:
            try:
                post_ocr_image(base_url, token, img_bytes, f"warmup_{global_idx}.png", mode, timeout)
            except Exception as exc:
                print(f"  [warmup warning] idx={global_idx}: {exc}")

    def _run_one(item: tuple[int, bytes, str]) -> dict[str, Any]:
        global_idx, img_bytes, gt = item
        t0 = time.perf_counter()
        try:
            res = post_ocr_image(base_url, token, img_bytes, f"hme_{global_idx}.png", mode, timeout)
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            pred = str(res.get("latex") or "")
            metrics = compute_sample_metrics(pred, gt, token_pattern)
            srv_ms = res.get("latency_ms")
            return {
                "ok": True,
                "idx": global_idx,
                "e2e_ms": e2e_ms,
                "server_ms": float(srv_ms) if srv_ms is not None else e2e_ms,
                "fallback_used": bool(res.get("fallback_used", False)),
                "backend": str(res.get("backend") or ""),
                "exact": metrics["exact"],
                "le1": metrics["le1"],
                "le2": metrics["le2"],
                "tok_acc": metrics["tok_acc"],
                "edit_distance": metrics["edit_distance"],
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:200]
            return {"ok": False, "idx": global_idx, "error": f"HTTP {exc.code}: {err_body}"}
        except Exception as exc:
            return {"ok": False, "idx": global_idx, "error": str(exc)}

    total = len(samples)
    progress_step = max(1, min(50, max(1, total // 10)))
    results: list[dict[str, Any]] = []
    monitor = ResourceMonitor(base_url, token, interval_s=0.5)
    monitor.start()
    t_start = time.perf_counter()

    try:
        if concurrency <= 1:
            for i, item in enumerate(samples, start=1):
                results.append(_run_one(item))
                if i % progress_step == 0 or i == total:
                    ok_so_far = sum(1 for r in results if r["ok"])
                    err_so_far = i - ok_so_far
                    print(f"  Progress: {i}/{total} (OK={ok_so_far}, err={err_so_far})")
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = [pool.submit(_run_one, item) for item in samples]
                for i, fut in enumerate(as_completed(futs), start=1):
                    results.append(fut.result())
                    if i % progress_step == 0 or i == total:
                        ok_so_far = sum(1 for r in results if r["ok"])
                        err_so_far = i - ok_so_far
                        print(f"  Progress: {i}/{total} (OK={ok_so_far}, err={err_so_far})")
    finally:
        elapsed_s = time.perf_counter() - t_start
        hw_summary = monitor.stop()
    ok_rows = [r for r in results if r["ok"]]
    err_rows = [r for r in results if not r["ok"]]
    n_ok = len(ok_rows)

    e2e_lats = [r["e2e_ms"] for r in ok_rows]
    srv_lats = [r["server_ms"] for r in ok_rows]
    exact_rate = (sum(1 for r in ok_rows if r["exact"]) / n_ok * 100.0) if n_ok else 0.0
    le1_rate = (sum(1 for r in ok_rows if r["le1"]) / n_ok * 100.0) if n_ok else 0.0
    le2_rate = (sum(1 for r in ok_rows if r["le2"]) / n_ok * 100.0) if n_ok else 0.0
    tok_acc = statistics.fmean(r["tok_acc"] for r in ok_rows) if n_ok else 0.0
    fb_rate = (sum(1 for r in ok_rows if r["fallback_used"]) / n_ok * 100.0) if n_ok else 0.0
    throughput = (n_ok / elapsed_s) if elapsed_s > 0 else 0.0

    summary = {
        "name": name,
        "label": label,
        "mode": mode,
        "beam_size": cfg.get("keras_beam_size"),
        "use_tta": cfg.get("keras_use_tta"),
        "max_workers": cfg.get("keras_max_workers"),
        "total": total,
        "ok": n_ok,
        "errors": len(err_rows),
        "elapsed_s": round(elapsed_s, 2),
        "throughput_ps": round(throughput, 2),
        "exprate_pct": round(exact_rate, 2),
        "le1_pct": round(le1_rate, 2),
        "le2_pct": round(le2_rate, 2),
        "token_acc_pct": round(tok_acc, 2),
        "fallback_pct": round(fb_rate, 2),
        "e2e_mean_ms": round(statistics.fmean(e2e_lats), 1) if e2e_lats else 0.0,
        "e2e_p50_ms": round(percentile(e2e_lats, 50.0), 1) if e2e_lats else 0.0,
        "e2e_p95_ms": round(percentile(e2e_lats, 95.0), 1) if e2e_lats else 0.0,
        "srv_mean_ms": round(statistics.fmean(srv_lats), 1) if srv_lats else 0.0,
        "srv_p95_ms": round(percentile(srv_lats, 95.0), 1) if srv_lats else 0.0,
        **hw_summary,
        "sample_errors": [r["error"] for r in err_rows[:5]],
    }
    print(
        f"  Result: OK={n_ok}/{total} (err={len(err_rows)}), "
        f"ExpRate={summary['exprate_pct']:.2f}%, TokAcc={summary['token_acc_pct']:.2f}%, "
        f"Mean={summary['e2e_mean_ms']:.1f}ms, P95={summary['e2e_p95_ms']:.1f}ms, "
        f"Throughput={summary['throughput_ps']:.2f} p/s, Fallback={summary['fallback_pct']:.1f}%"
    )
    print(
        f"  Resources ({hw_summary['hw_samples']} samples): "
        f"VRAM peak={hw_summary['vram_peak_mb']} MB (mean={hw_summary['vram_mean_mb']} MB), "
        f"GPU mean/peak={hw_summary['gpu_mean_pct']}/{hw_summary['gpu_peak_pct']}%, "
        f"RAM peak={hw_summary['ram_peak_gb']} GB, "
        f"CPU mean/peak={hw_summary['cpu_mean_pct']}/{hw_summary['cpu_peak_pct']}%, "
        f"Temp peak={hw_summary['gpu_temp_peak_c']} °C"
    )
    return summary


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Configuração",
        "OK/Total",
        "ExpRate",
        "≤1 err",
        "≤2 err",
        "TokAcc",
        "Média (ms)",
        "P50 (ms)",
        "P95 (ms)",
        "p/s",
        "Fallback",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["label"]),
                    f"{r['ok']}/{r['total']}",
                    f"{r['exprate_pct']:.2f}%",
                    f"{r['le1_pct']:.2f}%",
                    f"{r['le2_pct']:.2f}%",
                    f"{r['token_acc_pct']:.2f}%",
                    f"{r['e2e_mean_ms']:.1f}",
                    f"{r['e2e_p50_ms']:.1f}",
                    f"{r['e2e_p95_ms']:.1f}",
                    f"{r['throughput_ps']:.2f}",
                    f"{r['fallback_pct']:.1f}%",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _fmt_opt(val: Any, fmt: str = ".1f") -> str:
    return "-" if val is None else format(val, fmt)


def format_resources_markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Configuração",
        "VRAM Média (MB)",
        "VRAM Pico (MB)",
        "GPU Média (%)",
        "GPU Pico (%)",
        "RAM Pico (GB)",
        "CPU Média (%)",
        "Temp Pico (°C)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["label"]),
                    _fmt_opt(r.get("vram_mean_mb"), ".1f"),
                    _fmt_opt(r.get("vram_peak_mb"), ".1f"),
                    _fmt_opt(r.get("gpu_mean_pct"), ".1f"),
                    _fmt_opt(r.get("gpu_peak_pct"), ".1f"),
                    _fmt_opt(r.get("ram_peak_gb"), ".2f"),
                    _fmt_opt(r.get("cpu_mean_pct"), ".1f"),
                    _fmt_opt(r.get("gpu_temp_peak_c"), ".1f"),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def save_outputs(output_dir: Path, rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "benchmark_summary.md"
    csv_path = output_dir / "benchmark_summary.csv"
    json_path = output_dir / "benchmark_summary.json"

    md_table = format_markdown_table(rows)
    res_table = format_resources_markdown_table(rows)
    md_content = (
        f"# OCR Benchmark Summary\n\n"
        f"- **Base URL:** `{meta['base_url']}`\n"
        f"- **Dataset:** `{meta['data_dir']}` (start={meta['start_index']}, n={meta['num_images']}, warmup={meta['warmup']})\n\n"
        f"{md_table}\n\n"
        f"## Recursos de Hardware\n\n"
        f"{res_table}\n"
    )
    md_path.write_text(md_content, encoding="utf-8")

    csv_fields = [
        "name",
        "label",
        "mode",
        "beam_size",
        "use_tta",
        "max_workers",
        "total",
        "ok",
        "errors",
        "elapsed_s",
        "throughput_ps",
        "exprate_pct",
        "le1_pct",
        "le2_pct",
        "token_acc_pct",
        "fallback_pct",
        "e2e_mean_ms",
        "e2e_p50_ms",
        "e2e_p95_ms",
        "srv_mean_ms",
        "srv_p95_ms",
        "hw_samples",
        "vram_mean_mb",
        "vram_peak_mb",
        "vram_total_mb",
        "gpu_mean_pct",
        "gpu_peak_pct",
        "ram_mean_gb",
        "ram_peak_gb",
        "cpu_mean_pct",
        "cpu_peak_pct",
        "gpu_temp_peak_c",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in csv_fields})

    json_path.write_text(
        json.dumps({"meta": meta, "results": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved outputs:\n  - {md_path}\n  - {csv_path}\n  - {json_path}")


def parse_args() -> argparse.Namespace:
    default_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run HME100K speed & accuracy benchmarks across multiple OCR configurations."
    )
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--env-file", type=Path, default=default_dir / ".env")
    parser.add_argument("--data-dir", type=Path, default=None, help="Defaults to $MODEL_REPO_PATH/data/hme100k")
    parser.add_argument("--vocab-path", type=Path, default=None, help="Defaults to $MODEL_REPO_PATH/checkpoints/vocabulary.json")
    parser.add_argument("--num-images", type=int, default=500)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--configs", type=str, default=None, help="Comma-separated preset names")
    parser.add_argument("--skip-auto", action="store_true", help="Skip auto/Qwen fallback presets")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output-dir", type=Path, default=default_dir / "benchmark_outputs")
    parser.add_argument("--no-restore", action="store_true", help="Do not restore initial /admin/config on exit")
    parser.add_argument("--list-configs", action="store_true", help="List available presets and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_configs:
        print("Available benchmark configurations:")
        for p in PRESET_CONFIGS:
            print(f"  - {p['name']}: {p['label']} -> {json.dumps(p['config'])}")
        return

    if args.num_images < 1 or args.num_images > 5000:
        raise ValueError("--num-images must be between 1 and 5000.")
    if args.start_index < 0 or args.start_index >= 5000:
        raise ValueError("--start-index must be between 0 and 4999.")

    preset_map = {p["name"]: p for p in PRESET_CONFIGS}
    if args.configs:
        selected_names = [s.strip() for s in args.configs.split(",") if s.strip()]
        unknown = [n for n in selected_names if n not in preset_map]
        if unknown:
            raise ValueError(f"Unknown config(s): {', '.join(unknown)}. Use --list-configs.")
        selected = [preset_map[n] for n in selected_names]
    else:
        selected = list(PRESET_CONFIGS)

    if args.skip_auto:
        selected = [p for p in selected if p["config"]["ocr_default_mode"] != "auto"]

    if not selected:
        raise ValueError("No configurations selected to benchmark.")

    base_url = args.base_url.rstrip("/")
    env = load_env(args.env_file)
    username = env.get("ADMIN_USERNAME", "admin")
    password = env.get("ADMIN_PASSWORD", "admin")

    repo_path = _default_model_repo_path(args.env_file)
    data_dir = args.data_dir if args.data_dir is not None else (repo_path / "data" / "hme100k")
    vocab_path = args.vocab_path if args.vocab_path is not None else (repo_path / "checkpoints" / "vocabulary.json")

    print(f"Loading {args.num_images} HME100K test images from {data_dir} (start={args.start_index})...")
    samples = load_dataset(data_dir, args.start_index, args.num_images)
    print(f"Loaded and PNG-encoded {len(samples)} images.")
    token_pattern = build_token_pattern(vocab_path)
    if vocab_path and vocab_path.exists():
        print(f"Using vocabulary-aware LaTeX tokenizer: {vocab_path}")
    else:
        print("Vocabulary file not found; falling back to default regex tokenizer.")

    print(f"Logging in to {base_url}/admin/login as '{username}'...")
    token = admin_login(base_url, username, password)

    initial_stats = get_stats(base_url, token)
    initial_config = initial_stats.get("config")
    restore_keys = {
        "ocr_default_mode",
        "keras_min_workers",
        "keras_max_workers",
        "keras_beam_size",
        "keras_use_tta",
    }
    restore_payload = (
        {k: initial_config[k] for k in restore_keys if k in initial_config}
        if isinstance(initial_config, dict)
        else None
    )

    meta = {
        "base_url": base_url,
        "data_dir": "HME100K (test)",
        "vocab_path": "checkpoints/vocabulary.json",
        "start_index": args.start_index,
        "num_images": len(samples),
        "warmup": args.warmup,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    results: list[dict[str, Any]] = []
    try:
        for preset in selected:
            # Refresh admin JWT before each preset to avoid expiration on multi-hour runs
            token = admin_login(base_url, username, password)
            res = run_single_config(
                preset=preset,
                samples=samples,
                base_url=base_url,
                token=token,
                warmup=args.warmup,
                timeout=args.timeout,
                token_pattern=token_pattern,
            )
            results.append(res)
            save_outputs(args.output_dir, results, meta)
    finally:
        if not args.no_restore and restore_payload:
            print(f"\nRestoring original /admin/config: {json.dumps(restore_payload)}")
            try:
                restore_token = admin_login(base_url, username, password)
                apply_config(base_url, restore_token, restore_payload)
            except Exception as exc:
                print(f"WARNING: failed to restore /admin/config: {exc}")

    print("\n" + format_markdown_table(results))
    print("\n## Recursos de Hardware\n\n" + format_resources_markdown_table(results))
    if not results:
        save_outputs(args.output_dir, results, meta)


if __name__ == "__main__":
    main()
