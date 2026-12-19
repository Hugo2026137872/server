# OCR Benchmark Summary

- **Base URL:** `http://localhost:8000`
- **Dataset:** `HME100K (test)` (start=0, n=5000, warmup=3)

| Configuração | OK/Total | ExpRate | ≤1 err | ≤2 err | TokAcc | Média (ms) | P50 (ms) | P95 (ms) | p/s | Fallback |
|---|---|---|---|---|---|---|---|---|---|---|
| Keras (1w, beam=1, TTA=off) | 5000/5000 | 70.90% | 85.92% | 91.20% | 96.12% | 321.0 | 283.3 | 617.7 | 3.11 | 0.0% |
| Keras (1w, beam=6, TTA=off) | 5000/5000 | 71.02% | 86.04% | 91.48% | 96.18% | 357.3 | 319.4 | 670.2 | 2.80 | 0.0% |
| Keras (1w, beam=6, TTA=on) | 5000/5000 | 71.60% | 86.36% | 91.68% | 96.27% | 362.2 | 324.5 | 677.3 | 2.76 | 0.0% |
| Keras (1w, beam=16, TTA=off) | 5000/5000 | 71.00% | 86.02% | 91.40% | 96.10% | 388.8 | 349.9 | 709.8 | 2.57 | 0.0% |
| Keras (1w, beam=16, TTA=on) | 5000/5000 | 71.58% | 86.34% | 91.62% | 96.21% | 397.4 | 356.1 | 738.3 | 2.52 | 0.0% |
| Auto Keras+Qwen (1w, beam=6, TTA=on) | 5000/5000 | 72.00% | 86.70% | 91.92% | 96.40% | 588.2 | 352.0 | 1982.6 | 1.70 | 4.1% |

## Recursos de Hardware

> Métricas de hardware recolhidas durante uma amostra de **1000 imagens** por configuração.

| Configuração | VRAM Média (MB) | VRAM Pico (MB) | GPU Média (%) | GPU Pico (%) | RAM Pico (GB) | CPU Média (%) | Temp Pico (°C) |
|---|---|---|---|---|---|---|---|
| Keras (1w, beam=1, TTA=off) | 1465.4 | 1489.0 | 9.4 | 14.0 | 3.46 | 10.2 | 48.0 |
| Keras (1w, beam=6, TTA=off) | 1490.5 | 1620.0 | 12.8 | 19.0 | 3.51 | 10.4 | 54.0 |
| Keras (1w, beam=6, TTA=on) | 1938.1 | 3136.0 | 20.6 | 36.0 | 3.46 | 10.7 | 65.0 |
| Keras (1w, beam=16, TTA=off) | 1619.6 | 2352.0 | 17.5 | 37.0 | 3.44 | 10.6 | 64.0 |
| Keras (1w, beam=16, TTA=on) | 2288.5 | 14088.0 | 35.1 | 78.0 | 3.49 | 10.7 | 62.0 |
| Auto Keras+Qwen (1w, beam=6, TTA=on) | 9410.5 | 10280.0 | 25.1 | 61.0 | 5.31 | 10.7 | 62.0 |
