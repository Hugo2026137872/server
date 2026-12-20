# Validação Numérica de EDPs e Telemetria (1.000 execuções)

- **Execuções:** 1000 (200/classe, grelha `48×48`)
- **Erros HTTP:** 0
- **Tempo total:** 17.23s
- **Rejeição de EDP não suportada:** HTTP `422`

| Classe de EDP | OK/Total | MAE Médio | RMSE Médio | L∞ Máx. | Solve Médio (ms) | Solve P95 (ms) | E2E Médio (ms) | E2E P95 (ms) |
|---|---|---|---|---|---|---|---|---|
| heat_1d | 200/200 | 5.35e-05 | 6.47e-05 | 1.36e-04 | 5.22 | 5.69 | 19.18 | 34.56 |
| wave_1d | 200/200 | 9.33e-05 | 1.31e-04 | 6.59e-04 | 0.61 | 0.87 | 14.93 | 26.85 |
| laplace_2d | 200/200 | 7.22e-05 | 9.20e-05 | 3.23e-04 | 3.81 | 4.34 | 16.32 | 30.15 |
| poisson_2d | 200/200 | 2.16e-04 | 2.72e-04 | 9.27e-04 | 4.29 | 4.68 | 18.82 | 31.97 |
| advection_1d | 200/200 | 4.16e-04 | 9.09e-04 | 8.23e-03 | 0.86 | 1.27 | 15.89 | 28.54 |
