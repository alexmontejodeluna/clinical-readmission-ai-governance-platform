# Clinical Readmission AI Governance Platform · EU AI Act Anexo III (`UCI #296`)

![CI](https://github.com/alexmontejodeluna/clinical-readmission-ai-governance-platform/actions/workflows/tests.yml/badge.svg)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Real Data](https://img.shields.io/badge/UCI%20%23296-101%2C766%20real%20encounters%20%7C%200%20synthetic-059669)
![License MIT](https://img.shields.io/badge/license-MIT-slate)

> **AVISO CLÍNICO OBLIGATORIO:** Software exclusivamente **educativo y de auditoría de gobernanza de IA** (Reglamento UE de IA / Anexo III). **NO es un dispositivo médico, ni un sistema de diagnóstico ni consejo clínico.** Los costes de transición al alta son parámetros ilustrativos.

**Studio interactivo offline (7 pestañas · GitHub Pages):** https://alexmontejodeluna.github.io/clinical-readmission-ai-governance-platform/  
**Autor:** Alejandro Montejo de Luna

Plataforma docente y de ingeniería de gobernanza de IA clínica construida sobre **101.766 encuentros hospitalarios reales** (*Diabetes 130-US Hospitals*, Strack et al., 2014, **UCI #296**, licencia **CC BY 4.0**, **0 filas sintéticas**): almacén **Medallion SQLite** con **cuarentena clínica real (`2.426` fallecidos/hospice/unknown)** y **0 solape de pacientes (`patient_nbr`)**, `8` aserciones SQL, **IRLS L2 y GBT por histogramas (`uint8`) en NumPy puro**, **auditoría de fuga por paciente repetido**, **5-fold Group CV**, **rescate conformal Mondrian de clase minoritaria (`<30`)**, **ROI ilustrativo de transición con cupo enfermería**, **auditoría EU AI Act Anexo III en 3 ejes (`race`, `gender`, `age_bracket`) + mitigación `Equal-FPR`**, **deriva geriátrica `<70 → 70+`**, **API FastAPI (15 endpoints)**, **CLI `clin-ai` (8 comandos)**, **ledger SHA-256 (`65` filas)** y **guía docente de 16 h con rúbrica**.

> **English Executive Summary:** Educational EU AI Act Annex III clinical governance platform built on **101,766 real US hospital encounters (UCI #296, CC BY 4.0, 0 synthetic rows)** with Medallion SQLite (`2,426` expired/hospice/unknown quarantined, `0` patient overlap across train/cal/test, `8/8` SQL assertions). On the strict patient-disjoint holdout (`n = 19,745`), naive row-splitting leaked **`41.83%`** of test encounters (`8,310 / 19,868`). Honest clinical discrimination hits **`0.6508` ROC (`0.6537` 5-fold Group CV)** vs `0.5974` LACE proxy — yet at the **exact same 15% nurse capacity (`2,962` discharges)**, `GBT Top-15%` catches **`+86` more `<30` readmissions (`642` vs `556`, `+€182,750` illustrative net savings)**. **Headline conformal finding:** Marginal Split Conformal (`α = 0.10`) achieved `89.8%` global coverage by covering **`100.0%`** of non-readmissions and only **`12.0%`** of `<30` readmissions; **Mondrian rescued `<30` coverage to `89.6%` (`+77.6 pp`)** (honestly exposing a `66.8%` HITL review load due to the `0.65` ROC ceiling). Even with `race` and `gender` **excluded from model features**, `race` showed **`ΔFPR 8.97 pp / ΔTPR 21.76 pp` (`REVIEW_REQUIRED`)**, demonstrating empirically why *Fairness-Through-Unawareness* fails. Under real **Geriatric `70+` shift (`n_eval = 35,446`)**, Platt recalibration cut **ECE by `−54.5%` (`0.0101 → 0.0046`)** with zero tree retraining.

---

## Paneles verificados (180 dpi · generados por `clin-ai run`)

### 1. Techo clínico realista, fuga por paciente, rescate Mondrian (`12.0% → 89.6%`) y deriva geriátrica `70+`
![Gobernanza clínica EU AI Act Anexo III en 101.766 encuentros reales](assets/clinical_leakage_and_benchmark.png)

### 2. ROI de transición (cupo enfermería), calibración, equidad 3 ejes y mitigación `Equal-FPR`
![Economía de transición clínica, equidad Anexo III y mitigación por umbral](assets/clinical_roi_and_fairness.png)

### 3. Permutación clínica, atribución log-odds exacta y gradientes reales (ingresos previos y edad)
![Explicabilidad clínica log-odds, permutación y curvas reales de riesgo](assets/clinical_explainability_cohort.png)

---

## Resultados verificados (`results/metrics.json`)

> Integridad de `data/raw/uci296_diabetes_101k.csv.gz`: SHA-256 `b842d3e7f3e3b04449512a36c94276f4d278f1f085f6da019578ea33e38ed5bc` · `8/8` aserciones SQL `PASS` (`101.766` Bronze → `2.426` cuarentena [`2.423` `EXPIRED_OR_HOSPICE`, `3` `UNKNOWN_GENDER`] + `99.340` elegibles / `69.987` pacientes índice únicos). Pipeline completo en **26,8 s** en CPU.

### A. Benchmark clínico disjunto por paciente (`test_patients`, `n = 19.745`) y `5-fold Group CV`

| Modelo (22 variables clínicas, sin raza/género) | Cohorte | ROC-AUC holdout | PR-AUC | Brier | ECE | ROC 5-fold CV |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Regla clínica LACE (proxy) | `all_eligible` | `0.5974` | `0.1660` | `0.1007` | `0.0020` | `0.5997 ± 0.0096` |
| IRLS L2 limpio + Platt | `all_eligible` | `0.6505` | **`0.1968`** | **`0.0989`** | `0.0065` | `0.6529 ± 0.0044` |
| **GBT limpio `d=3` + Platt** | `all_eligible` | **`0.6508`** | `0.1933` | `0.0990` | `0.0031` | **`0.6537 ± 0.0050`** |
| GBT limpio `d=3` + PAVA | `all_eligible` | `0.6508` | `0.1933` | `0.0991` | `0.0057` | — |
| GBT solo visita índice | `index_only` | `0.6315` | `0.1470` | `0.0814` | `0.0024` | — |

- **Fuga en *row-split* ingenuo:** **`41.83%`** (`8.310 / 19.868`) de los encuentros de test compartían paciente con entrenamiento (`ROC 0.6518` vs `0.6492` disjunto, `+0.0026`).
- **Sesgo multi-visita:** prevalencia `<30` en todos los elegibles **`11.39%`** vs solo primera visita índice **`8.98%`** (**`+2.41 pp`**).

### B. Rescate conformal Mondrian de clase minoritaria (`α = 0.10`, objetivo `90%`)

| Método | Global | No reingreso (`y=0`) | Reingreso `<30` (`y=1`) | Carga HITL | Vacíos |
| --- | ---: | ---: | ---: | ---: | ---: |
| `marginal_split` | `89.8%` | `100.0%` | **`12.0%`** | `5.5%` (`1.082`) | `0` |
| **`mondrian_split`** | **`90.1%`** | **`90.2%`** | **`89.6%` (`+77.6 pp`)** | **`66.8%`** (`13.184`) | `0` |

*Hallazgo honesto clave:* con una señal clínica moderada (`ROC ~0.65`), garantizar `~90%` de cobertura real en la clase minoritaria `<30` obliga a escalar el `66.8%` de las altas a revisión humana (`HITL_CARE_REVIEW`).

### C. Triaje de transición con cupo de enfermería (costes ilustrativos: `€8.500` / `€180` / `25%` RRR)

| Política | Inscritos | Captura `<30` | Coste prog. | Ahorro neto (€) |
| --- | ---: | ---: | ---: | ---: |
| Sin intervención | `0` (`0.0%`) | `0.0%` | `€0` | `€+0` |
| LACE Top-15% (cupo enfermería) | `2.962` (`15.0%`) | `24.4%` (`556`) | `€533,160` | `€+648,340` |
| **ML GBT Top-15% (mismo cupo)** | `2.962` (`15.0%`) | **`28.2%` (`642`)** | `€533,160` | **`€+831,090` (`+€182,750`)** |
| Mondrian HITL (cupo flex 20%) | `3.949` (`20.0%`) | `36.4%` (`830`) | `€710,820` | `€+1,052,930` |
| ML óptimo sin tope (`p ≥ 0.085`) | `11.470` (`58.1%`) | `76.3%` (`1.739`) | `€2,064,600` | `€+1,630,775` |

### D. Auditoría EU AI Act Anexo III (3 ejes excluidos del modelo) y deriva geriátrica `70+`

| Eje protegido (excluido de `X`) | `ΔFPR` (pp) | `ΔTPR` (pp) | Veredicto (`≤5 pp`) |
| --- | ---: | ---: | --- |
| **`race`** | **`8.97`** | **`21.76`** | **`REVIEW_REQUIRED`** |
| `gender` | `0.83` | `0.29` | `PASS` |
| `age_bracket` | `1.36` | `13.42` | `PASS` |

- **Mitigación `Equal-FPR` (`age_bracket`, calibrada en `cal_patients`):** `ΔFPR` **`1.36 → 0.54 pp`** (`PASS`), recall global `27.8% → 28.3%`.
- **Deriva geriátrica real (`<70 → 70+`, `n_eval = 35.446`, base `10.6% → 12.26%`, `ROC 0.6091`):** `Frozen ECE 0.0101` → **`Platt ECE 0.0046` (`−54.5%`)** · `PAVA ECE 0.0091`.
- **Top drivers por permutación (`n=6.000`):** `number_inpatient_log` (`+0.0753` ROC), `is_home_discharge` (`+0.0268`), `age_mid` (`+0.0045`), `number_emergency_log` (`+0.0036`).
- **Gradiente real por ingresos previos:** `0` (`8.59%`) → `1` (`13.25%`) → `2` (`17.93%`) → `3` (`21.03%`) → **`4+` (`31.36%`)**.
- **Ledger SQLite SHA-256:** `65` eventos encadenados (`valid = True`).

---

## Arquitectura del repositorio

```text
clinical-readmission-ai-governance-platform/
├── data/raw/uci296_diabetes_101k.csv.gz   # 101.766 encuentros reales (UCI #296, CC BY 4.0)
├── src/clinical_ai_platform/
│   ├── data/ingest.py                     # Bronze -> Quarantine (2.426) / Silver -> 2 vistas Gold + 8 aserciones
│   ├── models/{logistic,gbt,calibration,conformal}.py
│   ├── evaluation/{benchmark,clinical_roi,fairness_shift,explain}.py
│   ├── governance/{ledger,clinical_dossier}.py
│   ├── reporting/charts.py                # 3 paneles 180 dpi × 4 subgráficos (12 totales)
│   ├── web/studio_builder.py              # Studio offline de 7 pestañas (cero CDNs)
│   ├── api/app.py                         # FastAPI con 15 endpoints + PNGs en vivo
│   └── cli/main.py                        # CLI clin-ai (8 comandos)
├── tests/                                 # 6 suites modulares (20 tests pytest)
├── docs/                                  # index.html (Pages) + guía 16 h + rúbrica + arquitectura
├── results/                               # metrics.json, live_model.json, CSV muestra, dossier MD, ledger
└── assets/                                # 3 gráficos PNG verificados visualmente
```

---

## Reproducción rápida

```bash
python -m pip install -e .
clin-ai run                                          # pipeline completo 101k (~27 s en CPU)
clin-ai verify-saved                                 # SHA-256 raw + ledger + artefactos
clin-ai explain-json --file examples/sample_discharge_high_risk.json
clin-ai triage-budget --discharges 1000 --budget-pct 15
clin-ai verify-ledger --db results/audit_ledger.sqlite
pytest -v                                            # 20/20 tests
clin-ai serve --port 8000                            # API FastAPI en http://127.0.0.1:8000/docs
```

O con Docker: `docker compose up --build`.

---

## Material docente

- [`docs/guia_docente_16h.md`](docs/guia_docente_16h.md) — 16 h (8 sesiones × 2 h) sobre IA clínica de alto riesgo (EU AI Act Anexo III).
- [`docs/arquitectura_medallion_clinica.md`](docs/arquitectura_medallion_clinica.md) — Contrato Medallion clínico y aislamiento por `patient_nbr`.
- [`docs/rubrica_ia_clinica.md`](docs/rubrica_ia_clinica.md) — Rúbrica analítica de evaluación y defensa oral.

---

## Limitaciones honestas y descargo

- **No apto para uso asistencial real:** datos históricos de 1999–2008 en EE. UU. sin determinantes sociales, adherencia terapéutica ni notas clínicas libres.
- **Costes ilustrativos:** los ahorros reflejan una simulación pedagógica tipo CMS HRRP (`€8.500` / `€180` / `25% RRR`).

---

## Licencia y atribución

- **Código, documentación y gráficos:** MIT © 2026 Alejandro Montejo de Luna.
- **Dataset:** Strack, B., DeShazo, J. P., Gennings, C., et al. (2014). *Diabetes 130-US Hospitals for Years 1999–2008*, UCI ML Repository #296 (**CC BY 4.0**).
