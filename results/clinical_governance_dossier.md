# Dossier Técnico de Gobernanza Clínica IA · EU AI Act Anexo III (UCI #296)

**Sistema:** Clinical Readmission AI Governance Platform (`clinical-readmission-ai-governance-platform`)  
**Autor / Firma técnica:** Alejandro Montejo de Luna  
**Dataset real:** Diabetes 130-US Hospitals (Strack et al., 2014, UCI #296, CC BY 4.0) — `101766` encuentros reales → `2426` en cuarentena + `99340` elegibles (**0 filas sintéticas**) · SHA-256 `b842d3e7f3e3b0444951...`

> **AVISO CLÍNICO:** Software exclusivamente **educativo y de auditoría de gobernanza IA**. **NO es un dispositivo médico ni consejo clínico.** Los costes de reingreso (`€8.500`), intervención (`€180`) y reducción relativa de riesgo (`25 %`) son **ilustrativos**.

---

## 1. Integridad Medallion SQLite (8 aserciones clínicas)

| Aserción SQL | Estado | Valor observado |
| --- | --- | --- |
| `bronze_rows_101766` | `PASS` | `101766` |
| `quarantine_exact_partition` | `PASS` | `2426` |
| `zero_expired_hospice_in_silver` | `PASS` | `0` |
| `zero_patient_overlap_splits` | `PASS` | `0` |
| `index_view_unique_patients` | `PASS` | `69987` |
| `zero_variance_drugs_excluded` | `PASS` | `1,1` |
| `prevalence_bias_multi_vs_index_gt_2pp` | `PASS` | `2.41` |
| `protected_demographics_excluded_from_features` | `PASS` | `True` |

## 2. Fuga de pacientes repetidos y benchmark clínico (holdout disjunto por `patient_nbr`)

- **Fuga en *row-split* ingenuo:** **`41.83%`** de los encuentros de test compartían paciente con entrenamiento (`ROC 0.6518` vs `0.6492` disjunto, inflación `+0.0026`).

| Modelo | Cohorte | ROC-AUC | PR-AUC | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: |
| Regla clínica LACE (proxy) | `all_eligible` | `0.5974` | `0.1660` | `0.1007` | `0.0020` |
| IRLS L2 limpio + Platt | `all_eligible` | `0.6505` | `0.1968` | `0.0989` | `0.0065` |
| GBT limpio d=3 + Platt | `all_eligible` | `0.6508` | `0.1933` | `0.0990` | `0.0031` |
| GBT limpio d=3 + PAVA | `all_eligible` | `0.6508` | `0.1933` | `0.0991` | `0.0057` |
| GBT solo visita índice | `index_only` | `0.6315` | `0.1470` | `0.0814` | `0.0024` |

## 3. Cobertura Conformal 90 % (rescate de clase minoritaria `<30`)

| Método | Global | No reingreso (`y=0`) | Reingreso `<30` (`y=1`) | HITL | Vacíos |
| --- | ---: | ---: | ---: | ---: | ---: |
| `marginal_split` | `89.8%` | `100.0%` | `12.0%` | `5.5%` | `0` |
| `mondrian_split` | `90.1%` | `90.2%` | `89.6%` | `66.8%` | `0` |

## 4. Triaje de transición con cupo de enfermería (costes ilustrativos)

| Política | Inscritos | Captura `<30` | Coste prog. | Ahorro neto (€) |
| --- | ---: | ---: | ---: | ---: |
| Sin intervención (baseline) | `0` (`0.0%`) | `0.0%` | `€0` | `€+0` |
| LACE Top-15% (cupo enfermería) | `2962` (`15.0%`) | `24.4%` | `€533,160` | `€+648,340` |
| ML GBT Top-15% (mismo cupo) | `2962` (`15.0%`) | `28.2%` | `€533,160` | `€+831,090` |
| ML óptimo sin tope (p≥0.085) | `11470` (`58.1%`) | `76.3%` | `€2,064,600` | `€+1,630,775` |
| Mondrian HITL (cupo flex 20%) | `3949` (`20.0%`) | `36.4%` | `€710,820` | `€+1,052,930` |

## 5. Auditoría de 3 ejes EU AI Act Anexo III y deriva geriátrica `70+`

| Eje | `ΔFPR` (pp) | `ΔTPR` (pp) | Veredicto (`≤5 pp`) |
| --- | ---: | ---: | --- |
| `race` | `8.97` | `21.76` | `REVIEW_REQUIRED` |
| `gender` | `0.83` | `0.29` | `PASS` |
| `age_bracket` | `1.36` | `13.42` | `PASS` |

- **Mitigación por umbral (`age_bracket`):** `ΔFPR 1.36 → 0.54 pp` (`PASS`), recall global `27.8% → 28.3%`.
- **Deriva geriátrica (`<70 → 70+`, `n_eval = 35446`, real `12.3%`):** `Frozen ECE 0.0101` → `Platt ECE 0.0046` (`+54.5%` red.) · `PAVA ECE 0.0091`.

## 6. Trazabilidad SHA-256 y limitaciones honestas

- **Ledger SQLite SHA-256:** `valid = True` · `65` eventos encadenados · `head_hash = 199acfdffaca4edfafa9faa7...`
- **Limitaciones honestas:** Datos históricos de 1999–2008 en EE. UU.; ausencia de determinantes sociales, adherencia domiciliaria y notas clínicas libres explica el techo realista de discriminación (`ROC ~0.65–0.69`).

---
*Generado automáticamente por `clin-ai run` · Código MIT © 2026 Alejandro Montejo de Luna · Datos UCI #296 CC BY 4.0*
