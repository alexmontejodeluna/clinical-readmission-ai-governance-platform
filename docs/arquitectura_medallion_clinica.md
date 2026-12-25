# Arquitectura Medallion Clínica Anti-Fuga (`Bronze → Quarantine / Silver → Gold`)

Diseño en SQLite sobre **101.766 encuentros reales** (`UCI #296`, CC BY 4.0, `0` filas sintéticas) con aislamiento de pacientes repetidos y exclusión explícita de variables protegidas (`race`, `gender`).

## Capas
1. **`bronze_uci296_101k` (`101.766` filas):** carga inmutable verificada con SHA-256 (`b842d3e7f3e3b044...`).
2. **`quarantine_ineligible_encounters` (`2.426` filas reales):** aísla `2.423` altas por fallecimiento/hospice (`discharge_disposition_id` `11, 13, 14, 19, 20, 21`) y `3` registros `Unknown/Invalid` en `gender`.
3. **`silver_eligible_encounters` (`99.340` encuentros):** partición determinista **disjunta por `patient_nbr`** (`SHA-256(patient_nbr) % 100`: `60%` train / `20%` cal / `20%` test), `fold_id` agrupado (`5` folds) y marca `is_index_encounter`.
4. **Vistas Gold:**
   - `v_gold_clinical_encounters` (`99.340` filas, `22` variables clínicas sin `race`/`gender`).
   - `v_gold_index_patients` (`69.987` pacientes únicos, 1.er encuentro elegible).

## 8 aserciones SQL automatizadas
Recuento Bronze exacto, partición exacta `Silver + Quarantine = Bronze`, cero fallecidos/hospice en Silver, **`0` solape de `patient_nbr`** entre train/cal/test (`INTERSECT`), unicidad de `patient_nbr` en `v_gold_index_patients`, exclusión de fármacos sin varianza (`examide`, `citoglipton`), confirmación del sesgo de prevalencia (`todos > índice + 2 pp`) y exclusión de `race`/`gender` de las features del modelo.
