# Guía Docente (16 h · 8 sesiones × 2 h) — Gobernanza de IA Clínica (EU AI Act Anexo III)

**Público objetivo:** Formación ejecutiva en IA y salud, Escuelas de Negocios, Máster en Ciencia de Datos y FP Superior en IA y Big Data.  
**Autor:** Alejandro Montejo de Luna · **Aviso:** uso exclusivamente educativo (**no es dispositivo médico ni consejo clínico**).

| Sesión | Duración | Objetivo | Práctica con el repositorio |
| --- | --- | --- | --- |
| 1 | 2 h | Cuarentena clínica y ética del dato | Auditar `quarantine_ineligible_encounters` (`2.426` filas) y explicar por qué excluir fallecidos/hospice. |
| 2 | 2 h | Fuga de pacientes repetidos y sesgo de prevalencia | Comparar *row-split* ingenuo frente a `patient_nbr`-disjoint y `v_gold_index_patients`. |
| 3 | 2 h | Techo realista clínico (`ROC ~0.64–0.69`) | Contrastar `LACE proxy`, `IRLS L2` y `FastBinnedGBT` en `5` folds agrupados. |
| 4 | 2 h | Conformal Mondrian en clase minoritaria | Analizar cómo `Marginal` falla en `<30` (`11.4%`) y cómo `Mondrian` rescata la cobertura de alto riesgo. |
| 5 | 2 h | Economía ilustrativa de transición al alta | Evaluar las 5 políticas con cupo de enfermería (`15%` vs `20%` flex). |
| 6 | 2 h | Auditoría de equidad Anexo III (3 ejes) | Medir `ΔFPR`/`ΔTPR` en raza, género y edad excluyendo atributos protegidos del modelo. |
| 7 | 2 h | Mitigación por umbral y deriva geriátrica `70+` | Calibrar umbrales `Equal-FPR` en `cal_patients` y recalibrar `<70 → 70+` sin reentrenar árboles. |
| 8 | 2 h | Explicabilidad log-odds, ledger SHA-256 y defensa | Presentar ante comité simulado un alta usando `/api/v1/explain` y el dossier EU AI Act descargable. |
