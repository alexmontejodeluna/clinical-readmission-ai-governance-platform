# Rúbrica Analítica de Evaluación Clínica y Gobernanza IA (10 puntos)

| Criterio | Peso | Sobresaliente (100 %) | Aceptable (60 %) | Insuficiente (0 %) |
| --- | --- | --- | --- | --- |
| **1. Elegibilidad y anti-fuga** | 2,5 pts | Aísla fallecidos/hospice, garantiza `0` solape por `patient_nbr` y documenta sesgo multi-visita (`todos` vs `índice`). | Excluye fallecidos pero usa *row-split* aleatorio. | Mezcla pacientes repetidos entre train y test. |
| **2. Realismo métrico y calibración** | 2,0 pts | Interpreta honestamente el techo `ROC`, reporta Brier/ECE (`Platt`/`PAVA`) y `5` folds agrupados. | Solo muestra `ROC-AUC` en un corte único. | Presenta solo *accuracy* sobre clase desbalanceada (`88.6%` trivial). |
| **3. Mondrian HITL y ROI clínico** | 2,0 pts | Justifica el rescate de `<30` con `Mondrian` y declara costes como ilustrativos con cupo enfermería real. | Compara modelos sin restricción de capacidad. | Despliega automatización sin revisión humana (`HITL`). |
| **4. Equidad 3 ejes y deriva `70+`** | 1,5 pts | Audita raza, género y edad, aplica mitigación en `cal_patients` y evalúa deriva geriátrica. | Audita solo métrica global agregada. | Asume que quitar `race`/`gender` elimina todo sesgo. |
| **5. Gobernanza y defensa oral** | 2,0 pts | Explica un alta en log-odds, verifica ledger SHA-256 e incluye descargo no-médico explícito. | Lee resultados sin aterrizar límites clínicos. | Omite advertencias éticas y trazabilidad. |
