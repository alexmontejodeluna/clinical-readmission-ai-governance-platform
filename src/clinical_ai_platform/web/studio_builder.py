"""Builds self-contained offline 7-tab HTML5 Clinical Readmission AI Studio (docs/index.html)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_7tab_clinical_workbench(payload: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clinical Readmission AI Governance Studio · EU AI Act Anexo III (UCI #296)</title>
<style>
  :root {{
    --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#475569; --line:#cbd5e1;
    --green:#059669; --green-bg:#ecfdf5; --red:#dc2626; --red-bg:#fef2f2;
    --amber:#d97706; --amber-bg:#fffbeb; --blue:#2563eb;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--ink); line-height:1.45; }}
  header {{ background:#0f172a; color:#fff; padding:22px 20px; }}
  header h1 {{ margin:0 0 6px; font-size:1.40rem; }}
  header p {{ margin:0; color:#cbd5e1; font-size:0.90rem; max-width:1120px; }}
  main {{ max-width:1260px; margin:0 auto; padding:18px 16px 42px; }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; }}
  .tab-btn {{ border:1px solid var(--line); background:#fff; color:var(--ink); padding:9px 12px; border-radius:10px; font-weight:700; font-size:0.81rem; cursor:pointer; }}
  .tab-btn.active {{ background:#0f172a; color:#fff; border-color:#0f172a; }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; margin-bottom:16px; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
  .hidden {{ display:none; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin-top:12px; }}
  .kpi {{ background:#f8fafc; border:1px solid var(--line); border-radius:10px; padding:12px; }}
  .kpi .lbl {{ font-size:0.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:.03em; }}
  .kpi .val {{ font-size:1.25rem; font-weight:800; margin-top:2px; }}
  .kpi .sub {{ font-size:0.74rem; color:var(--muted); }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:0.71rem; font-weight:700; }}
  .b-pass {{ background:var(--green-bg); color:var(--green); border:1px solid #a7f3d0; }}
  .b-warn {{ background:var(--amber-bg); color:var(--amber); border:1px solid #fde68a; }}
  .b-block {{ background:var(--red-bg); color:var(--red); border:1px solid #fecaca; }}
  button.export {{ background:#0f172a; color:#fff; border:1px solid #0f172a; padding:8px 14px; border-radius:8px; font-weight:700; cursor:pointer; }}
  .table-wrap {{ overflow-x:auto; max-height:420px; overflow-y:auto; border:1px solid var(--line); border-radius:10px; margin-top:12px; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.81rem; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid #e2e8f0; text-align:left; white-space:nowrap; }}
  th {{ position:sticky; top:0; background:#f1f5f9; z-index:1; }}
  .grid-2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  @media (max-width:860px) {{ .grid-2 {{ grid-template-columns:1fr; }} }}
  .div-track {{ position:relative; height:12px; background:#f1f5f9; border-radius:6px; overflow:hidden; margin:4px 0; }}
  .div-mid {{ position:absolute; left:50%; top:0; bottom:0; width:1px; background:#64748b; }}
  .div-bar {{ position:absolute; top:1px; bottom:1px; border-radius:4px; }}
  .form-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:10px; }}
  .field label {{ display:block; font-size:0.74rem; font-weight:700; color:var(--muted); margin-bottom:3px; }}
  .field input, .field select {{ width:100%; padding:6px 8px; border:1px solid var(--line); border-radius:7px; font-size:0.83rem; }}
  footer {{ text-align:center; font-size:0.79rem; color:var(--muted); margin-top:24px; }}
</style>
</head>
<body>
<header>
  <h1>EU AI Act Anexo III · Gobernanza de IA Clínica en 101.766 Encuentros Reales (UCI #296)</h1>
  <p>Plataforma educativa offline (<strong>CC BY 4.0, 0 filas sintéticas, NO es dispositivo médico</strong>): cuarentena de fallecidos/hospice, fuga por paciente repetido, Mondrian Conformal 90 %, ROI de transición, equidad en 3 ejes, deriva geriátrica <code>70+</code> y simulador vivo.</p>
</header>
<main>
  <div class="tabs">
    <button class="tab-btn active" data-tab="bench">1. Fuga y Benchmark</button>
    <button class="tab-btn" data-tab="conformal">2. Mondrian 90% (&lt;30)</button>
    <button class="tab-btn" data-tab="roi">3. Triaje y ROI Clínico</button>
    <button class="tab-btn" data-tab="fairness">4. Equidad 3 Ejes</button>
    <button class="tab-btn" data-tab="shift">5. Deriva Geriátrica 70+</button>
    <button class="tab-btn" data-tab="calc">6. Simulador Alta + Dossier</button>
    <button class="tab-btn" data-tab="sample">7. Muestra Real Holdout</button>
  </div>

  <section id="tab-bench">
    <div class="panel">
      <div class="kpis" id="benchKpis"></div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Modelo</th><th>Cohorte</th><th>ROC-AUC</th><th>PR-AUC</th><th>Brier</th><th>ECE</th></tr></thead>
          <tbody id="benchBody"></tbody>
        </table>
      </div>
      <div class="panel" style="background:#fef2f2;border-color:#fca5a5;margin-top:14px;margin-bottom:0;" id="leakBox"></div>
    </div>
  </section>

  <section id="tab-conformal" class="hidden">
    <div class="panel">
      <h3 style="margin-top:0;">Cobertura Conformal al 90 %: rescate de clase minoritaria (&lt;30 días)</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Método</th><th>Global</th><th>No reingr. (y=0)</th><th>Reingr. &lt;30 (y=1)</th><th>HITL</th><th>Vacíos</th></tr></thead>
          <tbody id="confBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="tab-roi" class="hidden">
    <div class="panel">
      <p style="font-size:0.84rem;color:var(--muted);margin-top:0;">Parámetros ilustrativos: €8.500 reingreso / €180 programa transición / 25% RRR esperada.</p>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Política</th><th>Inscritos</th><th>Captura &lt;30</th><th>Coste prog.</th><th>Ahorro neto (€)</th></tr></thead>
          <tbody id="roiBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="tab-fairness" class="hidden">
    <div class="panel">
      <h3 style="margin-top:0;">Auditoría EU AI Act Anexo III (3 ejes protegidos excluidos del modelo)</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Eje</th><th>ΔFPR (pp)</th><th>ΔTPR (pp)</th><th>Veredicto (≤5 pp)</th></tr></thead>
          <tbody id="fairBody"></tbody>
        </table>
      </div>
      <div class="kpis" id="mitKpis"></div>
    </div>
  </section>

  <section id="tab-shift" class="hidden">
    <div class="panel">
      <h3 style="margin-top:0;">Deriva real de subpoblación: pacientes &lt;70 → geriátricos 70+</h3>
      <div class="kpis" id="shiftKpis"></div>
    </div>
  </section>

  <section id="tab-calc" class="hidden">
    <div class="panel">
      <div class="grid-2">
        <div>
          <h3 style="margin-top:0;">Simulador educativo de riesgo de reingreso &lt;30 días</h3>
          <div class="form-grid">
            <div class="field"><label>Ingresos previos</label><input id="cInp" type="number" value="2" min="0" max="15"></div>
            <div class="field"><label>Días de ingreso</label><input id="cLos" type="number" value="6" min="1" max="14"></div>
            <div class="field"><label>Edad media (años)</label><input id="cAge" type="number" value="75" min="5" max="95"></div>
            <div class="field"><label>N.º fármacos</label><input id="cMed" type="number" value="18" min="1" max="60"></div>
            <div class="field"><label>Diagnósticos</label><input id="cDiag" type="number" value="8" min="1" max="16"></div>
            <div class="field"><label>Alta domicilio (1/0)</label><select id="cHome"><option value="1">1 (Domicilio)</option><option value="0">0 (Centro/SNF)</option></select></div>
            <div class="field"><label>HbA1c medida (1/0)</label><select id="cA1c"><option value="0">0 (No)</option><option value="1">1 (Sí)</option></select></div>
            <div class="field"><label>Cambio insulina (1/0)</label><select id="cIns"><option value="1">1 (Sí)</option><option value="0">0 (No)</option></select></div>
          </div>
          <div class="kpis" id="calcKpis"></div>
        </div>
        <div class="panel" style="margin:0;background:#f8fafc;">
          <h4 style="margin-top:0;">Contribución exacta log-odds (top 8 drivers)</h4>
          <div id="calcBars"></div>
          <div style="margin-top:14px;">
            <button class="export" id="dlDossierBtn">Descargar Dossier EU AI Act (.md)</button>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-sample" class="hidden">
    <div class="panel">
      <h3 style="margin-top:0;">Muestra real holdout disjunto (120 encuentros)</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>ID</th><th>Edad</th><th>Raza (audit)</th><th>Género (audit)</th><th>LACE</th><th>Real &lt;30</th><th>p_GBT</th><th>Zona Mondrian</th></tr></thead>
          <tbody id="sampleBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <footer>Datos reales: UCI #296 Diabetes 130-US Hospitals (CC BY 4.0, 0 filas sintéticas) · Código MIT © 2026 Alejandro Montejo de Luna · Uso exclusivamente educativo, NO médico.</footer>
</main>
<script>
const DATA = {data_json};
const M = DATA.metrics;
const LM = DATA.live_model;

document.querySelectorAll('.tab-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const t = btn.dataset.tab;
    document.querySelectorAll('main > section').forEach(sec => sec.classList.toggle('hidden', sec.id !== 'tab-' + t));
  }});
}});

// Tab 1
const LA = M.patient_leakage_audit;
document.getElementById('benchKpis').innerHTML = `
  <div class="kpi"><div class="lbl">Encuentros Bronze</div><div class="val">${{M.n_bronze_encounters.toLocaleString()}}</div><div class="sub">0 filas sintéticas</div></div>
  <div class="kpi"><div class="lbl">Cuarentena clínica</div><div class="val">${{M.n_quarantine.toLocaleString()}}</div><div class="sub">fallecidos / hospice</div></div>
  <div class="kpi"><div class="lbl">Aserciones SQL</div><div class="val">${{M.sql_assertions.filter(a=>a.passed).length}}/${{M.sql_assertions.length}}</div><div class="sub">0 solape paciente</div></div>
  <div class="kpi"><div class="lbl">Ledger SHA-256</div><div class="val">${{M.sqlite_ledger_rows}}</div><div class="sub">valid=${{M.sqlite_ledger_valid}}</div></div>
`;
document.getElementById('benchBody').innerHTML = M.models_benchmark.map(r =>
  `<tr><td><strong>${{r.label_es}}</strong></td><td>${{r.cohort}}</td><td>${{r.roc_auc.toFixed(4)}}</td><td>${{r.pr_auc.toFixed(4)}}</td><td>${{r.brier.toFixed(4)}}</td><td>${{r.ece.toFixed(4)}}</td></tr>`
).join('');
document.getElementById('leakBox').innerHTML = `<strong>Alerta de fuga por paciente repetido:</strong> Un split aleatorio por fila filtró el <strong>${{LA.leaked_test_patient_pct}}%</strong> de los encuentros de test (${{LA.leaked_test_encounters.toLocaleString()}}/${{LA.total_random_test_encounters.toLocaleString()}}) — ROC ingenuo ${{LA.naive_row_split.roc_auc.toFixed(4)}} vs disjunto ${{LA.patient_disjoint_split.roc_auc.toFixed(4)}} (inflación +${{LA.roc_inflation.toFixed(4)}}).`;

// Tab 2
document.getElementById('confBody').innerHTML = M.conformal_sets.map(c =>
  `<tr><td><strong>${{c.method}}</strong></td><td>${{(c.global_coverage*100).toFixed(1)}}%</td><td>${{(c.stay_y0_coverage*100).toFixed(1)}}%</td><td><strong>${{(c.readmit_y1_coverage*100).toFixed(1)}}%</strong></td><td>${{(c.hitl_review_rate*100).toFixed(1)}}% (${{c.hitl_count.toLocaleString()}})</td><td>${{c.empty_set_count}}</td></tr>`
).join('');

// Tab 3
document.getElementById('roiBody').innerHTML = M.clinical_roi.policies.map(p =>
  `<tr><td><strong>${{p.label_es}}</strong></td><td>${{p.enrolled.toLocaleString()}} (${{p.enrolled_pct}}%)</td><td>${{p.capture_rate_pct}}%</td><td>€${{p.program_cost_eur.toLocaleString()}}</td><td><strong>€${{p.net_savings_eur >= 0 ? '+' : ''}}${{p.net_savings_eur.toLocaleString()}}</strong></td></tr>`
).join('');

// Tab 4
document.getElementById('fairBody').innerHTML = M.fairness_audit.axes.map(a =>
  `<tr><td><strong>${{a.axis}}</strong></td><td>${{a.delta_fpr_pp.toFixed(2)}} pp</td><td>${{a.delta_tpr_pp.toFixed(2)}} pp</td><td><span class="badge ${{a.verdict==='PASS'?'b-pass':'b-warn'}}">${{a.verdict}}</span></td></tr>`
).join('');
const MIT = M.fairness_audit.mitigation_age_bracket;
document.getElementById('mitKpis').innerHTML = `
  <div class="kpi"><div class="lbl">ΔFPR edad antes</div><div class="val">${{MIT.delta_fpr_before_pp.toFixed(2)}} pp</div><div class="sub">umbral global</div></div>
  <div class="kpi"><div class="lbl">ΔFPR edad después</div><div class="val">${{MIT.delta_fpr_after_pp.toFixed(2)}} pp</div><div class="sub">${{MIT.verdict_after}}</div></div>
  <div class="kpi"><div class="lbl">Recall global</div><div class="val">${{(MIT.global_recall_before*100).toFixed(1)}}% → ${{(MIT.global_recall_after*100).toFixed(1)}}%</div><div class="sub">compromiso equidad</div></div>
`;

// Tab 5
const SH = M.geriatric_shift;
document.getElementById('shiftKpis').innerHTML = `
  <div class="kpi"><div class="lbl">Base &lt;70 / 70+</div><div class="val">${{SH.under70_base_rate_pct}}% → ${{SH.geriatric_eval_base_rate_pct}}%</div><div class="sub">${{SH.n_geriatric_eval.toLocaleString()}} altas eval</div></div>
  <div class="kpi"><div class="lbl">ECE congelado</div><div class="val">${{SH.frozen_under70.ece.toFixed(4)}}</div><div class="sub">pred ${{SH.frozen_under70.mean_pred_pct}}%</div></div>
  <div class="kpi"><div class="lbl">ECE Platt</div><div class="val">${{SH.platt_recalibrated.ece.toFixed(4)}}</div><div class="sub">pred ${{SH.platt_recalibrated.mean_pred_pct}}%</div></div>
  <div class="kpi"><div class="lbl">ECE PAVA</div><div class="val">${{SH.pava_recalibrated.ece.toFixed(4)}}</div><div class="sub">pred ${{SH.pava_recalibrated.mean_pred_pct}}%</div></div>
`;

// Tab 6
function sig(z) {{ const c = Math.max(-35, Math.min(35, z)); return 1.0 / (1.0 + Math.exp(-c)); }}
function updateCalc() {{
  const vals = {{
    number_inpatient_log: Math.log1p(Math.max(0, parseFloat(document.getElementById('cInp').value || '0'))),
    time_in_hospital: parseFloat(document.getElementById('cLos').value || '4'),
    age_mid: parseFloat(document.getElementById('cAge').value || '65'),
    num_medications: parseFloat(document.getElementById('cMed').value || '15'),
    number_diagnoses: parseFloat(document.getElementById('cDiag').value || '7'),
    is_home_discharge: parseFloat(document.getElementById('cHome').value),
    a1c_tested: parseFloat(document.getElementById('cA1c').value),
    insulin_changed: parseFloat(document.getElementById('cIns').value),
  }};
  let z = LM.irls.intercept;
  const cs = [];
  for (let i = 0; i < LM.irls.features.length; i++) {{
    const fn = LM.irls.features[i];
    const xv = (fn in vals) ? vals[fn] : LM.irls.mean[i];
    const c = LM.irls.weights[i] * ((xv - LM.irls.mean[i]) / LM.irls.std[i]);
    z += c; cs.push({{ fn, c }});
  }}
  const p = sig(LM.platt.a * z + LM.platt.b);
  const in0 = p <= LM.mondrian.q0_no_readmit;
  const in1 = (1.0 - p) <= LM.mondrian.q1_readmit_lt30;
  const zone = (in0 && in1) ? 'HITL_CARE_REVIEW' : (in1 ? 'AUTO_HIGH_RISK' : 'AUTO_LOW_RISK');
  const cls = zone === 'AUTO_LOW_RISK' ? 'b-pass' : (zone === 'AUTO_HIGH_RISK' ? 'b-block' : 'b-warn');
  document.getElementById('calcKpis').innerHTML = `
    <div class="kpi"><div class="lbl">Riesgo &lt;30 días</div><div class="val">${{(p*100).toFixed(1)}}%</div><div class="sub">Platt calibrada</div></div>
    <div class="kpi"><div class="lbl">Zona Mondrian 90%</div><div class="val"><span class="badge ${{cls}}">${{zone}}</span></div><div class="sub">uso educativo</div></div>
  `;
  const top8 = cs.sort((a,b) => Math.abs(b.c) - Math.abs(a.c)).slice(0, 8);
  const mx = Math.max(0.1, ...top8.map(x => Math.abs(x.c)));
  document.getElementById('calcBars').innerHTML = top8.map(d => {{
    const w = 48 * Math.abs(d.c) / mx;
    const left = d.c >= 0 ? 50 : (50 - w);
    const col = d.c >= 0 ? '#dc2626' : '#059669';
    return `<div style="margin-bottom:6px;"><div style="display:flex;justify-content:space-between;font-size:0.78rem;"><span>${{d.fn}}</span><strong>${{d.c >= 0 ? '+' : ''}}${{d.c.toFixed(2)}}</strong></div><div class="div-track"><div class="div-mid"></div><div class="div-bar" style="left:${{left}}%;width:${{w}}%;background:${{col}};"></div></div></div>`;
  }}).join('');
}}
['cInp','cLos','cAge','cMed','cDiag','cHome','cA1c','cIns'].forEach(id => document.getElementById(id).addEventListener('input', updateCalc));
updateCalc();

document.getElementById('dlDossierBtn').addEventListener('click', () => {{
  const blob = new Blob([DATA.dossier_md], {{ type: 'text/markdown;charset=utf-8' }});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'clinical_governance_dossier.md'; a.click();
}});

// Tab 7
document.getElementById('sampleBody').innerHTML = DATA.sample_discharges.map(s =>
  `<tr><td>${{s.encounter_id}}</td><td>${{s.age_bracket}}</td><td>${{s.race_clean}}</td><td>${{s.gender}}</td><td>${{s.lace_proxy}}</td><td>${{s.actual_lt30}}</td><td>${{(s.p_gbt_cal*100).toFixed(1)}}%</td><td>${{s.mondrian_zone}}</td></tr>`
).join('');
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
