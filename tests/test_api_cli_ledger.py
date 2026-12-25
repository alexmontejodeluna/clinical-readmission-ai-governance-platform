"""Layer 4 & 5 tests: SHA-256 tamper detection, 15 FastAPI endpoints, 8 CLI commands & 7-tab Studio."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from clinical_ai_platform.api.app import app
from clinical_ai_platform.cli.main import main as cli_main
from clinical_ai_platform.governance.ledger import append_event, init_ledger, verify_chain

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "sample_discharge_high_risk.json"
STUDIO = ROOT / "docs" / "index.html"


def test_ledger_tamper_detection_breaks_seq1(tmp_path: Path) -> None:
    db = tmp_path / "ledger.sqlite"
    init_ledger(db)
    append_event(db, "DATA_INGEST", "uci296", "PASS", {"n": 101766})
    append_event(db, "MODEL_EVAL", "gbt", "all_eligible", {"roc": 0.65})
    assert verify_chain(db)["valid"] is True

    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE clinical_governance_events SET verdict='TAMPERED' WHERE seq_id=1")
        conn.commit()
    res = verify_chain(db)
    assert res["valid"] is False and res["broken_seq_id"] == 1


def test_all_15_fastapi_endpoints() -> None:
    client = TestClient(app)
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))

    rh = client.get("/health")
    assert rh.status_code == 200 and rh.json()["version"] == "1.0.0"

    assert client.post("/api/v1/score", json=sample).status_code == 200
    assert len(client.post("/api/v1/explain", json=sample).json()["explanation"]["contributions"]) == 22
    assert client.post("/api/v1/triage/simulate", json={"n_discharges": 1000, "budget_pct": 15.0}).status_code == 200

    for ep in (
        "/api/v1/benchmark/summary",
        "/api/v1/leakage/patient-audit",
        "/api/v1/conformal/summary",
        "/api/v1/roi/policies",
        "/api/v1/fairness/audit",
        "/api/v1/shift/geriatric",
        "/api/v1/ledger/verify",
    ):
        resp = client.get(ep)
        assert resp.status_code == 200, ep
    assert client.get("/api/v1/ledger/verify").json()["valid"] is True

    rd = client.get("/api/v1/dossier.md")
    assert rd.status_code == 200 and "EU AI Act" in rd.text

    for img in (
        "/api/v1/charts/overview.png",
        "/api/v1/charts/fairness_roi.png",
        "/api/v1/charts/explainability.png",
    ):
        ri = client.get(img)
        assert ri.status_code == 200 and ri.headers["content-type"] == "image/png"
        assert ri.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_cli_helpers_and_7tab_offline_studio(capsys, monkeypatch) -> None:
    monkeypatch.chdir(ROOT)
    assert cli_main(["verify-saved"]) == 0
    assert cli_main(["verify-ledger"]) == 0
    assert cli_main(["score-json", "--file", str(SAMPLE)]) == 0
    assert cli_main(["explain-json", "--file", str(SAMPLE)]) == 0
    assert cli_main(["triage-budget", "--discharges", "1000", "--budget-pct", "15"]) == 0
    assert cli_main(["audit-csv", "--csv", str(ROOT / "results" / "holdout_scored_sample.csv")]) == 0
    out = capsys.readouterr().out
    assert "VERIFIED" in out and "break_even_risk_p_star" in out and "hitl_rate_pct" in out

    assert STUDIO.exists()
    html = STUDIO.read_text(encoding="utf-8")
    for tid in ("tab-bench", "tab-conformal", "tab-roi", "tab-fairness", "tab-shift", "tab-calc", "tab-sample"):
        assert f'id="{tid}"' in html
    for bad in ("https://cdn.", "unpkg.com", "jsdelivr.net", "googleapis.com"):
        assert bad not in html
