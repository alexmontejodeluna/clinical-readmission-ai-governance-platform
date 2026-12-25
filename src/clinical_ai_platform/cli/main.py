"""clin-ai CLI: run, verify-saved, score-json, explain-json, triage-budget, audit-csv, verify-ledger, serve."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from ..api.app import DischargeRequest
from ..data.ingest import verify_raw_sha256
from ..evaluation.clinical_roi import simulate_triage_budget_live
from ..evaluation.explain import explain_discharge_live
from ..governance.ledger import verify_chain
from ..pipeline import run_full_pipeline


def _audit_csv(csv_path: Path) -> dict[str, object]:
    n = hitl = pos = 0
    brier_sum = 0.0
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            y = int(r["actual_lt30"])
            p = float(r["p_gbt_cal"])
            n += 1
            pos += y
            brier_sum += (p - y) ** 2
            if r["mondrian_zone"] == "HITL_CARE_REVIEW":
                hitl += 1
    return {
        "n_rows": n,
        "readmit_lt30_pct": round(100.0 * pos / max(1, n), 2),
        "brier": round(brier_sum / max(1, n), 4),
        "hitl_rate_pct": round(100.0 * hitl / max(1, n), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clin-ai", description="Clinical Readmission AI Governance CLI (UCI #296)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("run", help="Run full 101k pipeline, 3 dashboards, EU AI Act dossier, ledger & 7-tab Studio.")
    sub.add_parser("verify-saved", help="Verify raw gzip SHA-256, metrics, 3 PNGs, dossier & SHA-256 ledger.")

    p_sc = sub.add_parser("score-json", help="Score discharge readmission risk & Mondrian zone.")
    p_sc.add_argument("--file", required=True)

    p_ex = sub.add_parser("explain-json", help="Explain discharge risk with exact log-odds & checklist.")
    p_ex.add_argument("--file", required=True)

    p_tb = sub.add_parser("triage-budget", help="Simulate transition-of-care nurse slot capacity.")
    p_tb.add_argument("--discharges", type=int, default=1000)
    p_tb.add_argument("--budget-pct", type=float, default=15.0)

    p_aud = sub.add_parser("audit-csv", help="Audit holdout scored discharges CSV.")
    p_aud.add_argument("--csv", required=True)

    p_led = sub.add_parser("verify-ledger", help="Verify SHA-256 SQLite clinical governance ledger.")
    p_led.add_argument("--db", default="results/audit_ledger.sqlite")

    p_srv = sub.add_parser("serve", help="Run FastAPI server locally.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command == "run":
        m = run_full_pipeline()
        gbt = next(x for x in m["models_benchmark"] if x["model"] == "clean_gbt_platt")
        mond = next(x for x in m["conformal_sets"] if x["method"] == "mondrian_split")
        print(
            f"OK | bronze={m['n_bronze_encounters']} | quar={m['n_quarantine']} | "
            f"GBT_ROC={gbt['roc_auc']} | Mond_y1={mond['readmit_y1_coverage']} | "
            f"ledger={m['sqlite_ledger_rows']} (valid={m['sqlite_ledger_valid']})"
        )
        return 0

    if args.command == "verify-saved":
        required = [
            Path("data/raw/uci296_diabetes_101k.csv.gz"),
            Path("results/metrics.json"),
            Path("results/audit_ledger.sqlite"),
            Path("results/clinical_governance_dossier.md"),
            Path("assets/clinical_leakage_and_benchmark.png"),
            Path("assets/clinical_roi_and_fairness.png"),
            Path("assets/clinical_explainability_cohort.png"),
        ]
        for p in required:
            if not p.exists():
                print(f"ERROR: missing {p}", file=sys.stderr)
                return 2
        digest = verify_raw_sha256(required[0])
        chain = verify_chain(required[2])
        if not chain["valid"]:
            print(f"ERROR: ledger invalid: {chain}", file=sys.stderr)
            return 2
        m = json.loads(required[1].read_text(encoding="utf-8"))
        print(
            f"VERIFIED | sha256={digest[:16]}... | eligible={m['n_silver_eligible']} | "
            f"ledger_rows={chain['rows_checked']} | head={chain['head_hash'][:16]}..."
        )
        return 0

    if args.command in {"score-json", "explain-json"}:
        req = DischargeRequest(**json.loads(Path(args.file).read_text(encoding="utf-8")))
        live = json.loads(Path("results/live_model.json").read_text(encoding="utf-8"))
        expl = explain_discharge_live(req.model_dump(), live)
        if args.command == "score-json":
            out = {"encounter_ref": req.encounter_ref, "p_readmit_lt30": expl["p_readmit_lt30"], "mondrian_zone": expl["mondrian_zone"]}
        else:
            out = {"encounter_ref": req.encounter_ref, "explanation": expl}
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.command == "triage-budget":
        print(json.dumps(simulate_triage_budget_live(args.discharges, args.budget_pct), indent=2))
        return 0

    if args.command == "audit-csv":
        print(json.dumps(_audit_csv(Path(args.csv)), indent=2))
        return 0

    if args.command == "verify-ledger":
        res = verify_chain(Path(args.db))
        print(json.dumps(res, indent=2))
        return 0 if res["valid"] else 2

    if args.command == "serve":
        import uvicorn

        uvicorn.run("clinical_ai_platform.api.app:app", host=args.host, port=args.port, reload=False)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
