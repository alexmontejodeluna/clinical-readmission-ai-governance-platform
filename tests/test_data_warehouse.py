"""Layer 1 tests: raw SHA-256, 101,766 Bronze + 2,426 Quarantine + 99,340 Silver & zero patient overlap."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from clinical_ai_platform.data.ingest import (
    CLINICAL_FEATURE_COLS,
    EXPECTED_UCI296_SHA256,
    build_medallion_warehouse,
    load_gold_clinical,
    verify_raw_sha256,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_GZ = ROOT / "data" / "raw" / "uci296_diabetes_101k.csv.gz"


def test_raw_gzip_sha256_integrity() -> None:
    assert RAW_GZ.exists()
    assert verify_raw_sha256(RAW_GZ) == EXPECTED_UCI296_SHA256


def test_medallion_counts_and_8_sql_assertions(tmp_path: Path) -> None:
    db_path = tmp_path / "wh.sqlite"
    assertions, stats = build_medallion_warehouse(RAW_GZ, db_path)
    assert len(assertions) == 8
    assert all(a["passed"] for a in assertions)
    assert stats["n_bronze"] == 101766
    assert stats["n_quarantine"] == 2426
    assert stats["n_silver"] == 99340
    assert stats["n_index_patients"] == 69987


def test_zero_patient_overlap_across_splits(tmp_path: Path) -> None:
    db_path = tmp_path / "wh.sqlite"
    build_medallion_warehouse(RAW_GZ, db_path)
    with sqlite3.connect(db_path) as conn:
        ov = conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT patient_nbr FROM silver_eligible_encounters WHERE split_group='train_patients'
                INTERSECT
                SELECT patient_nbr FROM silver_eligible_encounters WHERE split_group='test_patients'
            )
            """
        ).fetchone()[0]
    assert ov == 0


def test_load_gold_clinical_excludes_demographics(tmp_path: Path) -> None:
    db_path = tmp_path / "wh.sqlite"
    build_medallion_warehouse(RAW_GZ, db_path)
    X, y, lace, meta = load_gold_clinical(db_path)
    assert X.shape == (99340, len(CLINICAL_FEATURE_COLS))
    assert len(y) == len(lace) == len(meta) == 99340
    assert "race" not in CLINICAL_FEATURE_COLS and "gender" not in CLINICAL_FEATURE_COLS
