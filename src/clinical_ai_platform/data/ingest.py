"""Clinical Medallion SQLite warehouse for UCI #296 (101,766 real hospital encounters)."""

from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import io
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_UCI296_SHA256 = "b842d3e7f3e3b04449512a36c94276f4d278f1f085f6da019578ea33e38ed5bc"
EXPIRED_HOSPICE_IDS = {"11", "13", "14", "19", "20", "21"}

# 22 strictly clinical features — excludes race & gender (Fairness-Through-Unawareness audit),
# high-missingness cols (weight/payer_code/medical_specialty) & zero-variance drugs (examide/citoglipton).
CLINICAL_FEATURE_COLS = [
    "age_mid",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient_log",
    "number_emergency_log",
    "number_inpatient_log",
    "number_diagnoses",
    "is_emergency_adm",
    "is_urgent_adm",
    "is_home_discharge",
    "is_snf_rehab_discharge",
    "a1c_tested",
    "a1c_high",
    "glu_high",
    "insulin_prescribed",
    "insulin_changed",
    "med_changed",
    "diabetes_med",
    "diag_circulatory",
    "diag_respiratory",
]

FEATURE_GROUP: dict[str, str] = {
    "number_outpatient_log": "Prior Utilization",
    "number_emergency_log": "Prior Utilization",
    "number_inpatient_log": "Prior Utilization",
    "age_mid": "Inpatient Acuity",
    "time_in_hospital": "Inpatient Acuity",
    "num_lab_procedures": "Inpatient Acuity",
    "num_procedures": "Inpatient Acuity",
    "num_medications": "Inpatient Acuity",
    "number_diagnoses": "Inpatient Acuity",
    "is_emergency_adm": "Inpatient Acuity",
    "is_urgent_adm": "Inpatient Acuity",
    "is_home_discharge": "Discharge & Labs",
    "is_snf_rehab_discharge": "Discharge & Labs",
    "a1c_tested": "Discharge & Labs",
    "a1c_high": "Discharge & Labs",
    "glu_high": "Discharge & Labs",
    "insulin_prescribed": "Medication Regimen",
    "insulin_changed": "Medication Regimen",
    "med_changed": "Medication Regimen",
    "diabetes_med": "Medication Regimen",
    "diag_circulatory": "Primary Diagnosis",
    "diag_respiratory": "Primary Diagnosis",
}

_AGE_MID = {
    "[0-10)": 5.0, "[10-20)": 15.0, "[20-30)": 25.0, "[30-40)": 35.0, "[40-50)": 45.0,
    "[50-60)": 55.0, "[60-70)": 65.0, "[70-80)": 75.0, "[80-90)": 85.0, "[90-100)": 95.0,
}


def verify_raw_sha256(gz_path: Path, expected: str = EXPECTED_UCI296_SHA256) -> str:
    digest = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {gz_path}: got {digest}, expected {expected}")
    return digest


def _patient_bucket(patient_nbr: int) -> str:
    h = hashlib.sha256(str(patient_nbr).encode("utf-8")).digest()
    mod = int.from_bytes(h[:4], "big") % 100
    if mod < 60:
        return "train_patients"
    if mod < 80:
        return "cal_patients"
    return "test_patients"


def _patient_fold(patient_nbr: int, n_folds: int = 5) -> int:
    h = hashlib.sha256(f"fold|{patient_nbr}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") % n_folds


def _diag_is_range(code: str, lo: float, hi: float) -> float:
    if not code or code.startswith(("V", "E", "?")):
        return 0.0
    try:
        v = float(code)
        return 1.0 if lo <= v <= hi else 0.0
    except ValueError:
        return 0.0


def _lace_proxy(los: int, is_emerg: int, n_diag: int, n_ed: int, n_inp: int) -> float:
    # Classic hospital LACE-inspired proxy score (0..19)
    l_pts = los if los <= 4 else (4 if los <= 6 else (5 if los <= 13 else 7))
    a_pts = 3 if is_emerg else 0
    c_pts = 0 if n_diag <= 3 else (1 if n_diag <= 5 else (2 if n_diag <= 7 else (3 if n_diag <= 9 else 5)))
    e_pts = min(4, n_ed + n_inp)
    return float(l_pts + a_pts + c_pts + e_pts)


def _age_bracket(age_str: str) -> str:
    if age_str in ("[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)"):
        return "<50"
    if age_str in ("[50-60)", "[60-70)"):
        return "50-69"
    return "70+"


def build_medallion_warehouse(gz_path: Path, db_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ingest 101,766 real encounters, quarantine deceased/hospice & build zero-overlap patient views."""
    verify_raw_sha256(gz_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    with gzip.open(gz_path, "rb") as fh:
        text = fh.read().decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))

    bronze_rows: list[tuple[Any, ...]] = []
    quarantine_rows: list[tuple[Any, ...]] = []
    eligible_recs: list[dict[str, Any]] = []

    for r in reader:
        eid = int(r["encounter_id"])
        pid = int(r["patient_nbr"])
        race_raw = r["race"]
        gender = r["gender"]
        age_str = r["age"]
        adm_type = r["admission_type_id"]
        dis_id = r["discharge_disposition_id"]
        readm = r["readmitted"]
        examide = r["examide"]
        citoglipton = r["citoglipton"]

        bronze_rows.append((eid, pid, race_raw, gender, age_str, adm_type, dis_id, readm, examide, citoglipton))

        reason = None
        if dis_id in EXPIRED_HOSPICE_IDS:
            reason = "EXPIRED_OR_HOSPICE"
        elif gender == "Unknown/Invalid":
            reason = "UNKNOWN_GENDER"

        if reason is not None:
            quarantine_rows.append((eid, pid, dis_id, gender, readm, reason))
            continue

        los = int(r["time_in_hospital"])
        n_lab = int(r["num_lab_procedures"])
        n_proc = int(r["num_procedures"])
        n_med = int(r["num_medications"])
        n_out = int(r["number_outpatient"])
        n_ed = int(r["number_emergency"])
        n_inp = int(r["number_inpatient"])
        n_diag = int(r["number_diagnoses"])
        is_emerg = 1 if adm_type == "1" else 0
        is_urg = 1 if adm_type == "2" else 0
        is_home = 1.0 if dis_id == "1" else 0.0
        is_snf = 1.0 if dis_id in {"3", "4", "22", "23"} else 0.0
        a1c = r["A1Cresult"]
        glu = r["max_glu_serum"]
        ins = r["insulin"]
        chg = r["change"]
        dmed = r["diabetesMed"]
        diag1 = r["diag_1"]
        race_clean = "Other/?" if race_raw in ("?", "Other", "") else race_raw

        eligible_recs.append({
            "eid": eid,
            "pid": pid,
            "race_clean": race_clean,
            "gender": gender,
            "age_str": age_str,
            "age_bracket": _age_bracket(age_str),
            "split_group": _patient_bucket(pid),
            "fold_id": _patient_fold(pid, 5),
            "y": 1 if readm == "<30" else 0,
            "n_inp_raw": n_inp,
            "lace": _lace_proxy(los, is_emerg, n_diag, n_ed, n_inp),
            "feats": (
                _AGE_MID.get(age_str, 65.0),
                float(los),
                float(n_lab),
                float(n_proc),
                float(n_med),
                math.log1p(max(0, n_out)),
                math.log1p(max(0, n_ed)),
                math.log1p(max(0, n_inp)),
                float(n_diag),
                float(is_emerg),
                float(is_urg),
                is_home,
                is_snf,
                0.0 if a1c in ("None", "") else 1.0,
                1.0 if a1c in (">7", ">8") else 0.0,
                1.0 if glu in (">200", ">300") else 0.0,
                0.0 if ins == "No" else 1.0,
                1.0 if ins in ("Up", "Down") else 0.0,
                1.0 if chg == "Ch" else 0.0,
                1.0 if dmed == "Yes" else 0.0,
                1.0 if (_diag_is_range(diag1, 390, 459) or _diag_is_range(diag1, 785, 785)) else 0.0,
                1.0 if (_diag_is_range(diag1, 460, 519) or _diag_is_range(diag1, 786, 786)) else 0.0,
            ),
        })

    # Mark each patient's earliest eligible encounter as is_index_encounter = 1
    eligible_recs.sort(key=lambda d: (d["pid"], d["eid"]))
    seen_pid: set[int] = set()
    silver_rows: list[tuple[Any, ...]] = []
    for d in eligible_recs:
        is_idx = 0 if d["pid"] in seen_pid else 1
        seen_pid.add(d["pid"])
        silver_rows.append((
            d["eid"],
            d["pid"],
            is_idx,
            d["split_group"],
            d["fold_id"],
            d["race_clean"],
            d["gender"],
            d["age_str"],
            d["age_bracket"],
            d["n_inp_raw"],
            d["lace"],
            d["y"],
            *d["feats"],
        ))

    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE bronze_uci296_101k (
                encounter_id INTEGER PRIMARY KEY,
                patient_nbr INTEGER NOT NULL,
                race TEXT,
                gender TEXT,
                age TEXT,
                admission_type_id TEXT,
                discharge_disposition_id TEXT,
                readmitted TEXT,
                examide TEXT,
                citoglipton TEXT
            );

            CREATE TABLE quarantine_ineligible_encounters (
                encounter_id INTEGER PRIMARY KEY,
                patient_nbr INTEGER NOT NULL,
                discharge_disposition_id TEXT,
                gender TEXT,
                readmitted TEXT,
                reason_code TEXT NOT NULL
            );

            CREATE TABLE silver_eligible_encounters (
                encounter_id INTEGER PRIMARY KEY,
                patient_nbr INTEGER NOT NULL,
                is_index_encounter INTEGER NOT NULL,
                split_group TEXT NOT NULL,
                fold_id INTEGER NOT NULL,
                race_clean TEXT NOT NULL,
                gender TEXT NOT NULL,
                age_str TEXT NOT NULL,
                age_bracket TEXT NOT NULL,
                n_inpatient_raw INTEGER NOT NULL,
                lace_proxy_score REAL NOT NULL,
                readmitted_lt30 INTEGER NOT NULL,
                age_mid REAL NOT NULL,
                time_in_hospital REAL NOT NULL,
                num_lab_procedures REAL NOT NULL,
                num_procedures REAL NOT NULL,
                num_medications REAL NOT NULL,
                number_outpatient_log REAL NOT NULL,
                number_emergency_log REAL NOT NULL,
                number_inpatient_log REAL NOT NULL,
                number_diagnoses REAL NOT NULL,
                is_emergency_adm REAL NOT NULL,
                is_urgent_adm REAL NOT NULL,
                is_home_discharge REAL NOT NULL,
                is_snf_rehab_discharge REAL NOT NULL,
                a1c_tested REAL NOT NULL,
                a1c_high REAL NOT NULL,
                glu_high REAL NOT NULL,
                insulin_prescribed REAL NOT NULL,
                insulin_changed REAL NOT NULL,
                med_changed REAL NOT NULL,
                diabetes_med REAL NOT NULL,
                diag_circulatory REAL NOT NULL,
                diag_respiratory REAL NOT NULL
            );
            """
        )
        conn.executemany("INSERT INTO bronze_uci296_101k VALUES (?,?,?,?,?,?,?,?,?,?)", bronze_rows)
        conn.executemany("INSERT INTO quarantine_ineligible_encounters VALUES (?,?,?,?,?,?)", quarantine_rows)
        conn.executemany(
            "INSERT INTO silver_eligible_encounters VALUES (" + ",".join(["?"] * 34) + ")",
            silver_rows,
        )

        f_sql = ", ".join(CLINICAL_FEATURE_COLS)
        conn.executescript(
            f"""
            CREATE VIEW v_gold_clinical_encounters AS
            SELECT encounter_id, patient_nbr, is_index_encounter, split_group, fold_id,
                   race_clean, gender, age_str, age_bracket, n_inpatient_raw, lace_proxy_score,
                   readmitted_lt30, {f_sql}
            FROM silver_eligible_encounters;

            CREATE VIEW v_gold_index_patients AS
            SELECT * FROM v_gold_clinical_encounters
            WHERE is_index_encounter = 1;
            """
        )
        conn.commit()

        # 8 automated SQL assertions
        n_bronze = int(conn.execute("SELECT COUNT(*) FROM bronze_uci296_101k").fetchone()[0])
        n_quar = int(conn.execute("SELECT COUNT(*) FROM quarantine_ineligible_encounters").fetchone()[0])
        n_silver = int(conn.execute("SELECT COUNT(*) FROM silver_eligible_encounters").fetchone()[0])
        n_exp_in_s = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM silver_eligible_encounters s
                JOIN bronze_uci296_101k b ON b.encounter_id = s.encounter_id
                WHERE b.discharge_disposition_id IN ('11','13','14','19','20','21')
                """
            ).fetchone()[0]
        )
        ov_tr_te = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT patient_nbr FROM silver_eligible_encounters WHERE split_group='train_patients'
                    INTERSECT
                    SELECT patient_nbr FROM silver_eligible_encounters WHERE split_group='test_patients'
                )
                """
            ).fetchone()[0]
        )
        ov_tr_ca = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT patient_nbr FROM silver_eligible_encounters WHERE split_group='train_patients'
                    INTERSECT
                    SELECT patient_nbr FROM silver_eligible_encounters WHERE split_group='cal_patients'
                )
                """
            ).fetchone()[0]
        )
        ov_ca_te = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT patient_nbr FROM silver_eligible_encounters WHERE split_group='cal_patients'
                    INTERSECT
                    SELECT patient_nbr FROM silver_eligible_encounters WHERE split_group='test_patients'
                )
                """
            ).fetchone()[0]
        )
        n_idx_rows = int(conn.execute("SELECT COUNT(*) FROM v_gold_index_patients").fetchone()[0])
        n_idx_uniq = int(conn.execute("SELECT COUNT(DISTINCT patient_nbr) FROM v_gold_index_patients").fetchone()[0])
        n_examide = int(conn.execute("SELECT COUNT(DISTINCT examide) FROM bronze_uci296_101k").fetchone()[0])
        n_citog = int(conn.execute("SELECT COUNT(DISTINCT citoglipton) FROM bronze_uci296_101k").fetchone()[0])
        rate_all = float(conn.execute("SELECT AVG(readmitted_lt30) FROM v_gold_clinical_encounters").fetchone()[0])
        rate_idx = float(conn.execute("SELECT AVG(readmitted_lt30) FROM v_gold_index_patients").fetchone()[0])
        no_demo_feats = ("race" not in CLINICAL_FEATURE_COLS) and ("gender" not in CLINICAL_FEATURE_COLS)

        assertions = [
            {"assertion": "bronze_rows_101766", "passed": n_bronze == 101766, "observed": n_bronze},
            {"assertion": "quarantine_exact_partition", "passed": (n_silver + n_quar == n_bronze) and (n_quar == 2426), "observed": n_quar},
            {"assertion": "zero_expired_hospice_in_silver", "passed": n_exp_in_s == 0, "observed": n_exp_in_s},
            {"assertion": "zero_patient_overlap_splits", "passed": (ov_tr_te + ov_tr_ca + ov_ca_te) == 0, "observed": ov_tr_te + ov_tr_ca + ov_ca_te},
            {"assertion": "index_view_unique_patients", "passed": n_idx_rows == n_idx_uniq, "observed": n_idx_uniq},
            {"assertion": "zero_variance_drugs_excluded", "passed": (n_examide == 1) and (n_citog == 1) and ("examide" not in CLINICAL_FEATURE_COLS), "observed": f"{n_examide},{n_citog}"},
            {"assertion": "prevalence_bias_multi_vs_index_gt_2pp", "passed": (rate_all - rate_idx) * 100.0 > 2.0, "observed": round((rate_all - rate_idx) * 100.0, 2)},
            {"assertion": "protected_demographics_excluded_from_features", "passed": no_demo_feats, "observed": no_demo_feats},
        ]
        failed = [a for a in assertions if not a["passed"]]
        if failed:
            raise RuntimeError(f"SQL assertions failed: {failed}")

        quar_by_reason = {
            str(r[0]): int(r[1])
            for r in conn.execute("SELECT reason_code, COUNT(*) FROM quarantine_ineligible_encounters GROUP BY reason_code").fetchall()
        }
        inpatient_curve = [
            {"prior_inpatient": "4+" if int(r[0]) >= 4 else str(int(r[0])), "n": int(r[1]), "rate_pct": round(100.0 * float(r[2]), 2)}
            for r in conn.execute(
                """
                SELECT CASE WHEN n_inpatient_raw >= 4 THEN 4 ELSE n_inpatient_raw END AS grp,
                       COUNT(*), AVG(readmitted_lt30)
                FROM silver_eligible_encounters
                GROUP BY grp ORDER BY grp
                """
            ).fetchall()
        ]
        age_curve = [
            {"age_decile": str(r[0]), "n": int(r[1]), "rate_pct": round(100.0 * float(r[2]), 2)}
            for r in conn.execute(
                """
                SELECT age_str, COUNT(*), AVG(readmitted_lt30)
                FROM silver_eligible_encounters
                GROUP BY age_str ORDER BY age_str
                """
            ).fetchall()
        ]

        cohort_stats = {
            "n_bronze": n_bronze,
            "n_quarantine": n_quar,
            "n_silver": n_silver,
            "n_index_patients": n_idx_uniq,
            "quarantine_by_reason": quar_by_reason,
            "all_encounters_rate_pct": round(rate_all * 100.0, 2),
            "index_only_rate_pct": round(rate_idx * 100.0, 2),
            "prevalence_gap_pp": round((rate_all - rate_idx) * 100.0, 2),
            "inpatient_prior_curve": inpatient_curve,
            "age_decile_curve": age_curve,
        }
        return assertions, cohort_stats


def load_gold_clinical(db_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    f_sql = ", ".join(CLINICAL_FEATURE_COLS)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT encounter_id, patient_nbr, is_index_encounter, split_group, fold_id,
                   race_clean, gender, age_bracket, lace_proxy_score, readmitted_lt30, {f_sql}
            FROM v_gold_clinical_encounters
            ORDER BY encounter_id
            """
        ).fetchall()
    meta = [
        {
            "encounter_id": int(r[0]),
            "patient_nbr": int(r[1]),
            "is_index_encounter": int(r[2]),
            "split_group": str(r[3]),
            "fold_id": int(r[4]),
            "race_clean": str(r[5]),
            "gender": str(r[6]),
            "age_bracket": str(r[7]),
            "lace_proxy": float(r[8]),
        }
        for r in rows
    ]
    y = np.asarray([int(r[9]) for r in rows], dtype=int)
    lace = np.asarray([float(r[8]) for r in rows], dtype=np.float64)
    X = np.asarray([r[10:] for r in rows], dtype=np.float64)
    return X, y, lace, meta
