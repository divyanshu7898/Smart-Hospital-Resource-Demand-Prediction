
import sqlite3
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "hospital.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS hospital_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                forecast_date TEXT NOT NULL,
                current_patients INTEGER NOT NULL,
                emergency_patients INTEGER NOT NULL,
                admissions INTEGER NOT NULL,
                discharges INTEGER NOT NULL,
                available_beds INTEGER NOT NULL,
                icu_patients INTEGER NOT NULL,
                available_icu_beds INTEGER NOT NULL,
                staff_on_duty INTEGER NOT NULL,
                predicted_patients REAL,
                actual_patients INTEGER,
                outcome_recorded INTEGER NOT NULL DEFAULT 0
            )
        """)


def save_hospital_record(record):
    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO hospital_records (
                created_at, forecast_date, current_patients,
                emergency_patients, admissions, discharges,
                available_beds, icu_patients, available_icu_beds,
                staff_on_duty, predicted_patients
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(timespec="seconds"),
            record["forecast_date"],
            record["current_patients"],
            record["emergency_patients"],
            record["admissions"],
            record["discharges"],
            record["available_beds"],
            record["icu_patients"],
            record["available_icu_beds"],
            record["staff_on_duty"],
            record.get("predicted_patients"),
        ))
        return cursor.lastrowid


def save_actual_outcome(record_id, actual_patients):
    with get_connection() as conn:
        cursor = conn.execute("""
            UPDATE hospital_records
            SET actual_patients = ?, outcome_recorded = 1
            WHERE id = ?
        """, (actual_patients, record_id))
        return cursor.rowcount > 0


def get_all_records():
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM hospital_records ORDER BY id DESC
        """).fetchall()
        return [dict(row) for row in rows]


def get_verified_training_records():
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM hospital_records
            WHERE outcome_recorded = 1
              AND actual_patients IS NOT NULL
            ORDER BY id
        """).fetchall()
        return [dict(row) for row in rows]


def export_records_csv():
    import pandas as pd

    records = get_all_records()
    columns = [
        "id", "created_at", "forecast_date", "current_patients",
        "emergency_patients", "admissions", "discharges",
        "available_beds", "icu_patients", "available_icu_beds",
        "staff_on_duty", "predicted_patients", "actual_patients",
        "outcome_recorded",
    ]
    return pd.DataFrame(records, columns=columns).to_csv(index=False)
